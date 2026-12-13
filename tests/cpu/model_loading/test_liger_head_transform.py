#!/usr/bin/env python
"""Liger's fused loss trains the head transform each family declares on its ``HeadTransformSpec``: a logit scale, a
softcap and a vocabulary cut. The kernel is Triton-only, so torch computes the same contraction here."""

import types

import pytest
import torch
from transformers import Cohere2Config, Cohere2ForCausalLM, NemotronHConfig, NemotronHForCausalLM
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.cohere2_moe import Cohere2MoeConfig, Cohere2MoeForCausalLM
from transformers.models.glm4_moe_lite import Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.head_transform import HeadTransform
from tests.common.inkling2 import excite_messages
from tests.common.models import (
    TINY_ALTERNATING_SLIDING_CONFIG,
    TINY_COHERE2_MOE_CONFIG,
    TINY_GLM4_MOE_LITE_CONFIG,
    TINY_NEMOTRON_H_CONFIG,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

# Four times the class default (0.0625), so a stale default would train a different loss.
LOGIT_SCALE = 0.25
FAMILIES = {
    "cohere2": (Cohere2Config, Cohere2ForCausalLM, TINY_ALTERNATING_SLIDING_CONFIG),
    "cohere2_moe": (Cohere2MoeConfig, Cohere2MoeForCausalLM, TINY_COHERE2_MOE_CONFIG),
    "glm4_moe_lite": (Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM, TINY_GLM4_MOE_LITE_CONFIG),
    "nemotron_h": (NemotronHConfig, NemotronHForCausalLM, TINY_NEMOTRON_H_CONFIG),
}


def _torch_fused_loss(
    hidden_states, lm_head_weight, labels, hidden_size, shift_labels=None, final_logit_softcapping=None, **kwargs
):
    """``LigerForCausalLMLoss``'s contraction on any device, its softcap over fp32 logits as the kernel's is."""
    logits = hidden_states.reshape(-1, hidden_size) @ lm_head_weight.T
    logits = logits.view(*hidden_states.shape[:-1], -1)
    if final_logit_softcapping is not None:
        logits = torch.tanh(logits.float() / final_logit_softcapping) * final_logit_softcapping
    return ForCausalLMLoss(logits, labels, vocab_size=logits.shape[-1], shift_labels=shift_labels, **kwargs)


def _tiny_fused_model(family: str, monkeypatch, **overrides):
    config_cls, model_cls, tiny = FAMILIES[family]
    torch.manual_seed(0)
    model = model_cls(config_cls(**{**tiny, **overrides})).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if family in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_fused_loss)
    return model


def _batch(model) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, model.config.vocab_size, (2, 12), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100
    return input_ids, labels


@pytest.mark.parametrize("family", ["cohere2", "cohere2_moe"])
def test_fused_loss_trains_the_configured_logit_scale(family, monkeypatch):
    model = _tiny_fused_model(family, monkeypatch, logit_scale=LOGIT_SCALE)
    config_cls = FAMILIES[family][0]
    assert model.config.logit_scale == model.logit_scale == LOGIT_SCALE != config_cls().logit_scale
    input_ids, labels = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels)
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)
    torch.testing.assert_close(unfused.logits, native.logits)
    torch.testing.assert_close(unfused.loss, native.loss)


def test_fused_loss_trains_a_softcapped_head(monkeypatch):
    """A cap this low bends every logit, so a kernel call without it scores a different loss."""
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch, final_logit_softcapping=0.05)
    input_ids, labels = _batch(model)
    with torch.no_grad():
        uncapped = type(model).forward(model, input_ids=input_ids, labels=labels)
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    assert unfused.logits.abs().max() <= 0.05
    assert not torch.isclose(unfused.loss, uncapped.loss), "the cap does not move this loss"
    torch.testing.assert_close(fused.loss, unfused.loss)


def test_fused_loss_contracts_with_the_kept_vocabulary_rows(monkeypatch):
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch)
    kept = model.config.vocab_size // 2
    truncating = types.SimpleNamespace(transform=lambda config: HeadTransform(vocab_size=kept))
    monkeypatch.setattr(cross_entropy, "resolve_head_transform_spec", lambda model_class: truncating)
    input_ids, labels = _batch(model)
    labels = labels.remainder(kept).masked_fill(labels == -100, -100)
    with torch.no_grad():
        whole = type(model).forward(model, input_ids=input_ids, labels=labels)
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    assert unfused.logits.shape[-1] == kept
    assert not torch.isclose(unfused.loss, whole.loss), "the cut does not move this loss"
    torch.testing.assert_close(fused.loss, unfused.loss)


@pytest.mark.parametrize(
    "family",
    [
        TINY_MOE_FAMILIES["inkling2_text"],
        TINY_MOE_VLM_FAMILIES["inkling2"],
        TINY_MOE_FAMILIES["inkling2_loop_text"],
        TINY_MOE_VLM_FAMILIES["inkling2_loop"],
    ],
    ids=["inkling2_text", "inkling2", "inkling2_loop_text", "inkling2_loop"],
)
def test_inkling2s_fused_loss_is_its_heads_loss_and_gradient(family, monkeypatch):
    """Both head classes of both families, the keys SFT adds under ``use_liger_kernel`` included: the softcapped fp32
    head's loss, and the gradient it sends into every trained parameter."""
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(family).float().train()
    excite_messages(model)
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, model.lm_head.out_features, (1, 24), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100

    native = type(model).forward(model, input_ids=input_ids, labels=labels)
    native.loss.backward()
    native_grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()

    spec = next(spec for spec in LIGER_FAMILY_SPECS if model.config.model_type in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_fused_loss)
    fused = model(input_ids=input_ids, labels=labels, return_token_accuracy=True, use_token_scaling=False)
    fused.loss.backward()

    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)
    fused_grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    assert fused_grads.keys() == native_grads.keys() and "lm_head.weight" in fused_grads
    for name, grad in native_grads.items():
        torch.testing.assert_close(fused_grads[name], grad, rtol=1e-4, atol=1e-6, msg=name)
    with torch.no_grad():
        unfused = model.eval()(input_ids=input_ids)
        torch.testing.assert_close(unfused.logits, type(model).forward(model, input_ids=input_ids).logits)
    assert unfused.logits.dtype == torch.float32


@pytest.mark.parametrize("packed", [False, True], ids=["plain", "packed"])
def test_nemotrons_fused_loss_is_its_heads_loss(monkeypatch, packed):
    """Its forward hands every kwarg to the loss too, and the packed row's marker must stop at the backbone."""
    apply_nemotron_h_patches()
    model = _tiny_fused_model("nemotron_h", monkeypatch)
    input_ids, labels = _batch(model)
    kwargs = {"use_cache": False}
    if packed:
        kwargs["seq_idx"] = torch.tensor([[0] * 5 + [1] * 7] * 2, dtype=torch.int32)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels, **kwargs)
        fused = model(input_ids=input_ids, labels=labels, **kwargs)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)


def test_nemotrons_unfused_logits_stay_in_the_dtype_its_head_returns(monkeypatch):
    """Its head casts them to fp32, where a log-softmax runs on TRL's fp32 branch; the bf16 branch rounds log-probs."""
    model = _tiny_fused_model("nemotron_h", monkeypatch).to(torch.bfloat16).eval()
    input_ids, _ = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids)
        unfused = model(input_ids=input_ids)
        model.forward = types.MethodType(cross_entropy.build_lce_forward(), model)
        uncast = model(input_ids=input_ids)
    assert native.logits.dtype == unfused.logits.dtype == torch.float32
    assert torch.equal(unfused.logits, native.logits)
    assert uncast.logits.dtype == torch.bfloat16, "the cast is not what keeps them in fp32"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
