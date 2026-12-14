"""CPU check: the deferred message read under reentrant checkpointing, alone and under FSDP2 on one gloo rank, gives the
unpatched model's loss and gradients on a tiny Inkling-2-Mini."""

import copy
import sys
import tempfile

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

sys.path.insert(0, "/sft")
from deferred_messages import DeferredMessages, install_deferred_messages  # noqa: E402

from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy  # noqa: E402
from halo.models.families.inkling2 import apply_inkling2_patches  # noqa: E402
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing  # noqa: E402
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages  # noqa: E402
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model  # noqa: E402

apply_inkling2_patches()
torch.manual_seed(0)
model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
excite_messages(model)
enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
model.train()
input_ids = torch.randint(3, TINY_INKLING2_LOOP_TEXT["vocab_size"], (1, 40), generator=torch.Generator().manual_seed(1))


def loss_of(m):
    return m(input_ids=input_ids, use_cache=False).logits.float().square().mean()


def grads_of(m):
    out = {}
    for name, param in m.named_parameters():
        grad = param.grad
        out[name] = None if grad is None else (grad.full_tensor() if hasattr(grad, "full_tensor") else grad).clone()
    return out


def compare(label, loss, grads, ref_loss, ref_grads):
    worst = 0.0
    for name, expected in ref_grads.items():
        got = grads[name]
        assert (expected is None) == (got is None), (label, name)
        if expected is not None:
            assert torch.allclose(got, expected, rtol=1e-5, atol=1e-7), (label, name, (got - expected).abs().max())
            worst = max(worst, float((got - expected).abs().max()))
    assert torch.allclose(loss, ref_loss, rtol=1e-6), (label, loss, ref_loss)
    print(
        f"PRECHECK {label}: loss {float(loss):.8f} (ref {float(ref_loss):.8f}), {sum(g is not None for g in ref_grads.values())} gradients, worst abs diff {worst:.3e}"
    )


reference = copy.deepcopy(model)
ref_loss = loss_of(reference)
ref_loss.backward()
ref_grads = grads_of(reference)
assert any("message_input" in n and g is not None and g.abs().sum() > 0 for n, g in ref_grads.items()), (
    "premise: the message read trains"
)

seen = []
alone = copy.deepcopy(model)
count = install_deferred_messages(alone)
reader = (
    alone.model.message_input
    if hasattr(alone, "model")
    else next(m for m in alone.modules() if hasattr(m, "message_input")).message_input
)
inner = reader.forward
reader.forward = lambda *a, **k: (seen.append(1), inner(*a, **k))[1]
loss = loss_of(alone)
loss.backward()
assert seen, "premise: the patched read ran"
assert isinstance(inner(None, None, 0), DeferredMessages)
compare(f"deferred, one process ({count} looped layers, {len(seen)} reads)", loss, grads_of(alone), ref_loss, ref_grads)

dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tempfile.mkdtemp()}/pg")
mesh = init_device_mesh("cpu", (1,))
for label, defer_first in (("FSDP2 then patch", False), ("patch then FSDP2", True)):
    wrapped = copy.deepcopy(model)
    if defer_first:
        install_deferred_messages(wrapped)
    policy = mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=False)
    apply_fsdp2_per_layer(wrapped, mesh, policy, False, IdentityParamSet())
    if not defer_first:
        install_deferred_messages(wrapped)
    for step in range(2):
        wrapped.zero_grad(set_to_none=True)
        try:
            loss = loss_of(wrapped)
        except RuntimeError as error:
            print("PRECHECK FAIL", label, step, str(error)[:120])
            seen_groups = set()
            for name, module in wrapped.named_modules():
                state = getattr(module, "_get_fsdp_state", lambda: None)()
                group = getattr(state, "_fsdp_param_group", None)
                if group is None or id(group) in seen_groups:
                    continue
                seen_groups.add(id(group))
                holds = [fp._param_fqn for fp in group.fsdp_params if "message_input" in (fp._param_fqn or "")]
                print(
                    "PRECHECK GROUP",
                    repr(name),
                    type(module).__name__,
                    len(group.fsdp_params),
                    "unsharded",
                    group.is_unsharded,
                    group._training_state.name,
                    "message params",
                    holds[:3],
                )
            text = next(m for m in wrapped.modules() if hasattr(m, "message_input") and hasattr(m, "layers"))
            print(
                "PRECHECK reader params",
                {n: type(p.data).__name__ + "/" + type(p).__name__ for n, p in text.message_input.named_parameters()},
            )
            raise SystemExit(1)
        loss.backward()
        compare(f"deferred, {label}, step {step}", loss, grads_of(wrapped), ref_loss, ref_grads)
print("PRECHECK OK")
