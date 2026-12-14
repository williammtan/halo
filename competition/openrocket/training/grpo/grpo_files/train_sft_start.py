"""Halo's environmental GRPO on the rocket environment, started from a saved SFT adapter, with Inkling-2-Mini's
message read moved inside the looped layers' checkpoints."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deferred_messages import install_deferred_messages  # noqa: E402

import scripts.training.grpo.environmental as environmental  # noqa: E402
from halo.checkpoint.parallel.adapters import restore_adapters  # noqa: E402
from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from halo.models.introspection.unwrapping import base_transformers_model  # noqa: E402
from halo_integration.competition_env import register_competition  # noqa: E402
from halo_integration.environment import register_classroom  # noqa: E402


def main() -> None:
    run_trainer = environmental.run_trainer

    def patched_run_trainer(trainer, *args, **kwargs):
        start = os.environ.get("SFT_ADAPTER")
        # A resumed run restores its own adapter; only a fresh one starts from the SFT save.
        if start and not trainer.args.resume_from_checkpoint:
            restored = restore_adapters(start, trainer.model, is_cp_mode=False)
            if restored is None:
                raise SystemExit(f"No adapter found under {start}")
            print(f"GRPO_START adapter restored from {restored}", flush=True)
        layers = install_deferred_messages(base_transformers_model(trainer.model))
        print(f"GRPO_START deferred message read on {layers} looped layers", flush=True)
        return run_trainer(trainer, *args, **kwargs)

    environmental.run_trainer = patched_run_trainer
    register_classroom()
    register_competition()
    with_distributed_teardown(environmental.main)()


if __name__ == "__main__":
    main()
