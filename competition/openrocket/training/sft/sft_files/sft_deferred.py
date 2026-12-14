"""Halo's SFT script with Inkling-2-Mini's message read moved inside the looped layers' checkpoints, and one line per
training step and rank: row length, seconds and peak memory."""

import importlib.util
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deferred_messages import install_deferred_messages  # noqa: E402

from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from halo.models.introspection.unwrapping import base_transformers_model  # noqa: E402

RANK = int(os.environ.get("RANK", "0"))


def main() -> None:
    spec = importlib.util.spec_from_file_location("halo_sft_script", "/workspace/scripts/training/sft.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    run_trainer = module.run_trainer

    def patched_run_trainer(trainer, *args, **kwargs):
        layers = install_deferred_messages(base_transformers_model(trainer.model))
        print(f"SFT_PATCH rank={RANK} looped_layers={layers}", flush=True)
        training_step = trainer.training_step

        def timed_step(model, inputs, *step_args, **step_kwargs):
            torch.cuda.reset_peak_memory_stats()
            started = time.time()
            loss = training_step(model, inputs, *step_args, **step_kwargs)
            torch.cuda.synchronize()
            print(
                f"SFT_STEP rank={RANK} tokens={inputs['input_ids'].shape[-1]} seconds={time.time() - started:.1f} "
                f"peak_gib={torch.cuda.max_memory_allocated() / 2**30:.1f} "
                f"reserved_gib={torch.cuda.max_memory_reserved() / 2**30:.1f} loss={float(loss):.5f}",
                flush=True,
            )
            return loss

        trainer.training_step = timed_step
        return run_trainer(trainer, *args, **kwargs)

    module.run_trainer = patched_run_trainer
    sys.argv = ["sft.py", *sys.argv[1:]]
    with_distributed_teardown(module.main)()


if __name__ == "__main__":
    main()
