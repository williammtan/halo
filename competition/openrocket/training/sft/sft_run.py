"""Modal job: LoRA SFT of Inkling-2-Mini on the Inkling-2-Small rollouts (EP1, one card, fused loss).

Run from this folder with HALO_DIR set to the ``sft-fused-loss`` checkout:
    uvx modal volume put halo-rocket <save_to_disk dir> sft/q05-ctx73k
    HALO_DIR=<checkout> HALO_MODAL_GPU=B300 uvx modal run --detach sft_run.py --name <run> [--max-steps N] [--resume]
The run's checkpoints and log land in the ``halo-rocket`` volume under ``sft-runs/<run>``.
"""

import os
import pathlib
import subprocess
import threading
import time

import modal  # ty: ignore[import-not-found]

REPO = pathlib.Path(os.environ.get("HALO_DIR") or "/workspace")
if modal.is_local() and not (REPO / "scripts/training/sft.py").is_file():
    raise SystemExit("Set HALO_DIR to a Halo checkout.")
GPU = os.environ.get("HALO_MODAL_GPU", "B200")
CARDS = int(os.environ.get("HALO_MODAL_CARDS", "1"))
TIMEOUT = int(os.environ.get("SFT_TIMEOUT", str(24 * 3600)))
HERE = pathlib.Path(__file__).resolve().parent
MINI_DIR = "/mnt/halo/models/Inkling-2-Mini"
RUNS = "/mnt/halo/sft-runs"
# 1,851 train rows at 16 per step: 116 steps an epoch, so 58 is every half epoch.
RECIPE = """\
model_name_or_path: {model}
pad_token: "<|endoftext|>"
expert_parallel_size: 1
moe_balancing: none
use_peft: true
lora_r: 32
lora_alpha: 32
lora_dropout: 0.0
lora_target_modules:
- q_proj.linear
- k_proj.linear
- v_proj.linear
- relative_position_bias.linear
- o_proj.linear
- gate_up_proj
- down_proj
liger_kernel_config:
  fused_linear_cross_entropy: true
dataset:
- {dataset}
conversation_field: messages
tools_field: tools
train_on_completions_only: true
assistant_message_template: "<|message_model|>"
dataset_num_proc: 8
packing: false
max_length: {max_length}
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: {accumulation}
gradient_checkpointing_kwargs:
  use_reentrant: true
learning_rate: {learning_rate}
lr_scheduler_type: cosine_with_min_lr
lr_scheduler_kwargs:
  min_lr_rate: 0.1
warmup_steps: 6
weight_decay: 0.0
max_grad_norm: 1.0
num_train_epochs: {epochs}
max_steps: {max_steps}
output_dir: {out}/trainer
save_strategy: steps
save_steps: {interval}
save_total_limit: 3
eval_strategy: "{strategy}"
eval_steps: {interval}
logging_steps: 1
report_to: wandb
run_name: {name}
disable_tqdm: true
seed: 42
"""

app = modal.App("halo-mini-sft")
volume = modal.Volume.from_name("halo-rocket", version=2)

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "HALO_DATA_ROOT": "/mnt/halo",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(
        str(REPO),
        "/workspace",
        ignore=[
            ".git",
            ".claude",
            "wandb",
            "checkpoints",
            "**/__pycache__",
            "**/*.pyc",
            ".ruff_cache",
            ".pytest_cache",
        ],
    )
)
if modal.is_local():
    image = image.add_local_dir(str(HERE / "sft_files"), "/sft")


@app.function(
    image=image,
    gpu=f"{GPU}:{CARDS}",
    cpu=8 * CARDS,
    memory=49152 * CARDS,
    volumes={"/mnt/halo": volume},
    timeout=TIMEOUT,
    secrets=[modal.Secret.from_name("halo-wandb")],
)
def train(
    name: str,
    dataset: str,
    epochs: float,
    max_steps: int,
    max_length: int,
    learning_rate: float,
    interval: int,
    resume: bool,
    accumulation: int,
    evaluate: bool,
    budget_s: int,
    cards: int,
) -> int:
    out = pathlib.Path(RUNS) / name
    out.mkdir(parents=True, exist_ok=True)
    recipe = out / "recipe.yaml"
    recipe.write_text(
        RECIPE.format(
            model=MINI_DIR,
            dataset=dataset,
            epochs=epochs,
            max_steps=max_steps,
            max_length=max_length,
            learning_rate=learning_rate,
            interval=interval,
            accumulation=accumulation,
            strategy="steps" if evaluate else "no",
            out=out,
            name=name,
        )
    )
    # ``cards`` comes from the caller: the container does not see the launch machine's HALO_MODAL_CARDS.
    launcher = ["torchrun", f"--nproc_per_node={cards}"] if cards > 1 else ["python"]
    command = [*launcher, "/sft/sft_deferred.py", str(recipe)]
    if resume:
        command.append("--resume_from_checkpoint=true")
    with (out / "run.log").open("a") as log:
        process = subprocess.Popen(
            command,
            cwd="/workspace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env={**os.environ, "WANDB_PROJECT": "halo-rocket"},
        )
        started = time.time()
        killer = threading.Timer(budget_s, lambda: subprocess.run(["pkill", "-9", "-f", "sft_deferred"], check=False))
        killer.start()
        for count, line in enumerate(process.stdout):
            log.write(line)
            print(f"[+{time.time() - started:.0f}s] {line[:600].rstrip()}", flush=True)
            if count % 200 == 0:
                log.flush()
                volume.commit()
        returncode = process.wait()
        killer.cancel()
    volume.commit()
    return returncode


@app.local_entrypoint()
def main(
    name: str,
    dataset: str = "/mnt/halo/sft/q05-ctx73k",
    epochs: float = 1.0,
    max_steps: int = -1,
    max_length: int = 73000,
    learning_rate: float = 2.0e-4,
    interval: int = 58,
    resume: bool = False,
    accumulation: int = 16,
    evaluate: bool = True,
    budget_s: int = 24 * 3600 - 300,
) -> None:
    code = train.remote(
        name,
        dataset,
        epochs,
        max_steps,
        max_length,
        learning_rate,
        interval,
        resume,
        accumulation,
        evaluate,
        budget_s,
        CARDS,
    )
    print("returncode", code)
