"""Modal jobs that validate all-linear LoRA (attention + routed experts) on Inkling-2-Mini.

Stage 0, CPU only: build both images, run the touched CPU tests in the trainer image, download the release.
Run from the repository root with HALO_DIR set to a Halo checkout with halo_patches/ applied:
    modal run halo_integration/modal_loop/trainer_jobs.py::stage0
"""

import itertools
import json
import os
import pathlib
import shutil
import subprocess
import threading

import modal  # ty: ignore[import-not-found]

# Deploying needs a Halo checkout with this repository's halo_patches/ applied; inside a container the image holds it.
REPO = pathlib.Path(os.environ.get("HALO_DIR") or "/workspace")
if modal.is_local() and not (REPO / "Dockerfile.vllm").is_file():
    raise SystemExit("Set HALO_DIR to a Halo checkout with halo_patches/ applied (see halo_patches/README.md).")
# Modal refuses a whole app that holds a GPU function while the workspace has no payment method: an empty
# HALO_MODAL_GPU registers the GPU job as a CPU function, so the CPU entry points still run.
GPU = os.environ.get("HALO_MODAL_GPU", "H100") or None
# Halo ships one trainer image per GPU generation: Hopper cards (H100, H200) take the hopper tag.
TRAINER_TAG = os.environ.get("HALO_MODAL_TRAINER_TAG") or (
    "hopper-1.3.0" if (GPU or "").startswith("H") else "blackwell-1.3.0"
)
MINI = "thinkingmachines/Inkling-2-Mini"
MINI_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
MINI_DIR = "/mnt/halo/models/Inkling-2-Mini"
# Files the touched code paths own: the cherry-picked commits and the Mini expert-adapter gate.
CPU_TESTS = (
    "tests/cpu/checkpoint/test_export_engine_adapter.py",
    "tests/cpu/grpo/test_adapter_sync.py",
    "tests/cpu/grpo/test_grpo_weight_sync_ep_family_gate.py",
    "tests/cpu/models/test_inkling2_loop.py",
    "tests/cpu/weight_sync/test_vllm_image_tags.py",
    "tests/cpu/config/test_examples_parse.py",
    "tests/cpu/config/test_stack_versions_in_sync.py",
)

app = modal.App("halo-mini-all-linear")
volume = modal.Volume.from_name("halo-rocket", create_if_missing=True, version=2)

trainer_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{TRAINER_TAG}")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "HALO_DATA_ROOT": "/mnt/halo",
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

with trainer_image.imports():
    import torch  # ty: ignore[import-not-found]
    from datasets import load_dataset  # ty: ignore[import-not-found]
    from safetensors.torch import load_file, save_file  # ty: ignore[import-not-found]


@app.function(image=trainer_image, cpu=16, memory=65536, timeout=3600)
def cpu_tests() -> int:
    """Run the touched CPU tests in the trainer image.

    Returns:
        The pytest return code.
    """
    command = ["python", "-m", "pytest", *CPU_TESTS, "-q", "-p", "no:cacheprovider"]
    return subprocess.run(command, cwd="/workspace", check=False).returncode


@app.function(image=trainer_image, cpu=8, memory=16384, volumes={"/mnt/halo": volume}, timeout=3600)
def download_mini() -> str:
    """Download the pinned Mini release onto the volume.

    Returns:
        The size of the downloaded directory, as printed by ``du -sh``.
    """
    subprocess.run(
        ["hf", "download", MINI, "--revision", MINI_REVISION, "--local-dir", MINI_DIR, "--quiet"], check=True
    )
    volume.commit()
    return subprocess.run(["du", "-sh", MINI_DIR], capture_output=True, text=True, check=True).stdout.strip()


PROBE = "/mnt/halo/probe"
PROBE_DATA = f"{PROBE}/ultrachat-probe.jsonl"
PROBE_RUN = f"{PROBE}/run"
PROBE_ADAPTERS = f"{PROBE}/adapters"
PROBE_STEPS = 8
# The shipped Mini SFT recipe with LoRA on the five attention projections and both expert projections, at EP1 so
# the EP layer builds the native expert adapters.
PROBE_RECIPE = f"""\
model_name_or_path: {MINI_DIR}
pad_token: "<|endoftext|>"
expert_parallel_size: 1
moe_balancing: none
use_peft: true
lora_r: 16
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
dataset:
- {PROBE_DATA}
conversation_field: messages
assistant_message_template: "<|message_model|>"
test_size: 0.05
dataset_num_proc: 4
packing: true
max_length: 4096
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: 2
gradient_checkpointing_kwargs:
  use_reentrant: true
learning_rate: 1.0e-04
lr_scheduler_type: constant
max_steps: {PROBE_STEPS}
output_dir: {PROBE_RUN}
save_strategy: steps
save_steps: {PROBE_STEPS}
eval_strategy: "no"
logging_steps: 1
report_to: none
seed: 42
"""


@app.function(image=trainer_image, cpu=4, memory=8192, volumes={"/mnt/halo": volume}, timeout=1800)
def make_probe_dataset(rows: int = 256) -> int:
    """Write the first rows of streamed UltraChat as the probe's SFT dataset.

    Args:
        rows: How many conversations to write.

    Returns:
        The number of rows requested.
    """
    stream = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    pathlib.Path(PROBE).mkdir(parents=True, exist_ok=True)
    with pathlib.Path(PROBE_DATA).open("w") as out:
        out.writelines(json.dumps({"messages": row["messages"]}) + "\n" for row in itertools.islice(stream, rows))
    volume.commit()
    return rows


def _peak_gpu_memory_mib(stop: threading.Event) -> list[int]:
    """Start a thread that tracks the highest GPU memory in use across all devices.

    Args:
        stop: Event that ends the watcher once set.

    Returns:
        A one-element list holding the peak in MiB, updated by the watcher thread.
    """
    peak = [0]

    def watch() -> None:
        """Poll nvidia-smi once a second and record the highest memory use seen."""
        while not stop.is_set():
            used = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.split()
            peak[0] = max([peak[0], *map(int, used)])
            stop.wait(1.0)

    threading.Thread(target=watch, daemon=True).start()
    return peak


@app.function(image=trainer_image, gpu=GPU, cpu=8, memory=65536, volumes={"/mnt/halo": volume}, timeout=2400)
def train_probe() -> dict:
    """Train a few SFT steps on Mini with attention and expert LoRA, then export the adapter.

    The adapter is exported as vLLM loads it, beside two controls: the same adapter with its expert B zeroed, and
    with every B zeroed.

    Returns:
        Training and export results: return codes, peak GPU memory, loss lines and adapter statistics.
    """
    recipe = pathlib.Path(PROBE) / "mini-all-linear-probe.yaml"
    recipe.write_text(PROBE_RECIPE)
    shutil.rmtree(PROBE_RUN, ignore_errors=True)
    shutil.rmtree(PROBE_ADAPTERS, ignore_errors=True)
    log = pathlib.Path(PROBE) / "train.log"
    stop = threading.Event()
    peak = _peak_gpu_memory_mib(stop)
    with log.open("w") as out:
        train = subprocess.run(
            ["python", "scripts/training/sft.py", str(recipe)],
            cwd="/workspace",
            stdout=out,
            stderr=subprocess.STDOUT,
            check=False,
        )
    stop.set()
    lines = log.read_text().splitlines()
    result = {
        "train_returncode": train.returncode,
        "peak_gpu_memory_mib": peak[0],
        "loss_lines": [line[:300] for line in lines if "'loss'" in line or '"loss"' in line][-PROBE_STEPS:],
        "tail": [line[:300] for line in lines[-40:]],
    }
    if train.returncode != 0:
        volume.commit()
        return result
    checkpoint = f"{PROBE_RUN}/checkpoint-{PROBE_STEPS}"
    exported = pathlib.Path(PROBE_ADAPTERS) / "all-linear"
    export = subprocess.run(
        [
            "python",
            "scripts/after_training/export_engine_adapter.py",
            "--adapter_dir",
            checkpoint,
            "--output_dir",
            str(exported),
        ],
        cwd="/workspace",
        capture_output=True,
        text=True,
        check=False,
    )
    result["export_returncode"] = export.returncode
    result["export_tail"] = (export.stdout + export.stderr).splitlines()[-25:]
    if export.returncode == 0:
        weights = next(exported.glob("*.safetensors"))
        state = load_file(str(weights))
        result["exported_keys"] = len(state)
        result["exported_expert_keys"] = sum(".experts." in key for key in state)
        result["exported_examples"] = sorted(state)[:3] + sorted(key for key in state if ".experts." in key)[:4]
        result["expert_b_abs_mean"] = float(
            torch.stack([v.float().abs().mean() for k, v in state.items() if ".experts." in k and "lora_B" in k]).mean()
        )
        for name, zeroed in (
            ("expert-b-zeroed", lambda key: ".experts." in key and "lora_B" in key),
            ("all-b-zeroed", lambda key: "lora_B" in key),
        ):
            variant = pathlib.Path(PROBE_ADAPTERS) / name
            shutil.copytree(exported, variant)
            save_file(
                {key: torch.zeros_like(value) if zeroed(key) else value for key, value in state.items()},
                str(variant / weights.name),
            )
        result["adapter_config"] = json.loads(next(exported.glob("adapter_config.json")).read_text())
    volume.commit()
    return result


@app.function(image=trainer_image, gpu=GPU, cpu=8, memory=65536, volumes={"/mnt/halo": volume}, timeout=3000)
def memory_probe(lengths: list[int]) -> list[dict]:
    """Measure peak GPU memory of two all-linear LoRA steps at each packed row length.

    The allocator setting is the one Halo's Modal recipe uses. Each length is its own process, so one that runs out
    of memory does not end the others.

    Args:
        lengths: Packed row lengths to measure.

    Returns:
        One result per length: return code, peak GPU memory, last step line and any out-of-memory lines.
    """
    results = []
    for length in lengths:
        recipe_text = PROBE_RECIPE
        for old, new in (
            ("max_length: 4096\n", f"max_length: {length}\n"),
            (f"max_steps: {PROBE_STEPS}\n", "max_steps: 2\n"),
            ("save_strategy: steps\n", 'save_strategy: "no"\n'),
            (f"save_steps: {PROBE_STEPS}\n", ""),
            (f"output_dir: {PROBE_RUN}\n", f"output_dir: {PROBE}/memory-{length}\n"),
        ):
            assert recipe_text.count(old) == 1, old
            recipe_text = recipe_text.replace(old, new)
        recipe = pathlib.Path(PROBE) / f"memory-{length}.yaml"
        recipe.write_text(recipe_text)
        log = pathlib.Path(PROBE) / f"memory-{length}.log"
        stop = threading.Event()
        peak = _peak_gpu_memory_mib(stop)
        with log.open("w") as out:
            run = subprocess.run(
                ["python", "scripts/training/sft.py", str(recipe)],
                cwd="/workspace",
                stdout=out,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
                check=False,
            )
        stop.set()
        lines = log.read_text().splitlines()
        steps = [line for line in lines if "num_attended_tokens_seen" in line]
        results.append(
            {
                "max_length": length,
                "returncode": run.returncode,
                "peak_gpu_memory_mib": peak[0],
                "last_step": steps[-1][:260] if steps else None,
                "error": [line[:240] for line in lines if "OutOfMemory" in line or "out of memory" in line][-2:],
            }
        )
    volume.commit()
    return results


@app.local_entrypoint()
def memory(lengths: str = "2048,8192,12288") -> None:
    """Print the memory probe's results for a comma-separated list of row lengths.

    Args:
        lengths: Packed row lengths, comma-separated.
    """
    print(json.dumps(memory_probe.remote([int(length) for length in lengths.split(",")]), indent=1))


@app.local_entrypoint()
def stage1() -> None:
    """Build the probe dataset, then train and export the probe adapter."""
    print("probe rows:", make_probe_dataset.remote())
    print(json.dumps(train_probe.remote(), indent=1)[:6000])


@app.local_entrypoint()
def stage0() -> None:
    """Run the CPU tests and download the release in parallel.

    Raises:
        SystemExit: With the pytest return code when the CPU tests fail.
    """
    tests, download = cpu_tests.spawn(), download_mini.spawn()
    print("release on the volume:", download.get())
    returncode = tests.get()
    print("CPU tests return code:", returncode)
    if returncode != 0:
        raise SystemExit(returncode)
