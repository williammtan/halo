"""CPU pre-check of the SFT start-up patch in the Halo image. HALO_DIR=<checkout> uvx modal run precheck.py"""

import os
import subprocess
from pathlib import Path

import modal

REPO = Path(os.environ.get("HALO_DIR", "/workspace"))
HERE = Path(__file__).resolve().parent
app = modal.App("halo-mini-sft-precheck")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env({"PYTHONPATH": "/workspace", "HALO_IN_CONTAINER": "1"})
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
    .add_local_dir(str(HERE / "sft_files"), "/sft")
)


@app.function(image=image, cpu=8, memory=16384, timeout=600)
def check() -> str:
    run = subprocess.run(
        ["python", "/sft/precheck_fsdp2.py"],
        cwd="/workspace",
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    return f"returncode {run.returncode}\n" + (run.stdout + run.stderr)[-6000:]


@app.local_entrypoint()
def main() -> None:
    print(check.remote())
