"""Download the Inkling-2-Mini release onto the halo-rocket volume of the current Modal workspace."""

import modal

REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
MINI_DIR = "/mnt/halo/models/Inkling-2-Mini"

app = modal.App("fetch-mini")
models = modal.Volume.from_name("halo-rocket", create_if_missing=True, version=2)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_transfer]>=0.34")


@app.function(image=image, cpu=8, memory=16384, volumes={"/mnt/halo": models}, timeout=3600,
              secrets=[modal.Secret.from_name("huggingface")])  # fmt: skip
def fetch() -> list:
    import os  # noqa: PLC0415
    import pathlib  # noqa: PLC0415

    from huggingface_hub import snapshot_download  # noqa: PLC0415

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    snapshot_download("thinkingmachines/Inkling-2-Mini", revision=REVISION, local_dir=MINI_DIR)
    models.commit()
    return sorted((path.name, path.stat().st_size) for path in pathlib.Path(MINI_DIR).iterdir() if path.is_file())


@app.local_entrypoint()
def main() -> None:
    for name, size in fetch.remote():
        print(f"{size:>14,d}  {name}")
