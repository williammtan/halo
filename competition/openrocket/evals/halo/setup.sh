#!/usr/bin/env bash
# Prepare a local Halo eval on macOS or Linux (tried on aarch64): a Python 3.12 venv with the packages the recorded runs
# used, the competition brief dataset, and the Qwen4-35B-A3B tokenizer the episode budget counts with. Everything goes
# under runs/.
# Usage: HALO_DIR=~/path/to/halo evals/halo/setup.sh
set -euo pipefail
: "${HALO_DIR:?Set HALO_DIR to your Halo checkout}"
REPO=$(cd "$(dirname "$0")/../.." && pwd)
VENV=$REPO/runs/halo-eval-venv

uv venv "$VENV" --python 3.12
uv pip install --python "$VENV/bin/python" -r "$REPO/evals/halo/requirements.txt" -e "$REPO"

cd "$REPO"
if [ ! -d runs/halo-competition-tier1 ]; then
  PYTHONPATH="$REPO" "$VENV/bin/python" -m halo_integration.dataset_briefs --out runs/halo-competition-tier1
fi

# Qwen publishes a transformers-compatible tokenizer beside the model; the episode budget counts tokens with it.
"$VENV/bin/python" - <<'PY'
from pathlib import Path

from huggingface_hub import hf_hub_download

out = Path("runs/tokenizers/qwen4-35b-a3b-compat")
out.mkdir(parents=True, exist_ok=True)
for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
    (out / name).write_bytes(Path(hf_hub_download("Qwen/Qwen4-35B-A3B", f"tokenizer-compat/{name}")).read_bytes())
print(f"Tokenizer saved to {out}")
PY
echo "Halo eval ready: $VENV"
