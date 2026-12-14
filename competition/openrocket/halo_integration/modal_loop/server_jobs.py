"""The Inkling 2 vLLM server image on Modal, built from the repo's Dockerfile.vllm flattened to its inkling2 path.

Modal's builder resolves a stage name written as `engine-${VLLM_ENGINE}` with the ARG's default, whatever build_args
say. Run from the repository root with HALO_DIR set to a Halo checkout with halo_patches/ applied:

    modal run halo_integration/modal_loop/server_jobs.py::check
"""

import json
import os
import pathlib
import subprocess
import tempfile
import time
import urllib.request

import modal  # ty: ignore[import-not-found]

# Deploying needs a Halo checkout with this repository's halo_patches/ applied; inside a container the image holds it.
REPO = pathlib.Path(os.environ.get("HALO_DIR") or "/workspace")
if modal.is_local() and not (REPO / "Dockerfile.vllm").is_file():
    raise SystemExit("Set HALO_DIR to a Halo checkout with halo_patches/ applied (see halo_patches/README.md).")
# Modal refuses a whole app that holds a GPU function while the workspace has no payment method: an empty
# HALO_MODAL_GPU registers the GPU job as a CPU function, so the CPU entry points still run.
GPU = os.environ.get("HALO_MODAL_GPU", "B200") or None
ENGINE = "inkling2"
SKIPPED_STAGES = {"engine-release", "server-release"}

app = modal.App("halo-mini-all-linear-server")


def flatten_dockerfile(source: str) -> str:
    """Flatten Dockerfile.vllm into one stage for ENGINE.

    The other engine's stages are dropped, every later FROM is folded into the first, and each ARG is given the value
    Docker would resolve for it.

    Args:
        source: The text of Dockerfile.vllm.

    Returns:
        The flattened Dockerfile text.
    """
    defaults: dict[str, str] = {"VLLM_ENGINE": ENGINE}
    lines: list[str] = []
    keep, in_stage = True, False
    for line in source.splitlines():
        words = line.split()
        if words[:1] == ["ARG"]:
            name, _, default = words[1].partition("=")
            if not in_stage:
                defaults.setdefault(name, default)
                continue
            if keep:
                lines.append(f"ARG {name}={defaults[name]}" if not default and name in defaults else line)
            continue
        if words[:1] == ["FROM"]:
            name = words[3] if len(words) > 3 else "final"
            keep = name not in SKIPPED_STAGES
            if keep and not in_stage:
                base = words[1]
                for arg, value in defaults.items():
                    base = base.replace("${" + arg + "}", value)
                lines.append(f"FROM {base}")
                in_stage = True
            elif not in_stage:
                continue
            continue
        if keep and in_stage:
            lines.append(line)
    return "\n".join(lines) + "\n"


def _outside_server_build_context(path: pathlib.Path) -> bool:
    """Report whether a path is excluded from the server image's build context.

    Dockerfile.vllm copies only the licenses, uv.lock and docker/.

    Args:
        path: A path relative to the build context root.

    Returns:
        True when the path is not one the Dockerfile copies.
    """
    return not (path.parts[0] == "docker" or str(path) in {"LICENSE", "APACHE-2.0.txt", "uv.lock"})


_FLAT = pathlib.Path(tempfile.gettempdir()) / "Dockerfile.vllm-inkling2.flat"
if modal.is_local():
    _FLAT.write_text(flatten_dockerfile((REPO / "Dockerfile.vllm").read_text()))

server_image = (
    modal.Image.from_dockerfile(str(_FLAT), context_dir=str(REPO), ignore=_outside_server_build_context)
    .entrypoint([])
    # Modal reads the image's Python version through `python`, and the vLLM base ships only `python3` (upstream
    # main links it in the Dockerfile, whitecircle/halo#429).
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    # Halo's sitecustomize comes first on the image's PYTHONPATH, so Modal's own never runs (human-docs/modal.md).
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
)


@app.function(image=server_image, cpu=4, memory=16384, timeout=1800)
def server_image_check() -> str:
    """Report the engine build and verify the Inkling 2 source patch is applied.

    The patch adds expert LoRA on the quantized experts.

    Returns:
        The installed vLLM version.
    """
    version = subprocess.run(
        ["python3", "-c", "import vllm; print(vllm.__version__)"], capture_output=True, text=True, check=True
    ).stdout.strip()
    subprocess.run(["python3", "patch_vllm_inkling2.py", "--verify"], cwd="/opt/halo", check=True)
    return version


volume = modal.Volume.from_name("halo-rocket", create_if_missing=True, version=2)
MINI_DIR = "/mnt/halo/models/Inkling-2-Mini"
PROBE_ADAPTERS = "/mnt/halo/probe/adapters"
ADAPTERS = ("all-linear", "expert-b-zeroed", "all-b-zeroed")
PORT = 8000
TEXT = (
    "A model rocket stays stable in flight when its centre of gravity sits ahead of its centre of pressure. "
    "Designers express the gap between the two as a multiple of the body diameter and call it the stability margin. "
    "A margin near one and a half calibres is a common target: with less, a gust can turn the rocket sideways, and "
    "with much more, the rocket leans hard into the wind and loses altitude. Moving mass toward the nose or enlarging "
    "the fins raises the margin, and a heavier motor at the tail lowers it. The margin also changes during the burn, "
    "because the motor loses propellant mass, so it is checked at lift-off and again at burnout."
)


def _post(path: str, body: dict, timeout: float = 600.0) -> dict:
    """POST a JSON body to the local vLLM server.

    Args:
        path: The URL path on the server.
        body: The JSON request body.
        timeout: Seconds to wait for the response.

    Returns:
        The decoded JSON response, or ``{"text": raw}`` when the response is not JSON.
    """
    request = urllib.request.Request(
        f"http://localhost:{PORT}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read().decode()
    try:
        return json.loads(raw)
    except ValueError:
        return {"text": raw}


def _prompt_logprobs(model: str, ids: list[int]) -> list[float | None]:
    """Score each prompt token under a model, the first token left out.

    Args:
        model: The served model or adapter name.
        ids: The prompt token ids.

    Returns:
        One log-prob per token after the first, or None where the server returned no entry.
    """
    body = {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 1}
    entries = _post("/v1/completions", body)["choices"][0]["prompt_logprobs"]
    scores = []
    for token, entry in zip(ids[1:], entries[1:], strict=True):
        found = next((entry[key] for key in (str(token), f"token_id:{token}") if key in entry), None)
        scores.append(None if found is None else found["logprob"])
    return scores


def _mean_abs_gap(a: list, b: list) -> float:
    """Average the absolute difference of two score lists over positions both scored.

    Args:
        a: The first list of log-probs, with None for unscored positions.
        b: The second list, aligned with the first.

    Returns:
        The mean absolute gap.
    """
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if x is not None and y is not None]
    return sum(abs(x - y) for x, y in pairs) / len(pairs)


@app.function(image=server_image, gpu=GPU, cpu=8, memory=65536, volumes={"/mnt/halo": volume}, timeout=2700)
def serve_probe() -> dict:
    """Run the image's expert-LoRA kernel check, then serve the release with the exported adapter.

    The kernel check covers Small's and Mini's shapes. The real release is then served with the exported adapter and
    its two controls, scored on one fixed text.

    Returns:
        Kernel-check output, server readiness, per-adapter load results and log-prob statistics.
    """
    result: dict = {}
    check = subprocess.run(
        ["python3", "/opt/halo/verify_inkling2_expert_lora.py"],
        capture_output=True,
        text=True,
        check=False,
        timeout=1800,
    )
    result["kernel_check_returncode"] = check.returncode
    result["kernel_check"] = [
        line[:200]
        for line in (check.stdout + check.stderr).splitlines()
        if line.startswith(("Inkling", "T=", "  ", "RESULT", "FAIL")) or "Error" in line
    ][-40:]

    log = pathlib.Path("/tmp/vllm.log")
    command = [
        "vllm", "serve", MINI_DIR, "--served-model-name", "mini", "--port", str(PORT),
        "--tensor-parallel-size", "1", "--gpu-memory-utilization", "0.85", "--dtype", "auto",
        "--weight-transfer-config", '{"backend": "nccl"}', "--moe-backend", "triton",
        "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching",
        "--enable-auto-tool-choice", "--tool-call-parser", "inkling", "--reasoning-parser", "inkling",
        "--quantization", "inkling2", "--max-model-len", "16384",
        "--enable-lora", "--max-loras", "4", "--max-cpu-loras", "4", "--max-lora-rank", "16",
    ]  # fmt: skip
    started = time.monotonic()
    with log.open("w") as out:
        server = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT)
    try:
        while True:
            if server.poll() is not None or time.monotonic() - started > 1500:
                lines = log.read_text().splitlines()
                causes = [i for i, line in enumerate(lines) if "Error" in line or "assert" in line]
                result["server_failed_first_error"] = (
                    [line[:300] for line in lines[max(causes[0] - 25, 0) : causes[0] + 6]] if causes else []
                )
                result["server_failed_errors"] = [lines[i][:300] for i in causes][:20]
                return result
            try:
                urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5)
                break
            except OSError:
                time.sleep(5)
        result["server_ready_seconds"] = round(time.monotonic() - started)
        ids = _post("/tokenize", {"model": "mini", "prompt": TEXT})["tokens"]
        result["text_tokens"] = len(ids)
        scores = {"base": _prompt_logprobs("mini", ids), "base-again": _prompt_logprobs("mini", ids)}
        for name in ADAPTERS:
            try:
                load = _post("/v1/load_lora_adapter", {"lora_name": name, "lora_path": f"{PROBE_ADAPTERS}/{name}"})
                result[f"load:{name}"] = str(load)[:200]
                scores[name] = _prompt_logprobs(name, ids)
            except Exception as error:
                detail = error.read().decode()[:600] if hasattr(error, "read") else ""  # ty: ignore[not-callable]
                result[f"load:{name}"] = f"FAILED {type(error).__name__}: {error} {detail}"
        result["unscored_positions"] = {name: sum(v is None for v in values) for name, values in scores.items()}
        result["mean_nll"] = {
            name: -sum(v for v in values if v is not None) / sum(v is not None for v in values)
            for name, values in scores.items()
        }
        pairs = (
            ("base", "base-again"),
            ("all-b-zeroed", "base"),
            ("expert-b-zeroed", "base"),
            ("all-linear", "base"),
            ("all-linear", "expert-b-zeroed"),
        )
        result["mean_abs_logprob_gap"] = {
            f"{a} vs {b}": _mean_abs_gap(scores[a], scores[b]) for a, b in pairs if a in scores and b in scores
        }
        result["server_log_lora_lines"] = [
            line[:240] for line in log.read_text().splitlines() if "lora" in line.lower() or "ERROR" in line
        ][-20:]
        return result
    finally:
        server.terminate()
        pathlib.Path("/mnt/halo/probe").mkdir(parents=True, exist_ok=True)
        pathlib.Path("/mnt/halo/probe/vllm.log").write_text(log.read_text())
        volume.commit()


@app.local_entrypoint()
def stage2() -> None:
    """Serve the probe adapters and print the scoring results."""
    print(json.dumps(serve_probe.remote(), indent=1)[:8000])


@app.local_entrypoint()
def check() -> None:
    """Print the server image's vLLM build after verifying the source patch."""
    print("server image vLLM build:", server_image_check.remote())
