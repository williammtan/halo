"""Run environmental GRPO on Inkling-2-Mini as two Modal containers: a Halo trainer and its vLLM rollout server.

Modal runs one image per container, so the trainer and the server cannot share one. The trainer dials a relay on its
own localhost, the server sits behind a relay and a public tunnel, and each adapter version crosses on a volume both
mount at one path (relay.py). docs/handoff/HANDOFF.md has the full procedure.

Run from this directory, with HALO_DIR set to a Halo checkout that has halo_patches/ applied:

    modal deploy live_loop.py                     # once, and after any change here or in the environment code
    python drive.py check                         # CPU only: the recipe parses and the environment builds
    python drive.py smoke --keep-server           # 3 steps of 8 rollouts; the server stays up for the next try
    python drive.py run                           # the recipe's own steps and group, independent of this machine
    python drive.py eval RUN/STEP                 # score a checkpoint and the base model on every brief
"""

import hashlib
import json
import os
import pathlib
import secrets
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any

import modal  # ty: ignore[import-not-found]
import relay

# Deploying needs a Halo checkout with this repository's halo_patches/ applied; inside a container the image holds it.
REPO = pathlib.Path(os.environ.get("HALO_DIR") or "/workspace")
if modal.is_local() and not (REPO / "Dockerfile.vllm").is_file():
    raise SystemExit("Set HALO_DIR to a Halo checkout with halo_patches/ applied (see halo_patches/README.md).")
# The rocket environment checkout the trainer image copies: this repository, or the one HALO_ROCKET_DIR names.
ROCKET = pathlib.Path(
    os.environ.get("HALO_ROCKET_DIR")
    or (pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else "/rocket")
)
# An empty HALO_MODAL_GPU registers the GPU functions without one, so the CPU entry points run in a workspace that
# cannot start GPUs yet.
GPU = os.environ.get("HALO_MODAL_GPU", "B200") or None
MINI_DIR = "/mnt/halo/models/Inkling-2-Mini"
DATASET = "/mnt/halo/data/halo-competition-overfit"
BRIEF = "koshien-2026-qualifier-b"
RUNS = "/mnt/halo/runs"
ADAPTERS = "/mnt/adapters"
RECIPE = "/rocket/halo_integration/inkling-2-mini-overfit.yaml"
ENGINE_PORT, RELAY_PORT = 8001, 8000
# A server no trainer has touched for this long stops itself.
IDLE_LIMIT_SECONDS = 1200
OPENROCKET_JAR = "/opt/openrocket/OpenRocket-24.12.jar"
OPENROCKET_SHA256 = "4959b72f52f5f607941e9722abbb7b7f0c4a38ebbbf84204a329db9f31c4f897"
SKIPPED_STAGES = {"engine-release", "server-release"}
IGNORED = [
    ".git",
    ".claude",
    "wandb",
    "checkpoints",
    "runs",
    "**/__pycache__",
    "**/*.pyc",
    ".ruff_cache",
    ".pytest_cache",
]

app = modal.App("halo-mini-live-loop")
models = modal.Volume.from_name("halo-rocket", create_if_missing=True, version=2)
adapters = modal.Volume.from_name("halo-rocket-adapters", create_if_missing=True, version=2)
rendezvous = modal.Dict.from_name("halo-relay-rendezvous", create_if_missing=True)
# WANDB_API_KEY, for the trainer alone. Halo's trainer names the W&B project itself (environmental-grpo).
wandb_secret = modal.Secret.from_name("halo-wandb")

# The Halo trainer image with what the rocket environment grades with (docker/halo-openrocket.Dockerfile): Java,
# OpenRocket 24.12 and orhelper.
trainer_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .apt_install("openjdk-17-jre-headless", "curl", "ca-certificates")
    .run_commands(
        "mkdir -p /opt/openrocket"
        f" && curl -fsSL -o {OPENROCKET_JAR}"
        " https://github.com/openrocket/openrocket/releases/download/release-24.12/OpenRocket-24.12.jar"
        f" && echo '{OPENROCKET_SHA256}  {OPENROCKET_JAR}' | sha256sum -c -"
        ' && ln -s "$(dirname "$(dirname "$(readlink -f "$(which java)")")")" /opt/java',
        "pip install --no-cache-dir 'orhelper==0.2.1'",
    )
    .env(
        {
            "PYTHONPATH": "/workspace:/rocket",
            "HALO_IN_CONTAINER": "1",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "HALO_DATA_ROOT": "/mnt/halo",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "OPENROCKET_APP": OPENROCKET_JAR,
            "JAVA_HOME": "/opt/java",
        }
    )
    .add_local_dir(str(REPO), "/workspace", ignore=IGNORED)
    .add_local_dir(str(ROCKET / "openrocket_env"), "/rocket/openrocket_env", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(str(ROCKET / "halo_integration"), "/rocket/halo_integration", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_python_source("relay")
)

# PyYAML ships in the trainer image and need not be installed where this file is deployed from.
with trainer_image.imports():
    import yaml  # ty: ignore[import-not-found]


def flatten_dockerfile(source: str) -> str:
    """Rewrite Halo's Dockerfile.vllm as one stage for the inkling2 engine.

    Modal's builder resolves a stage name written as `engine-${VLLM_ENGINE}` with the ARG's default, whatever
    build_args say, so the stages for the other engine are dropped here.

    Args:
        source: The text of Dockerfile.vllm.

    Returns:
        The flattened Dockerfile.
    """
    defaults: dict[str, str] = {"VLLM_ENGINE": "inkling2"}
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
    """Tell Modal which files to leave out of the server image's build context.

    Args:
        path: A path relative to the Halo checkout.

    Returns:
        True for everything Dockerfile.vllm does not copy: it takes only the licenses, uv.lock and docker/.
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
    .add_local_python_source("relay")
)


def _retrying(action, attempts: int = 5):
    """Wrap ``action`` with a few retries.

    A volume reload refuses while a file under the mount is still open.

    Args:
        action: The call to make.
        attempts: How many times to try.

    Returns:
        A function that makes the call and raises only after the last attempt fails.
    """

    def run() -> None:
        for attempt in range(attempts):
            try:
                action()
            except Exception:
                if attempt == attempts - 1:
                    raise
                time.sleep(1.0)
            else:
                return

    return run


@app.function(
    image=server_image, gpu=GPU, cpu=8, memory=65536, volumes={"/mnt/halo": models, ADAPTERS: adapters}, timeout=86400
)
def serve(run: str, token: str, max_model_len: int = 32768) -> None:
    """Serve the Mini release with vLLM behind the server relay and a public tunnel.

    LoRA is enabled on every module the engine serves. The function publishes the tunnel's URL and runs until the
    run's stop flag is set, the engine exits, or no trainer has sent a heartbeat for IDLE_LIMIT_SECONDS.

    Args:
        run: The server run ID, the key of its rendezvous entries.
        token: The relay token a trainer must present.
        max_model_len: The served context window in tokens.
    """
    log = pathlib.Path(f"/tmp/vllm-{run}.log")
    command = [
        "vllm", "serve", MINI_DIR, "--port", str(ENGINE_PORT),
        "--tensor-parallel-size", "1", "--gpu-memory-utilization", "0.85", "--dtype", "auto",
        "--weight-transfer-config", '{"backend": "nccl"}', "--moe-backend", "triton",
        "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching",
        "--enable-auto-tool-choice", "--tool-call-parser", "inkling", "--reasoning-parser", "inkling",
        "--quantization", "inkling2", "--max-model-len", str(max_model_len),
        "--enable-lora", "--max-loras", "2", "--max-cpu-loras", "4", "--max-lora-rank", "16",
    ]  # fmt: skip
    with log.open("w") as out:
        engine = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT)
    try:
        started = time.monotonic()
        while True:
            if engine.poll() is not None or time.monotonic() - started > 1800:
                rendezvous[f"url:{run}"] = "FAILED: " + " | ".join(log.read_text().splitlines()[-12:])[:3000]
                return
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{ENGINE_PORT}/health", timeout=5)
                break
            except OSError:
                time.sleep(5)
        server = relay.build_server_relay(
            f"http://127.0.0.1:{ENGINE_PORT}", token, ADAPTERS, refresh=_retrying(adapters.reload)
        )
        relay.serve_in_thread(server, RELAY_PORT, host="0.0.0.0")
        with modal.forward(RELAY_PORT) as tunnel:
            rendezvous[f"beat:{run}"] = time.time()
            rendezvous[f"url:{run}"] = tunnel.url
            while engine.poll() is None and not rendezvous.get(f"stop:{run}"):
                if time.time() - rendezvous.get(f"beat:{run}", 0.0) > IDLE_LIMIT_SECONDS:
                    break
                time.sleep(10)
    finally:
        engine.terminate()
        target = pathlib.Path(RUNS) / run
        target.mkdir(parents=True, exist_ok=True)
        (target / "vllm.log").write_text(log.read_text())
        models.commit()


@app.function(image=trainer_image, cpu=4, memory=8192, volumes={"/mnt/halo": models}, timeout=1800)
def prepare_dataset() -> list[str]:
    """Write the overfit dataset to the volume: the one brief as the train split, every brief as the test split.

    Returns:
        The first files of the dataset on the volume.
    """
    # The export refuses to write over an earlier one, so one on the volume is kept.
    if not (pathlib.Path(DATASET) / "dataset_dict.json").exists():
        subprocess.run(
            ["python", "-m", "halo_integration.dataset_briefs", "--overfit-brief", BRIEF, "--out", DATASET],
            cwd="/rocket",
            check=True,
        )
        models.commit()
    return sorted(str(path.relative_to(DATASET)) for path in pathlib.Path(DATASET).rglob("*") if path.is_file())[:12]


def _recipe(run: str, url: str, adapter_dir: str, overrides: dict) -> str:
    """Write this run's recipe: the repository's overfit recipe with the run's paths, logging and ``overrides``.

    Args:
        run: The run ID, which names the output directory and the W&B run.
        url: The rollout server URL the trainer dials.
        adapter_dir: Directory the trainer publishes adapters to.
        overrides: Recipe keys to set last.

    Returns:
        The path of the written recipe.
    """
    recipe = yaml.safe_load(pathlib.Path(RECIPE).read_text())
    # The model and tokenizer come from the copy on the volume, which holds one revision.
    recipe.pop("model_revision", None)
    recipe["environment_kwargs"].pop("tokenizer_revision", None)
    recipe["environment_kwargs"]["tokenizer_name"] = MINI_DIR
    recipe.update(
        model_name_or_path=MINI_DIR,
        dataset=DATASET,
        rollout_server_url=url,
        rollout_adapter_dir=adapter_dir,
        output_dir=f"{RUNS}/{run}/output",
        logging_steps=1,
        log_phase_times=True,
        report_to="wandb",
        run_name=run,
    )
    recipe.update(overrides)
    path = pathlib.Path(RUNS) / run / "recipe.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(recipe, sort_keys=False))
    return str(path)


@app.function(
    image=trainer_image,
    gpu=GPU,
    cpu=16,
    memory=131072,
    volumes={"/mnt/halo": models, ADAPTERS: adapters},
    secrets=[wandb_secret],
    timeout=86400,
)
def train(run: str, server_run: str, token: str, url: str, overrides: dict) -> dict:
    """Run the trainer against the server at ``url``, through the trainer relay on this container's localhost.

    Args:
        run: The run ID.
        server_run: The server run to send heartbeats to.
        token: The relay token.
        url: The server relay's public URL.
        overrides: Recipe keys to set for this run.

    Returns:
        The trainer's return code, the GPU memory peak, and the log lines worth reading first.
    """
    done = threading.Event()

    def beat() -> None:
        ticks = 0
        while not done.is_set():
            rendezvous[f"beat:{server_run}"] = time.time()
            ticks += 1
            if ticks % 10 == 0:
                try:
                    models.commit()
                except Exception as error:
                    print(f"volume commit skipped: {error!r}"[:200], flush=True)
            done.wait(60)

    threading.Thread(target=beat, daemon=True).start()
    # nvidia-smi's used memory holds the allocator's high-water mark, so its peak is the run's peak reservation.
    gpu_mib = {"peak": 0, "total": 0}

    def watch_gpu() -> None:
        while not done.is_set():
            fields = (
                subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                .stdout.replace(",", " ")
                .split()
            )
            if len(fields) >= 2:
                gpu_mib["peak"] = max(gpu_mib["peak"], int(fields[0]))
                gpu_mib["total"] = int(fields[1])
            done.wait(1.0)

    threading.Thread(target=watch_gpu, daemon=True).start()
    # The heartbeat ends with this call whatever happens: a beat left running would keep an idle server up.
    try:
        port = relay.serve_in_thread(relay.build_trainer_relay(url, token, publish=adapters.commit), 0)
        adapter_dir = f"{ADAPTERS}/{run}"
        pathlib.Path(adapter_dir).mkdir(parents=True, exist_ok=True)
        recipe = _recipe(run, f"http://127.0.0.1:{port}", adapter_dir, overrides)
        log = pathlib.Path(RUNS) / run / "train.log"
        command = ["torchrun", "--nproc_per_node=1", "--module", "halo_integration.train", recipe]
        # A resumed run keeps the log of the steps it already ran.
        with log.open("a" if log.exists() else "w") as out:
            trainer = subprocess.Popen(
                command, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
            )
            assert trainer.stdout is not None  # opened with a stdout pipe above
            for line in trainer.stdout:
                out.write(line)
                if "'loss'" in line or "reward" in line or "Error" in line or "WARNING" in line:
                    print(line.rstrip()[:400], flush=True)
            returncode = trainer.wait()
    finally:
        done.set()
        rendezvous[f"beat:{server_run}"] = time.time()
    lines = log.read_text().splitlines()
    models.commit()
    return {
        "returncode": returncode,
        "gpu_peak_mib": gpu_mib["peak"],
        "gpu_total_mib": gpu_mib["total"],
        "out_of_memory": [line[:300] for line in lines if "OutOfMemory" in line or "out of memory" in line][-2:],
        "packing": [line[-160:] for line in lines if "Packed micro-batches" in line][-1:],
        "steps": [line[:3000] for line in lines if "'loss'" in line][-6:],
        "warnings": sorted({line[:300] for line in lines if "WARNING" in line})[:25],
        "tail": [line[:300] for line in lines[-40:]] if returncode else [],
    }


@app.function(image=trainer_image, cpu=1, memory=2048, volumes={"/mnt/halo": models}, timeout=86400)
def launch(
    overrides: dict, server_run: str | None = None, keep_server: bool = False, resume_run: str | None = None
) -> dict:
    """Train against a server: the live one ``server_run`` names, else a new one started here and waited for.

    The server is stopped afterwards unless ``keep_server``, and stops itself once idle. This is a CPU container, so
    neither GPU waits on the other's start more than it must.

    Args:
        overrides: Recipe keys to set for this run.
        server_run: A live server run to use, or None to start one.
        keep_server: Leave the server up when training ends.
        resume_run: A run to continue in its own output directory. Pass ``resume_from_checkpoint: true`` in
            ``overrides`` with it. This path had not been exercised when it was written.

    Returns:
        The run ID, the server run ID, the wait for the server, and the trainer's result, or an error.
    """
    started = time.monotonic()
    if server_run is None:
        server_run, token = time.strftime("%m%d-%H%M%S-") + secrets.token_hex(3), secrets.token_urlsafe(32)
        rendezvous[f"token:{server_run}"] = token
        serve.spawn(server_run, token)
    token = rendezvous[f"token:{server_run}"]
    try:
        while not (url := rendezvous.get(f"url:{server_run}")):
            if time.monotonic() - started > 2400:
                return {"server_run": server_run, "error": "the server published no URL in 40 minutes"}
            time.sleep(5)
        if url.startswith("FAILED"):
            return {"server_run": server_run, "error": url}
        run = resume_run or time.strftime("%m%d-%H%M%S-") + secrets.token_hex(3)
        rendezvous["latest"] = {"run": run, "server_run": server_run, "overrides": overrides}
        result = train.remote(run, server_run, token, url, overrides)
        return {
            "run": run,
            "server_run": server_run,
            "server_wait_seconds": round(time.monotonic() - started),
            **result,
        }
    finally:
        if not keep_server:
            rendezvous[f"stop:{server_run}"] = True


_EVALUATE = """
import runpy, sys
import transformers.training_args

# This container has no GPU: report a bf16-capable device, as the preflight does, so the run's recipe parses.
transformers.training_args.is_torch_bf16_gpu_available = lambda: True
sys.argv = ["halo_integration.evaluate", *sys.argv[1:]]
runpy.run_module("halo_integration.evaluate", run_name="__main__")
"""


def _json_call(url: str, payload: dict | None = None, timeout: float = 600.0) -> dict:
    """POST ``payload`` as JSON, or GET when it is None.

    Args:
        url: The URL to call.
        payload: The JSON body, or None for a GET.
        timeout: Seconds to wait for the reply.

    Returns:
        The decoded reply; a reply that is not JSON comes back under "text", and an HTTP error under "error".
    """
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            text = reply.read().decode()
    except urllib.error.HTTPError as error:
        return {"error": f"{error.code} {error.read().decode()[:600]}"}
    try:
        return json.loads(text)
    except ValueError:
        return {"text": text[:600]}


def _episode_summary(trajectories: pathlib.Path) -> dict:
    """Summarize one eval's saved trajectories.

    Args:
        trajectories: The JSONL file Halo's eval wrote with --save_trajectories.

    Returns:
        The episode count, mean reward and Quality, the legal-and-safe and Solved counts, the status counts, and one
        row per episode. An episode with no graded design counts as reward 0 and Quality 0.
    """
    rows: list[dict[str, Any]] = []
    for line in trajectories.read_text().splitlines():
        record = json.loads(line)
        if record.get("type") != "episode":
            continue
        info = record.get("info") or {}
        graded = info.get("competition_result") or {}
        stats = record.get("stats") or {}
        rows.append(
            {
                "id": record.get("id"),
                "reward": float(record.get("reward") or 0.0),
                "quality": float(graded.get("quality") or 0.0),
                "solved": bool(graded.get("solved")),
                "status": graded.get("status")
                or ("generation_error" if record.get("generation_error") else "no_submission"),
                "stopped": info.get("stopped_reason"),
                "turns": stats.get("turns") or stats.get("num_turns"),
                "completion_tokens": stats.get("completion_tokens"),
            }
        )
    count = max(len(rows), 1)
    statuses: dict[str, int] = {}
    for row in rows:
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    return {
        "episodes": len(rows),
        "mean_reward": round(sum(row["reward"] for row in rows) / count, 4),
        "mean_quality": round(sum(row["quality"] for row in rows) / count, 4),
        "legal_and_safe": statuses.get("completed", 0),
        "solved": sum(row["solved"] for row in rows),
        "statuses": statuses,
        "rows": sorted(rows, key=lambda row: str(row["id"])),
    }


@app.function(
    image=trainer_image, cpu=16, memory=65536, volumes={"/mnt/halo": models, ADAPTERS: adapters}, timeout=14400
)
def evaluate(
    run: str,
    step: int,
    samples: int = 1,
    workers: int = 25,
    temperature: float = 0.7,
    top_p: float = 0.95,
    server_run: str | None = None,
    keep_server: bool = False,
    check: bool = False,
) -> dict:
    """Score a run's checkpoint and the base model on every brief, under the run's own recipe.

    The checkpoint's adapter is exported as the engine loads it and loaded beside the base model on one server, so
    both are sampled with the same settings: the run's rollout limits and environment, at the benchmark's sampling
    temperature and top-p. This is a CPU container; the server is the only GPU.

    Args:
        run: The training run whose checkpoint is scored.
        step: The checkpoint's step.
        samples: Episodes per brief.
        workers: Concurrent episodes per model.
        temperature: Sampling temperature for both models.
        top_p: Nucleus cutoff for both models.
        server_run: A live server run to use, or None to start one.
        keep_server: Leave the server up afterwards.
        check: Start no server: export the adapter, then run one episode against a closed port, which shows
            whether the recipe parses, the dataset loads and the environment builds.

    Returns:
        The eval ID, where its files are on the volume, and one summary per model, or an error.
    """
    checkpoint = pathlib.Path(RUNS) / run / "output" / f"checkpoint-{step}"
    recipe = pathlib.Path(RUNS) / run / "recipe.yaml"
    if not (checkpoint / "adapter_model.safetensors").is_file() or not recipe.is_file():
        return {"error": f"{checkpoint} or {recipe} is missing on the volume"}
    name = f"{run}-checkpoint-{step}"
    exported = pathlib.Path(ADAPTERS) / "eval" / name
    if not exported.is_dir():
        export = subprocess.run(
            ["python", "scripts/after_training/export_engine_adapter.py", "--adapter_dir", str(checkpoint),
             "--output_dir", str(exported)],
            cwd="/workspace", capture_output=True, text=True, check=False,
        )  # fmt: skip
        if export.returncode != 0:
            return {"error": "the adapter export failed", "tail": (export.stdout + export.stderr).splitlines()[-25:]}
        adapters.commit()

    def command(model: str, endpoint: str, rows: int, target: pathlib.Path) -> list[str]:
        return [
            "python", "-c", _EVALUATE, "--training_config", str(recipe), "--dataset", DATASET, "--split", "test",
            "--base_url", f"{endpoint}/v1", "--model", model, "--num_examples", str(rows),
            "--num_samples", str(samples), "--max_workers", str(workers),
            "--temperature", str(temperature), "--top_p", str(top_p), "--success_threshold", "0.85",
            "--save_reasoning", "--output_path", f"{target}.json", "--save_trajectories", f"{target}.jsonl",
        ]  # fmt: skip

    if check:
        with tempfile.TemporaryDirectory() as scratch:
            dry = subprocess.run(
                command(name, "http://127.0.0.1:9", 1, pathlib.Path(scratch) / "check"),
                cwd="/workspace", capture_output=True, text=True, check=False, timeout=900,
            )  # fmt: skip
        return {
            "adapter": sorted(path.name for path in exported.iterdir()),
            "returncode": dry.returncode,
            "tail": [line[:300] for line in (dry.stdout + dry.stderr).splitlines()[-40:]],
        }
    started = time.monotonic()
    if server_run is None:
        server_run, token = time.strftime("%m%d-%H%M%S-") + secrets.token_hex(3), secrets.token_urlsafe(32)
        rendezvous[f"token:{server_run}"] = token
        serve.spawn(server_run, token)
    token = rendezvous[f"token:{server_run}"]
    done = threading.Event()

    def beat() -> None:
        while not done.is_set():
            rendezvous[f"beat:{server_run}"] = time.time()
            done.wait(60)

    try:
        while not (url := rendezvous.get(f"url:{server_run}")):
            if time.monotonic() - started > 2400:
                return {"server_run": server_run, "error": "the server published no URL in 40 minutes"}
            time.sleep(5)
        if url.startswith("FAILED"):
            return {"server_run": server_run, "error": url}
        server_wait = round(time.monotonic() - started)
        threading.Thread(target=beat, daemon=True).start()
        port = relay.serve_in_thread(relay.build_trainer_relay(url, token, publish=adapters.commit), 0)
        base_url = f"http://127.0.0.1:{port}"
        loaded = _json_call(f"{base_url}/v1/load_lora_adapter", {"lora_name": name, "lora_path": str(exported)})
        if "error" in loaded:
            return {"server_run": server_run, "error": f"the server refused the adapter: {loaded['error']}"}
        served = [model["id"] for model in _json_call(f"{base_url}/v1/models").get("data", [])]
        base = next((model for model in served if model != name), None)
        if name not in served or base is None:
            return {"server_run": server_run, "error": f"the server lists {served}, not the base and {name}"}
        # The same greedy request to both: an adapter that changes nothing would score the base model twice.
        probe = {"prompt": "The parts of a model rocket are", "max_tokens": 32, "temperature": 0.0, "logprobs": 1}
        probes = {}
        for model in (base, name):
            reply = _json_call(f"{base_url}/v1/completions", {**probe, "model": model})
            choice = (reply.get("choices") or [{}])[0]
            scores = (choice.get("logprobs") or {}).get("token_logprobs") or []
            probes[model] = [round(float(score), 4) for score in scores if score is not None]
        if probes[base] and probes[base] == probes[name]:
            return {
                "server_run": server_run,
                "error": "the adapter left the probe's log-probs unchanged",
                "probe": probes,
            }
        evaluation = time.strftime("eval-%m%d-%H%M%S-") + secrets.token_hex(3)
        output = pathlib.Path(RUNS) / evaluation
        output.mkdir(parents=True)
        processes = {}
        for label, model in (("trained", name), ("base", base)):
            log = (output / f"{label}.log").open("w")
            processes[label] = (
                subprocess.Popen(
                    command(model, base_url, 0, output / label),
                    cwd="/workspace",
                    stdout=log,
                    stderr=subprocess.STDOUT,
                ),
                log,
            )
        result: dict = {
            "evaluation": evaluation,
            "files": str(output),
            "run": run,
            "step": step,
            "server_run": server_run,
            "server_wait_seconds": server_wait,
            "sampling": {"temperature": temperature, "top_p": top_p, "samples": samples},
            # Greedy tokens of the base and the adapter whose log-probs differ; None when the server sent none.
            "probe_tokens_differing": sum(a != b for a, b in zip(probes[base], probes[name], strict=False))
            if probes[base] and probes[name]
            else None,
        }
        for label, (process, log) in processes.items():
            returncode = process.wait()
            log.close()
            lines = (output / f"{label}.log").read_text().splitlines()
            trajectories = output / f"{label}.jsonl"
            result[label] = {
                "returncode": returncode,
                "overall": [line[:400] for line in lines if "overall" in line][-3:],
                **(_episode_summary(trajectories) if trajectories.is_file() else {}),
                "tail": [line[:300] for line in lines[-30:]] if returncode else [],
            }
        result["seconds"] = round(time.monotonic() - started)
        (output / "summary.json").write_text(json.dumps(result, indent=1))
        return result
    finally:
        done.set()
        if not keep_server:
            rendezvous[f"stop:{server_run}"] = True
        models.commit()


@app.function(image=trainer_image, cpu=1, memory=1024, timeout=600)
def rocket_fingerprint() -> dict:
    """Report which rocket environment code the trainer image holds.

    Returns:
        A hash of the image's environment Python files, and the settings a run's reward and episode handling
        depend on. Compare the hash with the checkout you meant to deploy.
    """
    digest = hashlib.sha256()
    for path in sorted(pathlib.Path("/rocket").rglob("*.py")):
        digest.update(str(path.relative_to("/rocket")).encode() + b"\0" + path.read_bytes())
    briefs = pathlib.Path("/rocket/openrocket_env/constants/briefs.py").read_text()
    environment = pathlib.Path("/rocket/halo_integration/environment.py").read_text()
    return {
        "sha256": digest.hexdigest(),
        "reward_tail": [line for line in briefs.splitlines() if line.startswith("REWARD_TAIL")],
        "malformed_calls_refused": "_refuse_malformed_turn" in environment,
    }


@app.function(image=trainer_image, cpu=1, memory=1024, timeout=600)
def stop_server(server_run: str) -> str:
    """Set a server run's stop flag, which its serve loop reads within 10 seconds.

    Args:
        server_run: The server run to stop.

    Returns:
        The same server run ID.
    """
    rendezvous[f"stop:{server_run}"] = True
    return server_run


_PREFLIGHT = """
import json, pathlib, subprocess, sys
from tests.cpu.config.test_examples_parse import parser_for
from halo.environments.registry import build_environment
from halo_integration.competition_env import register_competition
import transformers.training_args

# This container has no GPU: report a bf16-capable device, as Halo's own parse tests do, so the recipe validates.
transformers.training_args.is_torch_bf16_gpu_available = lambda: True
parsed = parser_for("grpo/environmental.py").parse_yaml_file(sys.argv[1])
fields = {}
for part in parsed:
    for name in ("train_on_sampled_tokens", "enable_prefetch", "packed_microbatch_tokens", "max_train_row_tokens",
                 "loss_forward_importance_weights", "request_timeout", "num_generations",
                 "gradient_accumulation_steps", "max_steps", "save_steps", "max_concurrent_rollouts",
                 "rollout_adapter_sync", "loss_type", "report_to"):
        if hasattr(part, name):
            fields[name] = getattr(part, name)
register_competition()
config = next(part for part in parsed if hasattr(part, "to_env_config"))
env = build_environment(config.environment_type, config.to_env_config())
java = subprocess.run(["java", "-version"], capture_output=True, text=True)
print(json.dumps({
    "fields": fields,
    "environment": type(env).__name__,
    "reasoning_effort": getattr(env, "reasoning_effort", None),
    "carry_reasoning": getattr(env, "carry_reasoning", None),
    "rewrites_history_in_view": getattr(env, "rewrites_history_in_view", None),
    "java": (java.stderr or java.stdout).splitlines()[:1],
    "openrocket_jar": pathlib.Path(sys.argv[2]).stat().st_size,
}, default=str))
"""


@app.function(image=trainer_image, cpu=4, memory=16384, volumes={"/mnt/halo": models}, timeout=1800)
def preflight(overrides: dict) -> dict:
    """Check on a CPU what a GPU launch would otherwise find out at parse time.

    The rewritten recipe parses under the trainer's own parser, the environment builds from it, and Java and
    OpenRocket are where the recipe says. A conflict the trainer finds only when it is built still needs a GPU
    launch.

    Args:
        overrides: Recipe keys to set, as for a run.

    Returns:
        The parsed values of the fields a run depends on, or the tail of the failure.
    """
    recipe = _recipe("preflight", f"http://127.0.0.1:{RELAY_PORT}", f"{ADAPTERS}/preflight", overrides)
    check = subprocess.run(
        ["python", "-c", _PREFLIGHT, recipe, OPENROCKET_JAR],
        cwd="/workspace",
        capture_output=True,
        text=True,
        check=False,
    )
    if check.returncode != 0:
        return {"returncode": check.returncode, "tail": (check.stdout + check.stderr).splitlines()[-30:]}
    return json.loads(check.stdout.strip().splitlines()[-1])
