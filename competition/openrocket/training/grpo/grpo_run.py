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
DATASET = "/mnt/halo/data/grpo-briefs-865"
BRIEF = "koshien-2026-qualifier-b"
RUNS = "/mnt/halo/runs"
ADAPTERS = "/mnt/adapters"
RECIPE = "/grpo/recipe.yaml"
SFT_ADAPTER = "/mnt/halo/sft-runs/sft-q073-800/trainer/checkpoint-100"
# The generated training briefs, which the design tools look up by ID (tier 1 ships inside openrocket_env).
GENERATED_BRIEFS = "/rocket/generated-briefs"
GENERATED_BRIEFS_S3 = "/rocket/generated-briefs-s3"
MAX_MODEL_LEN = 98304
HERE = pathlib.Path(__file__).resolve().parent
ENGINE_PORT, RELAY_PORT = 8001, 8000
# Trainer cards in one container, and single-GPU rollout servers, one container each.
CARDS, SERVERS = 4, 4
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

app = modal.App("halo-mini-grpo-sft")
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
    .add_local_dir(str(HERE / "grpo_files"), "/grpo", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(str(ROCKET / "data" / "gen-v2-train2k" / "briefs"), GENERATED_BRIEFS)
    .add_local_dir(str(ROCKET / "data" / "gen-v2-seed3" / "briefs"), GENERATED_BRIEFS_S3)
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
def serve(run: str, token: str, max_model_len: int = MAX_MODEL_LEN, max_lora_rank: int = 32) -> None:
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
        "--enable-lora", "--max-loras", "2", "--max-cpu-loras", "4", "--max-lora-rank", str(max_lora_rank),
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


def _recipe(run: str, urls: list[str], adapter_dir: str, overrides: dict) -> str:
    """Write this run's recipe: the repository's overfit recipe with the run's paths, logging and ``overrides``.

    Args:
        run: The run ID, which names the output directory and the W&B run.
        urls: The rollout server URLs the trainer dials, one per server.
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
    recipe["environment_kwargs"]["extra_brief_dirs"] = [GENERATED_BRIEFS, GENERATED_BRIEFS_S3]
    recipe.update(
        model_name_or_path=MINI_DIR,
        dataset=DATASET,
        rollout_adapter_dir=adapter_dir,
        output_dir=f"{RUNS}/{run}/output",
        logging_steps=1,
        log_phase_times=True,
        report_to="wandb",
        run_name=run,
    )
    if len(urls) > 1:
        recipe.pop("rollout_server_url", None)
        recipe["rollout_server_configs"] = [{"url": url} for url in urls]
    else:
        recipe["rollout_server_url"] = urls[0]
    recipe.update(overrides)
    path = pathlib.Path(RUNS) / run / "recipe.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(recipe, sort_keys=False))
    return str(path)


@app.function(
    image=trainer_image,
    gpu=f"{GPU}:{CARDS}" if GPU else None,
    cpu=48,
    memory=344064,
    volumes={"/mnt/halo": models, ADAPTERS: adapters},
    secrets=[wandb_secret],
    timeout=86400,
)
def train(run: str, servers: list[dict], overrides: dict, budget_seconds: int = 0) -> dict:
    """Run the trainer against the server at ``url``, through the trainer relay on this container's localhost.

    Args:
        run: The run ID.
        servers: One entry per server: its run ID (heartbeats go there), relay token and public URL.
        overrides: Recipe keys to set for this run.
        budget_seconds: Stop the trainer after the last save that still fits in this many seconds; 0 for no limit.

    Returns:
        The trainer's return code, the GPU memory peak, and the log lines worth reading first.
    """
    # Modal restarts a preempted container with the same arguments. A run that already has a save continues from it
    # then, where the unchanged arguments would start it again from the SFT adapter.
    if any((pathlib.Path(RUNS) / run / "output").glob("checkpoint-*/trainer_state.json")):
        overrides = {**overrides, "resume_from_checkpoint": True, "allow_optimizer_warm_restart": True}
    done = threading.Event()

    def beat() -> None:
        ticks = 0
        while not done.is_set():
            for server in servers:
                rendezvous[f"beat:{server['run']}"] = time.time()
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
                gpu_mib["peak"] = max(gpu_mib["peak"], *(int(used) for used in fields[0::2]))
                gpu_mib["total"] = int(fields[1])
            done.wait(1.0)

    threading.Thread(target=watch_gpu, daemon=True).start()
    # The heartbeat ends with this call whatever happens: a beat left running would keep an idle server up.
    try:
        ports = [
            relay.serve_in_thread(relay.build_trainer_relay(server["url"], server["token"], publish=adapters.commit), 0)
            for server in servers
        ]
        adapter_dir = f"{ADAPTERS}/{run}"
        pathlib.Path(adapter_dir).mkdir(parents=True, exist_ok=True)
        recipe = _recipe(run, [f"http://127.0.0.1:{port}" for port in ports], adapter_dir, overrides)
        log = pathlib.Path(RUNS) / run / "train.log"
        command = ["torchrun", f"--nproc_per_node={CARDS}", "/grpo/train_sft_start.py", recipe]
        # A resumed run keeps the log of the steps it already ran.
        with log.open("a" if log.exists() else "w") as out:
            trainer = subprocess.Popen(
                command, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                env={**os.environ, "SFT_ADAPTER": SFT_ADAPTER},
            )
            assert trainer.stdout is not None  # opened with a stdout pipe above
            started = time.monotonic()
            output = pathlib.Path(RUNS) / run / "output"
            save_every = int(overrides.get("save_steps", 10))

            def watch_budget() -> None:
                # Stop right after a save once another save interval would no longer fit in the budget.
                first_step_at = None
                while budget_seconds and not done.is_set():
                    saved = [int(path.name.split("-")[1]) for path in output.glob("checkpoint-*") if (path / "trainer_state.json").is_file()]
                    elapsed = time.monotonic() - started
                    if saved:
                        step = max(saved)
                        if first_step_at is None:
                            first_step_at = (elapsed, step)
                        per_step = (elapsed - first_step_at[0]) / (step - first_step_at[1]) if step > first_step_at[1] else elapsed / step
                        if elapsed + save_every * per_step > budget_seconds:
                            print(f"GRPO_BUDGET stopping after checkpoint-{step} at {elapsed:.0f}s ({per_step:.0f}s/step)", flush=True)
                            trainer.terminate()
                            return
                    if elapsed > budget_seconds:
                        print(f"GRPO_BUDGET stopping at {elapsed:.0f}s with no save that fits", flush=True)
                        trainer.terminate()
                        return
                    done.wait(20)

            threading.Thread(target=watch_budget, daemon=True).start()
            for line in trainer.stdout:
                out.write(line)
                if "'loss'" in line:
                    print(line.rstrip()[:6000], flush=True)
                    print(f"GRPO_GPU peak_mib={gpu_mib['peak']} total_mib={gpu_mib['total']}", flush=True)
                elif "reward" in line or "Error" in line or "WARNING" in line or "GRPO_" in line:
                    print(line.rstrip()[:400], flush=True)
            returncode = trainer.wait()
    finally:
        done.set()
        for server in servers:
            rendezvous[f"beat:{server['run']}"] = time.time()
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


def _launch_once(overrides: dict, run: str | None, budget_seconds: int) -> dict:
    """Start SERVERS rollout servers, wait for all of them, train against them, then stop them.

    Args:
        overrides: Recipe keys to set for this run.
        run: The run ID to train in, or None for a new one.
        budget_seconds: Passed to the trainer: stop after the last save that fits in this many seconds.

    Returns:
        The run ID, the server run IDs, the wait for the servers, and the trainer's result, or an error.
    """
    started = time.monotonic()
    run = run or time.strftime("%m%d-%H%M%S-") + secrets.token_hex(3)
    servers = []
    for index in range(SERVERS):
        server_run = time.strftime("%m%d-%H%M%S-") + secrets.token_hex(3) + f"-s{index}"
        token = secrets.token_urlsafe(32)
        rendezvous[f"token:{server_run}"] = token
        serve.spawn(server_run, token)
        servers.append({"run": server_run, "token": token})
    names = [server["run"] for server in servers]
    try:
        for server in servers:
            while not (url := rendezvous.get(f"url:{server['run']}")):
                if time.monotonic() - started > 2400:
                    return {"run": run, "server_runs": names, "error": "a server published no URL in 40 minutes"}
                time.sleep(5)
            if url.startswith("FAILED"):
                return {"run": run, "server_runs": names, "error": url}
            server["url"] = url
        rendezvous["latest"] = {"run": run, "server_runs": names, "overrides": overrides}
        waited = round(time.monotonic() - started)
        print(f"GRPO_LAUNCH run={run} servers={names} server_wait_seconds={waited}", flush=True)
        result = train.remote(run, servers, overrides, max(budget_seconds - waited, 0) if budget_seconds else 0)
        return {"run": run, "server_runs": names, "server_wait_seconds": waited, **result}
    except Exception as error:
        # A preempted or lost container surfaces here; the caller decides whether to continue from the last save.
        return {"run": run, "server_runs": names, "error": repr(error)[:600]}
    finally:
        for name in names:
            rendezvous[f"stop:{name}"] = True


def _has_save(run: str) -> bool:
    """Tell whether ``run`` has a finished save on the volume."""
    models.reload()
    return any((pathlib.Path(RUNS) / run / "output").glob("checkpoint-*/trainer_state.json"))


# The launcher holds the run together, so it must outlive a preemption: Modal bills a non-preemptible CPU at 3x.
@app.function(
    image=trainer_image, cpu=1, memory=2048, volumes={"/mnt/halo": models}, timeout=86400, nonpreemptible=True
)
def launch(overrides: dict, resume_run: str | None = None, budget_seconds: int = 0, restarts: int = 3) -> dict:
    """Train with fresh servers, and after a failure start fresh servers and continue from the last save.

    A failed adapter load, a preempted server or trainer, or an out-of-memory error ends one attempt. The next
    attempt resumes from the newest finished save; with no save yet it starts over from the SFT adapter.

    Args:
        overrides: Recipe keys to set for this run.
        resume_run: A run to continue in its own output directory, with ``resume_from_checkpoint: true``.
        budget_seconds: Stop after the last save that fits in this many seconds, counted from the first launch.
        restarts: How many times to start again after a failed attempt.

    Returns:
        The last attempt's result, with the number of attempts made.
    """
    started = time.monotonic()
    run = resume_run
    attempt_overrides = dict(overrides)
    result: dict = {}
    for attempt in range(restarts + 1):
        left = max(budget_seconds - round(time.monotonic() - started), 1) if budget_seconds else 0
        result = _launch_once(attempt_overrides, run, left)
        run = result["run"]
        if not result.get("error") and result.get("returncode") == 0:
            break
        print(f"GRPO_RESTART attempt {attempt + 1} ended: {str(result.get('error') or result.get('tail'))[:400]}", flush=True)
        if attempt == restarts:
            break
        attempt_overrides = dict(overrides)
        if _has_save(run):
            attempt_overrides.update(resume_from_checkpoint=True, allow_optimizer_warm_restart=True)
        else:
            attempt_overrides.pop("resume_from_checkpoint", None)
        # The old servers need a moment to see their stop flag and release their GPUs.
        time.sleep(30)
    return {**result, "attempts": attempt + 1}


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
    dataset = yaml.safe_load(recipe.read_text())["dataset"]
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
            "python", "-c", _EVALUATE, "--training_config", str(recipe), "--dataset", dataset, "--split", "test",
            "--base_url", f"{endpoint}/v1", "--model", model, "--num_examples", str(rows),
            "--num_samples", str(samples), "--max_workers", str(workers),
            "--temperature", str(temperature), "--top_p", str(top_p), "--success_threshold", "0.85",
            "--episode_timeout", "3600",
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
                 "rollout_adapter_sync", "loss_type", "report_to", "prefetch_depth",
                 "rollout_max_episode_tokens", "allow_optimizer_warm_restart"):
        if hasattr(part, name):
            fields[name] = getattr(part, name)
def _found(find, brief_id):
    try:
        find(brief_id)
        return True
    except ValueError:
        return False

register_competition()
config = next(part for part in parsed if hasattr(part, "to_env_config"))
env = build_environment(config.environment_type, config.to_env_config())
import os, datasets
from openrocket_env.briefs.load import find_brief
os.environ["OPENROCKET_EXTRA_BRIEF_DIRS"] = os.pathsep.join(config.environment_kwargs["extra_brief_dirs"])
ids = datasets.load_from_disk(sys.argv[3])["train"]["id"]
missing = [brief_id for brief_id in ids if not _found(find_brief, brief_id)]
java = subprocess.run(["java", "-version"], capture_output=True, text=True)
print(json.dumps({
    "fields": fields,
    "environment": type(env).__name__,
    "train_briefs": len(ids),
    "train_briefs_tools_cannot_find": len(missing),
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
    recipe = _recipe(
        "preflight", [f"http://127.0.0.1:{RELAY_PORT + index}" for index in range(SERVERS)], f"{ADAPTERS}/preflight", overrides
    )
    check = subprocess.run(
        ["python", "-c", _PREFLIGHT, recipe, OPENROCKET_JAR, overrides.get("dataset", DATASET)],
        cwd="/workspace",
        capture_output=True,
        text=True,
        check=False,
    )
    if check.returncode != 0:
        return {"returncode": check.returncode, "tail": (check.stdout + check.stderr).splitlines()[-30:]}
    return json.loads(check.stdout.strip().splitlines()[-1])


def _overrides(steps: int, episodes: int, group: int, save: int, dataset: str = "", depth: int = 1) -> dict:
    # Episodes per step = trainer ranks x gradient_accumulation_steps.
    assert episodes % CARDS == 0
    return {
        "max_steps": steps,
        "gradient_accumulation_steps": episodes // CARDS,
        "num_generations": group,
        "save_steps": save,
        "prefetch_depth": depth,
        **({"dataset": f"/mnt/halo/data/{dataset}"} if dataset else {}),
    }


@app.local_entrypoint()
def go(
    steps: int = 60, episodes: int = 64, group: int = 8, save: int = 5, budget_seconds: int = 0, resume_run: str = "",
    dataset: str = "",
    depth: int = 1,
) -> None:
    """Start the servers and train; prints the trainer's result."""
    overrides = _overrides(steps, episodes, group, save, dataset, depth)
    if resume_run:
        overrides["resume_from_checkpoint"] = True
        # A save from another number of trainer cards restores the adapters and schedule and restarts the optimizer.
        overrides["allow_optimizer_warm_restart"] = True
    print(json.dumps(launch.remote(overrides, resume_run or None, budget_seconds), indent=1))


@app.local_entrypoint()
def check(steps: int = 60, episodes: int = 64, group: int = 8, save: int = 5, dataset: str = "", depth: int = 1) -> None:
    """CPU only: the recipe parses and the environment builds."""
    overrides = {**_overrides(steps, episodes, group, save, dataset, depth), "allow_optimizer_warm_restart": True}
    print(json.dumps(preflight.remote(overrides), indent=1))


@app.local_entrypoint()
def score(run: str, step: int, workers: int = 25, check: bool = False) -> None:
    """Score a run's save and the base model on the 25 tier 1 briefs, one pass each, under the run's own limits."""
    result = evaluate.remote(run, step, 1, workers, 0.7, 0.95, None, False, check)
    for label in ("trained", "base"):
        rows = (result.get(label) or {}).pop("rows", [])
        for row in rows:
            print(label, json.dumps(row))
    print(json.dumps(result, indent=1))
