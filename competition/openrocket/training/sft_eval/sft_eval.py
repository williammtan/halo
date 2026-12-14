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

import contextlib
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

app = modal.App("halo-mini-sft-eval")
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
def serve(run: str, token: str, max_model_len: int = 32768, max_lora_rank: int = 32, effort: str = "") -> None:
    """Serve the Mini release with vLLM behind the server relay and a public tunnel.

    LoRA is enabled on every module the engine serves. The function publishes the tunnel's URL and runs until the
    run's stop flag is set, the engine exits, or no trainer has sent a heartbeat for IDLE_LIMIT_SECONDS.

    Args:
        run: The server run ID, the key of its rendezvous entries.
        token: The relay token a trainer must present.
        max_model_len: The served context window in tokens.
        effort: The thinking effort a prompt states when its request names none, in place of the template's 0.9.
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
    if effort:
        template = (pathlib.Path(MINI_DIR) / "chat_template.jinja").read_text()
        if template.count(EFFORT_DEFAULT) != 1:
            rendezvous[f"url:{run}"] = "FAILED: the chat template does not hold the default-effort line once"
            return
        edited = pathlib.Path(f"/tmp/chat-template-{run}.jinja")
        edited.write_text(template.replace(EFFORT_DEFAULT, f"else {float(effort)} -%}}"))
        command += ["--chat-template", str(edited)]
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



_EVALUATE = """
import json, os, runpy, sys
import transformers.training_args

# This container has no GPU: report a bf16-capable device, as the preflight does, so the run's recipe parses.
transformers.training_args.is_torch_bf16_gpu_available = lambda: True
sys.argv = ["halo_integration.evaluate", *sys.argv[1:]]
template_kwargs = json.loads(os.environ.get("ROCKET_EVAL_TEMPLATE_KWARGS") or "{}")
if template_kwargs:
    import halo.environments.rollouts.eval_runner as eval_runner

    stock_fields = eval_runner.generation_control_fields

    def fields_with_template_kwargs(*args, **kwargs):
        fields = stock_fields(*args, **kwargs)
        fields["chat_template_kwargs"] = {**fields.get("chat_template_kwargs", {}), **template_kwargs}
        return fields

    eval_runner.generation_control_fields = fields_with_template_kwargs
runpy.run_module("halo_integration.evaluate", run_name="__main__")
"""


def _rendered_effort(base_url: str, model: str, template_kwargs: dict) -> str:
    """The thinking-effort line of the prompt the server builds for a chat request carrying ``template_kwargs``, or
    the error that kept it from being read."""
    body = {
        "model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "return_token_ids": True,
        **({"chat_template_kwargs": template_kwargs} if template_kwargs else {}),
    }  # fmt: skip
    try:
        reply = _json_call(f"{base_url}/v1/chat/completions", body, timeout=300)
        tokens = reply.get("prompt_token_ids") or (reply.get("choices") or [{}])[0].get("prompt_token_ids") or []
        if not tokens:
            return f"unread: {str(reply)[:300]}"
        text = _json_call(f"{base_url}/detokenize", {"model": model, "tokens": tokens}, timeout=120).get("prompt", "")
    except (OSError, ValueError) as error:
        return f"unread: {error}"
    start = text.find("Thinking effort level")
    return text[start : start + 32] if start >= 0 else f"absent from {text[:120]!r}"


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




SFT_RUNS = "/mnt/halo/sft-runs"
# The template line that sets the thinking effort of a request naming none.
EFFORT_DEFAULT = "else 0.9 -%}"
# The benchmark's environment settings (evals/halo/run.sh), graded in this container. No reasoning_effort: the
# template's default is the level the training rows were rendered at.
ENV_KWARGS = {
    "tokenizer_name": "thinkingmachines/Inkling-2-Mini",
    "tokenizer_revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
    "grading_backend": "local",
    "episode_token_limit": 1048576,
    "carry_reasoning": True,
}


@app.function(
    image=trainer_image, cpu=32, memory=131072, volumes={"/mnt/halo": models, ADAPTERS: adapters}, timeout=10800,
    nonpreemptible=True,
)
def evaluate_sft(
    run: str,
    step: int,
    workers: int = 8,
    max_model_len: int = 262144,
    max_tokens: int = 32768,
    rank: int = 32,
    rows: int = 0,
    check: bool = False,
    checkpoint_dir: str = "",
    effort: str = "",
    request_timeout: int = 900,
    pair: bool = False,
    seed: int = -1,
    episode_timeout: int = 7200,
    split: bool = False,
) -> dict:
    """Score an SFT run's checkpoint on every tier-1 brief, one episode each, served as an adapter on one GPU.

    ``checkpoint_dir`` names any saved adapter folder on the volume instead, such as a GRPO run's save.
    """
    checkpoint = pathlib.Path(checkpoint_dir or pathlib.Path(SFT_RUNS) / run / "trainer" / f"checkpoint-{step}")
    if not (checkpoint / "adapter_model.safetensors").is_file():
        return {"error": f"{checkpoint} holds no adapter on the volume"}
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

    def command(endpoint: str, count: int, target: pathlib.Path, model: str = name) -> list[str]:
        return [
            "python", "-c", _EVALUATE, "--env_type", "openrocket_competition", "--dataset", DATASET, "--split", "test",
            "--base_url", f"{endpoint}/v1", "--model", model, "--num_examples", str(count),
            "--num_samples", "1", "--max_workers", str(workers), "--max_tokens", str(max_tokens),
            "--request_timeout", str(request_timeout), "--episode_timeout", str(episode_timeout), "--temperature", "0.7", "--top_p", "0.95",
            "--success_threshold", "0.85", "--env_kwargs", json.dumps(ENV_KWARGS), "--save_reasoning",
            "--output_path", f"{target}.json", "--save_trajectories", f"{target}.jsonl",
        ]  # fmt: skip

    # One sampling seed on every request of the run, so the base model and the adapter draw under the same seed.
    seeded = {"HALO_EVAL_EXTRA_BODY": json.dumps({"seed": seed})} if seed >= 0 else {}
    if check:
        with tempfile.TemporaryDirectory() as scratch:
            dry = subprocess.run(
                command("http://127.0.0.1:9", 1, pathlib.Path(scratch) / "check"),
                cwd="/workspace", capture_output=True, text=True, check=False, timeout=900,
                env={
                    **os.environ, **seeded,
                    "ROCKET_EVAL_TEMPLATE_KWARGS": json.dumps({"reasoning_effort": float(effort)} if effort else {}),
                },  # fmt: skip
            )  # fmt: skip
        return {
            "adapter": sorted(path.name for path in exported.iterdir()),
            "returncode": dry.returncode,
            "tail": [line[:300] for line in (dry.stdout + dry.stderr).splitlines()[-40:]],
        }
    started = time.monotonic()
    server_run, token = time.strftime("%m%d-%H%M%S-") + secrets.token_hex(3), secrets.token_urlsafe(32)
    rendezvous[f"token:{server_run}"] = token
    serve.spawn(server_run, token, max_model_len, rank)
    # With split, a pair's base model runs on a second server of the same image and card, so each side has a
    # server to itself and a long turn is not slowed by the other side's requests.
    base_run = f"{server_run}-base" if pair and split else ""
    if base_run:
        rendezvous[f"token:{base_run}"] = token
        serve.spawn(base_run, token, max_model_len, rank)
    done = threading.Event()

    def beat() -> None:
        while not done.is_set():
            rendezvous[f"beat:{server_run}"] = time.time()
            if base_run:
                rendezvous[f"beat:{base_run}"] = time.time()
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
        # The same greedy request to both: an adapter that changes nothing would score the base model.
        probe = {"prompt": "The parts of a model rocket are", "max_tokens": 32, "temperature": 0.0, "logprobs": 1}
        probes = {}
        for model in (base, name):
            reply = _json_call(f"{base_url}/v1/completions", {**probe, "model": model})
            choice = (reply.get("choices") or [{}])[0]
            scores = (choice.get("logprobs") or {}).get("token_logprobs") or []
            probes[model] = [round(float(score), 4) for score in scores if score is not None]
        if probes[base] and probes[base] == probes[name]:
            return {"server_run": server_run, "error": "the adapter left the probe's log-probs unchanged"}
        template_kwargs, effort_line, tried = {}, "", []
        # The level as a number, then as the template's own name for it: the first the server renders is used.
        for candidate in ([{"reasoning_effort": float(effort)}, {"reasoning_effort": "max"}] if effort else [{}]):
            template_kwargs, effort_line = candidate, _rendered_effort(base_url, name, candidate)
            tried.append(effort_line)
            if not effort or f"level: {float(effort)}<" in effort_line:
                break
        else:
            return {"server_run": server_run, "error": f"no request form rendered effort {effort}: {tried}"}
        evaluation = time.strftime("sft-eval-%m%d-%H%M%S-") + secrets.token_hex(3)
        output = pathlib.Path(RUNS) / evaluation
        output.mkdir(parents=True)
        endpoints = {"trained": base_url, "base": base_url}
        if base_run:
            while not (base_server := rendezvous.get(f"url:{base_run}")):
                if time.monotonic() - started > 2400:
                    return {"server_run": base_run, "error": "the base server published no URL in 40 minutes"}
                time.sleep(5)
            if base_server.startswith("FAILED"):
                return {"server_run": base_run, "error": base_server}
            base_port = relay.serve_in_thread(relay.build_trainer_relay(base_server, token, publish=adapters.commit), 0)
            endpoints["base"] = f"http://127.0.0.1:{base_port}"
            listed = [model["id"] for model in _json_call(f"{endpoints['base']}/v1/models").get("data", [])]
            if base not in listed:
                return {"server_run": base_run, "error": f"the base server lists {listed}, not {base}"}
        environment = {**os.environ, **seeded, "ROCKET_EVAL_TEMPLATE_KWARGS": json.dumps(template_kwargs)}
        # A pair scores the base model beside the adapter: same server, same seed, at the same time.
        sides = {"trained": name, **({"base": base} if pair else {})}
        with contextlib.ExitStack() as stack:
            processes = {
                side: subprocess.Popen(
                    command(endpoints[side], rows, output / side, model), cwd="/workspace", env=environment,
                    stdout=stack.enter_context((output / f"{side}.log").open("w")), stderr=subprocess.STDOUT,
                )  # fmt: skip
                for side, model in sides.items()
            }
            while any(process.poll() is None for process in processes.values()):
                time.sleep(60)
                models.commit()
            returncode = max(abs(process.returncode) for process in processes.values())
        lines = (output / "trained.log").read_text().splitlines()
        trajectories = output / "trained.jsonl"
        result = {
            "evaluation": evaluation,
            "files": str(output),
            "run": run,
            "step": step,
            "server_run": server_run,
            "server_wait_seconds": server_wait,
            "settings": {
                "workers": workers, "max_model_len": max_model_len, "max_tokens": max_tokens,
                "request_timeout": request_timeout, "effort_line": effort_line,
                "template_kwargs": template_kwargs, "seed": seed, "episode_timeout": episode_timeout,
                "pair": pair, "split": split, "base_server_run": base_run, **ENV_KWARGS,
            },  # fmt: skip
            "probe_tokens_differing": sum(a != b for a, b in zip(probes[base], probes[name], strict=False)),
            "returncode": returncode,
            "overall": [line[:400] for line in lines if "overall" in line][-3:],
            **(_episode_summary(trajectories) if trajectories.is_file() else {}),
            **(
                {"base": _episode_summary(output / "base.jsonl")}
                if pair and (output / "base.jsonl").is_file()
                else {}
            ),
            "tail": [line[:300] for line in lines[-30:]] if returncode else [],
            "seconds": round(time.monotonic() - started),
        }
        (output / "summary.json").write_text(json.dumps(result, indent=1))
        return result
    finally:
        done.set()
        rendezvous[f"stop:{server_run}"] = True
        if base_run:
            rendezvous[f"stop:{base_run}"] = True
        models.commit()


@app.local_entrypoint()
def main(
    run: str,
    step: int,
    workers: int = 8,
    max_model_len: int = 262144,
    max_tokens: int = 32768,
    rank: int = 32,
    rows: int = 0,
    check: bool = False,
    checkpoint_dir: str = "",
    effort: str = "",
    request_timeout: int = 900,
    pair: bool = False,
    seed: int = -1,
    episode_timeout: int = 7200,
    split: bool = False,
) -> None:
    result = evaluate_sft.remote(
        run, step, workers, max_model_len, max_tokens, rank, rows, check, checkpoint_dir, effort, request_timeout,
        pair, seed, episode_timeout, split,
    )  # fmt: skip
    base_rows = (result.get("base") or {}).pop("rows", [])
    rows_out = result.pop("rows", [])
    print(json.dumps(result, indent=1))
    for row in rows_out:
        print(row)
    for row in base_rows:
        print("BASE", row)
