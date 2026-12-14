"""Score base Inkling-2-Mini and one LoRA adapter on MMLU subjects, both served from one vLLM server on one GPU.

The images, volumes, relay and `serve` are copied from sft_eval.py; only the app name, the server's idle limit and
the client function differ. Run from this directory with HALO_DIR, HALO_ROCKET_DIR and HALO_MODAL_GPU set:

    uvx modal run --detach mmlu_eval.py --run grpo-0f251d --step 55 --checkpoint-dir /mnt/halo/runs/<run>/output/checkpoint-55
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
IDLE_LIMIT_SECONDS = 300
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

app = modal.App("halo-mini-mmlu")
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



EFFORT_DEFAULT = "else 0.9 -%}"
MMLU_SUBJECTS = (
    "high_school_physics",
    "college_physics",
    "conceptual_physics",
    "astronomy",
    "college_mathematics",
    "high_school_mathematics",
)
# The subjects asked first as one group; each later subject is its own group and is dropped whole when time is short.
MMLU_CORE = 4
MMLU_URL = "https://huggingface.co/datasets/cais/mmlu/resolve/main/{subject}/test-00000-of-00001.parquet"
LETTERS = "ABCD"
control = modal.Dict.from_name("halo-mini-mmlu-control", create_if_missing=True)


def _load_subject(subject: str) -> list[dict]:
    """Read one MMLU test split: the parquet file over HTTPS, or `datasets` when that fails."""
    import io  # noqa: PLC0415

    try:
        import pyarrow.parquet as parquet  # noqa: PLC0415

        request = urllib.request.Request(MMLU_URL.format(subject=subject), headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(request, timeout=120) as reply:
            rows = parquet.read_table(io.BytesIO(reply.read())).to_pylist()
        source = "parquet"
    except Exception as error:
        print(f"mmlu: parquet read of {subject} failed ({error!r}); trying datasets", flush=True)
        import datasets  # noqa: PLC0415

        rows = list(datasets.load_dataset("cais/mmlu", subject, split="test"))
        source = "datasets"
    out = []
    for index, row in enumerate(rows):
        choices = list(row["choices"])
        if len(choices) != 4:
            raise ValueError(f"{subject}[{index}] has {len(choices)} choices")
        out.append(
            {"subject": subject, "index": index, "question": row["question"], "choices": choices,
             "gold": LETTERS[int(row["answer"])], "source": source}
        )  # fmt: skip
    return out


def _prompt(item: dict) -> str:
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, item["choices"], strict=True))
    return (
        f"{item['question'].strip()}\n\n{options}\n\n"
        "Choose the single best option. Finish your reply with a line of the form `Answer: X`, where X is one of "
        "A, B, C or D."
    )


def _parse(content: str) -> tuple[str | None, str]:
    """The answer letter in ``content`` and how it was found: an `Answer: X` line, the last standalone letter, or none."""
    import re  # noqa: PLC0415

    stated = re.findall(r"[Aa]nswer\s*:\s*(?:[\*\(\[\s`$]|\\boxed\{|\\text\{)*([A-D])(?![A-Za-z])", content or "")
    if stated:
        return stated[-1], "answer_line"
    loose = re.findall(r"(?<![A-Za-z0-9])([A-D])(?![A-Za-z0-9])", content or "")
    if loose:
        return loose[-1], "last_letter"
    return None, "none"


def _ask(base_url: str, model: str, item: dict, max_tokens: int, seed: int, timeout: int, hard_deadline: float) -> dict:
    """One chat completion for one question, tried up to three times on a connection error or a 5xx."""
    if time.monotonic() > hard_deadline:
        return {"error": "not asked: the time budget ran out"}
    body = {
        "model": model, "messages": [{"role": "user", "content": _prompt(item)}],
        "temperature": 0, "max_tokens": max_tokens, "seed": seed,
    }  # fmt: skip
    failure = ""
    for attempt in range(3):
        request = urllib.request.Request(
            f"{base_url}/v1/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )  # fmt: skip
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                payload = json.loads(reply.read().decode())
        except urllib.error.HTTPError as error:
            failure = f"{error.code} {error.read().decode()[:300]}"
            if error.code < 500:
                break
            time.sleep(2 + 3 * attempt)
            continue
        except (OSError, ValueError) as error:
            failure = repr(error)[:300]
            time.sleep(2 + 3 * attempt)
            continue
        choice = (payload.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        answer, how = _parse(content)
        return {
            "answer": answer, "parse": how, "finish_reason": choice.get("finish_reason"),
            "completion_tokens": (payload.get("usage") or {}).get("completion_tokens"),
            "content": content, "reasoning_chars": len(reasoning), "attempts": attempt + 1,
            "tool_calls": len(message.get("tool_calls") or []),
        }  # fmt: skip
    return {"error": failure or "no attempt ran"}


def _run_questions(base_url: str, sides: dict, items: list[dict], concurrency: int, **ask) -> list[dict]:
    """Ask every question of both models through one pool, so ``concurrency`` requests are in flight in total."""
    import concurrent.futures  # noqa: PLC0415

    records = [
        {key: item[key] for key in ("subject", "index", "gold")} for item in items
    ]
    with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
        futures = {
            pool.submit(_ask, base_url, model, item, **ask): (position, side)
            for position, item in enumerate(items)
            for side, model in sides.items()
        }
        done = 0
        for future in concurrent.futures.as_completed(futures):
            position, side = futures[future]
            records[position][side] = future.result()
            done += 1
            if done % 100 == 0:
                print(f"mmlu: {done}/{len(futures)} replies", flush=True)
    return records


def _exact_mcnemar(only_base: int, only_adapter: int) -> float:
    """Two-sided exact binomial p-value on the discordant pairs."""
    import math  # noqa: PLC0415

    total = only_base + only_adapter
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(min(only_base, only_adapter) + 1)) / 2**total
    return min(1.0, 2 * tail)


def _summarize(records: list[dict], sides: list[str]) -> dict:
    def tally(rows: list[dict]) -> dict:
        out: dict[str, Any] = {"questions": len(rows)}
        for side in sides:
            replies = [row[side] for row in rows]
            correct = sum(reply.get("answer") == row["gold"] for row, reply in zip(rows, replies, strict=True))
            out[side] = {
                "correct": correct,
                "accuracy": round(correct / max(len(rows), 1), 4),
                "unparseable": sum("error" not in reply and reply.get("answer") is None for reply in replies),
                "last_letter_fallback": sum(reply.get("parse") == "last_letter" for reply in replies),
                "length_cut": sum(reply.get("finish_reason") == "length" for reply in replies),
                "request_errors": sum("error" in reply for reply in replies),
                "mean_completion_tokens": round(
                    sum(reply.get("completion_tokens") or 0 for reply in replies) / max(len(rows), 1), 1
                ),
            }
        return out

    subjects: dict[str, list[dict]] = {}
    for row in records:
        subjects.setdefault(row["subject"], []).append(row)
    summary = {"per_subject": {name: tally(rows) for name, rows in subjects.items()}, "overall": tally(records)}
    if len(sides) == 2:
        first, second = sides
        right = [(row[first].get("answer") == row["gold"], row[second].get("answer") == row["gold"]) for row in records]
        only_first, only_second = right.count((True, False)), right.count((False, True))
        summary["paired"] = {
            "both_right": right.count((True, True)), f"only_{first}_right": only_first,
            f"only_{second}_right": only_second, "both_wrong": right.count((False, False)),
            "mcnemar_exact_p": _exact_mcnemar(only_first, only_second),
        }  # fmt: skip
    return summary


@app.function(
    image=trainer_image, cpu=8, memory=16384, volumes={"/mnt/halo": models, ADAPTERS: adapters}, timeout=4200,
    nonpreemptible=True,
)
def evaluate_mmlu(
    run: str,
    step: int,
    checkpoint_dir: str = "",
    subjects: str = ",".join(MMLU_SUBJECTS),
    concurrency: int = 48,
    max_tokens: int = 4096,
    seed: int = 1,
    request_timeout: int = 600,
    smoke: int = 10,
    gate_wait: int = 240,
    budget_seconds: int = 1500,
    max_model_len: int = 32768,
    rank: int = 32,
) -> dict:
    """Bring the server up with the adapter as evaluate_sft does, then score MMLU on the base model and the adapter.

    After a ``smoke``-question pass the raw replies are printed and stored under ``smoke:<evaluation>`` in the control
    dict; the full run starts when ``go:<evaluation>`` is set to "go" or ``gate_wait`` seconds pass, and is abandoned
    when it is set to "abort" or the smoke pass shows request errors or mostly unparsed replies. ``budget_seconds``
    is the time the full run may take: a later subject group starts only if it is projected to fit.
    """
    checkpoint = pathlib.Path(checkpoint_dir)
    name = f"{run}-checkpoint-{step}"
    exported = pathlib.Path(ADAPTERS) / "eval" / name
    if not exported.is_dir():
        if not (checkpoint / "adapter_model.safetensors").is_file():
            return {"error": f"{checkpoint} holds no adapter on the volume"}
        export = subprocess.run(
            ["python", "scripts/after_training/export_engine_adapter.py", "--adapter_dir", str(checkpoint),
             "--output_dir", str(exported)],
            cwd="/workspace", capture_output=True, text=True, check=False,
        )  # fmt: skip
        if export.returncode != 0:
            return {"error": "the adapter export failed", "tail": (export.stdout + export.stderr).splitlines()[-25:]}
        adapters.commit()
    wanted = [subject for subject in subjects.split(",") if subject]
    items = {subject: _load_subject(subject) for subject in wanted}
    print("mmlu: loaded", {subject: len(rows) for subject, rows in items.items()}, flush=True)

    started = time.monotonic()
    evaluation = time.strftime("mmlu-%m%d-%H%M%S")
    print(f"mmlu: evaluation {evaluation}", flush=True)
    server_run, token = time.strftime("%m%d-%H%M%S-") + secrets.token_hex(3), secrets.token_urlsafe(32)
    rendezvous[f"token:{server_run}"] = token
    serve.spawn(server_run, token, max_model_len, rank)
    done = threading.Event()

    def beat() -> None:
        while not done.is_set():
            with contextlib.suppress(Exception):
                rendezvous[f"beat:{server_run}"] = time.time()
            done.wait(60)

    try:
        while not (url := rendezvous.get(f"url:{server_run}")):
            if time.monotonic() - started > 1500:
                return {"server_run": server_run, "error": "the server published no URL in 25 minutes"}
            time.sleep(5)
        if url.startswith("FAILED"):
            return {"server_run": server_run, "error": url}
        server_wait = round(time.monotonic() - started)
        print(f"mmlu: server up after {server_wait}s", flush=True)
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

        sides = {"base": base, "adapter": name}
        output = pathlib.Path(RUNS) / evaluation
        output.mkdir(parents=True)
        ask = {"max_tokens": max_tokens, "seed": seed, "timeout": request_timeout}
        settings = {
            "dataset": "cais/mmlu test", "subjects": wanted, "models": sides, "temperature": 0,
            "max_tokens": max_tokens, "seed": seed, "request_timeout": request_timeout, "retries": 2,
            "concurrency_total": concurrency, "max_model_len": max_model_len, "max_lora_rank": rank,
            "prompt_example": _prompt(items[wanted[0]][0]), "chat_template_kwargs": None, "tools": None,
            "adapter_path": str(exported), "checkpoint_dir": checkpoint_dir, "budget_seconds": budget_seconds,
        }  # fmt: skip

        def save(result: dict) -> None:
            (output / "result.json").write_text(json.dumps(result, indent=1))
            models.commit()

        smoke_result: dict = {}
        if smoke:
            sample = [rows[index] for rows in items.values() for index in range(len(rows))][:: max(1, sum(map(len, items.values())) // smoke)][:smoke]
            smoke_records = _run_questions(
                base_url, sides, sample, concurrency, hard_deadline=time.monotonic() + 900, **ask
            )
            smoke_result = {"records": smoke_records, "summary": _summarize(smoke_records, list(sides))}
            for record in smoke_records:
                for side in sides:
                    reply = record[side]
                    print(
                        f"SMOKE {record['subject']}[{record['index']}] gold={record['gold']} {side}: "
                        f"{ {key: value for key, value in reply.items() if key != 'content'} } "
                        f"content_tail={(reply.get('content') or '')[-300:]!r}",
                        flush=True,
                    )
            print("SMOKE summary", json.dumps(smoke_result["summary"]["overall"]), flush=True)
            (output / "smoke.json").write_text(json.dumps(smoke_result, indent=1))
            models.commit()
            control[f"smoke:{evaluation}"] = smoke_result
            overall = smoke_result["summary"]["overall"]
            bad = [
                side for side in sides
                if overall[side]["request_errors"] or overall[side]["unparseable"] > len(sample) // 2
            ]  # fmt: skip
            if bad:
                result = {"evaluation": evaluation, "server_run": server_run, "settings": settings,
                          "error": f"the smoke pass failed for {bad}", "smoke": smoke_result}  # fmt: skip
                save(result)
                return result
            waited = time.monotonic()
            while time.monotonic() - waited < gate_wait and not (signal := control.get(f"go:{evaluation}")):
                time.sleep(3)
            signal = control.get(f"go:{evaluation}")
            print(f"mmlu: gate signal {signal!r}", flush=True)
            if signal == "abort":
                result = {"evaluation": evaluation, "server_run": server_run, "settings": settings,
                          "error": "aborted at the smoke gate", "smoke": smoke_result}  # fmt: skip
                save(result)
                return result

        groups = [wanted[:MMLU_CORE], *([subject] for subject in wanted[MMLU_CORE:])]
        full_started = time.monotonic()
        hard_deadline = full_started + budget_seconds + 240
        records: list[dict] = []
        skipped: list[str] = []
        timings: list[dict] = []
        for group in groups:
            batch = [item for subject in group for item in items[subject]]
            elapsed = time.monotonic() - full_started
            if records:
                projected = elapsed / len(records) * len(batch) * 1.5
                if skipped or elapsed + projected > budget_seconds:
                    skipped += group
                    print(f"mmlu: skipping {group}: {elapsed:.0f}s spent, {projected:.0f}s projected", flush=True)
                    continue
            group_started = time.monotonic()
            records += _run_questions(base_url, sides, batch, concurrency, hard_deadline=hard_deadline, **ask)
            timings.append({"subjects": group, "questions": len(batch), "seconds": round(time.monotonic() - group_started)})
            print(f"mmlu: finished {group} in {timings[-1]['seconds']}s", flush=True)
            result = {
                "evaluation": evaluation, "files": str(output), "run": run, "step": step, "server_run": server_run,
                "server_wait_seconds": server_wait, "settings": settings,
                "probe_tokens_differing": sum(a != b for a, b in zip(probes[base], probes[name], strict=False)),
                "subjects_skipped_for_time": skipped, "timings": timings,
                "summary": _summarize(records, list(sides)), "smoke": smoke_result.get("summary"),
                "seconds": round(time.monotonic() - started), "records": records,
            }  # fmt: skip
            save(result)
        result["subjects_skipped_for_time"] = skipped
        result["seconds"] = round(time.monotonic() - started)
        save(result)
        print("mmlu: summary", json.dumps(result["summary"]), flush=True)
        return result
    finally:
        done.set()
        rendezvous[f"stop:{server_run}"] = True
        models.commit()


@app.local_entrypoint()
def main(
    run: str,
    step: int,
    checkpoint_dir: str = "",
    subjects: str = ",".join(MMLU_SUBJECTS),
    concurrency: int = 48,
    max_tokens: int = 4096,
    seed: int = 1,
    request_timeout: int = 600,
    smoke: int = 10,
    gate_wait: int = 240,
    budget_seconds: int = 1500,
) -> None:
    result = evaluate_mmlu.remote(
        run, step, checkpoint_dir, subjects, concurrency, max_tokens, seed, request_timeout, smoke, gate_wait,
        budget_seconds,
    )  # fmt: skip
    target = pathlib.Path(__file__).resolve().parents[1] / "export" / "mmlu"
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"{result.get('evaluation', 'mmlu-failed')}.json"
    path.write_text(json.dumps(result, indent=1))
    compact = {key: value for key, value in result.items() if key not in ("records", "smoke")}
    print(json.dumps(compact, indent=1))
    for row in result.get("records", []):
        print(
            row["subject"], row["index"], row["gold"],
            *(f"{side}={row[side].get('answer')}/{row[side].get('finish_reason')}/{row[side].get('completion_tokens')}"
              for side in ("base", "adapter")),
        )  # fmt: skip
    print(f"saved {path}")
