"""CPU-only check of relay.py across two Modal containers.

One container runs a fake engine behind the server relay and a public tunnel. A client reaches it only through the
trainer relay. Run from this directory, since it imports relay.py beside it:

    modal run relay_test.py
"""

import asyncio
import concurrent.futures
import hashlib
import json
import os
import pathlib
import secrets
import shutil
import time
import urllib.error
import urllib.request

import modal  # ty: ignore[import-not-found]
import relay

image = modal.Image.debian_slim(python_version="3.12").pip_install("aiohttp>=3.12").add_local_python_source("relay")
with image.imports():
    from aiohttp import web  # ty: ignore[import-not-found]
app = modal.App("halo-relay-test")
rendezvous = modal.Dict.from_name("halo-relay-rendezvous", create_if_missing=True)
ADAPTER_ROOT = "/tmp/halo-adapters"
SHARED_ROOT = "/mnt/adapters"
adapters = modal.Volume.from_name("halo-relay-test-adapters", create_if_missing=True, version=2)


def _describe_directory(directory: pathlib.Path) -> dict[str, list] | None:
    """Describe the files of an adapter directory by size and SHA-256.

    Args:
        directory: The adapter directory to read.

    Returns:
        A map of file name to ``[size, sha256]``, or None when the directory does not exist.
    """
    if not directory.is_dir():
        return None
    return {
        path.name: [path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()]
        for path in sorted(directory.iterdir())
    }


def _fake_engine() -> "web.Application":
    """Build a fake engine that mimics the vLLM routes the relay forwards.

    Returns:
        The aiohttp application serving health, chat, adapter load and unload, and a path-exists probe.
    """

    async def health(_request):
        """Answer the health check."""
        return web.json_response({"ok": True})

    async def chat(request):
        """Echo the request's ``n`` and Authorization header after an optional sleep."""
        body = await request.json()
        await asyncio.sleep(body.get("sleep", 0))
        return web.json_response({"echo": body["n"], "auth": request.headers.get("Authorization")})

    async def load(request):
        """Report the size and SHA-256 of each file in the adapter directory, or 404 when it is absent."""
        body = await request.json()
        directory = pathlib.Path(body["lora_path"])
        files = await asyncio.to_thread(_describe_directory, directory)
        if files is None:
            return web.json_response({"error": f"{directory} does not exist"}, status=404)
        return web.json_response({"files": files})

    async def unload(_request):
        """Acknowledge an adapter unload."""
        return web.json_response({"ok": True})

    async def exists(request):
        """Report whether the queried path exists on this container."""
        path = pathlib.Path(request.query["path"])
        return web.json_response({"exists": await asyncio.to_thread(path.exists)})

    engine = web.Application()
    engine.router.add_get("/health", health)
    engine.router.add_post("/v1/chat/completions", chat)
    engine.router.add_post("/v1/load_lora_adapter", load)
    engine.router.add_post("/v1/unload_lora_adapter", unload)
    engine.router.add_get("/exists", exists)
    return engine


@app.function(image=image, timeout=900, volumes={SHARED_ROOT: adapters})
def fake_server(run: str, token: str, shared: bool) -> None:
    """Serve the fake engine behind the server relay and publish a tunnel URL until told to stop.

    Args:
        run: The run id keying the rendezvous entries.
        token: The bearer token the server relay requires.
        shared: Whether adapters travel over the shared volume rather than the tunnel.
    """
    relay.serve_in_thread(_fake_engine(), 8001)
    server = relay.build_server_relay(
        "http://127.0.0.1:8001",
        token,
        SHARED_ROOT if shared else ADAPTER_ROOT,
        refresh=adapters.reload if shared else None,
    )
    relay.serve_in_thread(server, 8000, host="0.0.0.0")
    with modal.forward(8000) as tunnel:
        rendezvous[f"url:{run}"] = tunnel.url
        while not rendezvous.get(f"stop:{run}"):
            time.sleep(2)


@app.function(image=image, timeout=900, volumes={SHARED_ROOT: adapters})
def client(shared: bool, megabytes: int = 300) -> dict:
    """Exercise the trainer relay against the fake server in the other container.

    Args:
        shared: Whether adapters travel over the shared volume rather than the tunnel.
        megabytes: Size of each test adapter's weights file.

    Returns:
        Timings and pass/fail observations for health, load, concurrency, unload and a missing directory.
    """
    run, token = secrets.token_hex(8), secrets.token_urlsafe(32)
    fake_server.spawn(run, token, shared)
    started = time.monotonic()
    while not (url := rendezvous.get(f"url:{run}")):
        time.sleep(2)
    relay.serve_in_thread(relay.build_trainer_relay(url, token, publish=adapters.commit if shared else None), 8000)
    local = "http://127.0.0.1:8000"
    result = {
        "mode": "shared volume" if shared else "push over the tunnel",
        "server_up_seconds": round(time.monotonic() - started, 1),
    }
    root = SHARED_ROOT if shared else ADAPTER_ROOT

    def call(base, path, body=None, headers=None):
        """Send a request and return the status with the decoded JSON body, HTTP errors included."""
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            base + path, data=data, headers={"Content-Type": "application/json", **(headers or {})}
        )
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            raw = error.read()
            try:
                return error.code, json.loads(raw or b"{}")
            except ValueError:
                return error.code, {"text": raw.decode(errors="replace")[:200]}

    try:
        result["health_through_relay"] = call(local, "/health")
        result["direct_without_token"] = call(url, "/health")[0]
        directory = pathlib.Path(root) / f"halo-adapter-{run}"
        directory.mkdir(parents=True)
        (directory / "adapter_config.json").write_text(json.dumps({"r": 16}))
        (directory / "adapter_model.safetensors").write_bytes(os.urandom(megabytes << 20))
        want = {
            path.name: [path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()]
            for path in sorted(directory.iterdir())
        }
        started = time.monotonic()
        status, loaded = call(
            local, "/v1/load_lora_adapter", {"lora_name": directory.name, "lora_path": str(directory)}
        )
        result["load_status"] = status
        result["adapter_arrived_intact"] = loaded.get("files") == want
        result[f"load_seconds_{megabytes}mb"] = round(time.monotonic() - started, 1)
        started = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(32) as pool:
            replies = list(
                pool.map(
                    lambda n: call(local, "/v1/chat/completions", {"n": n, "sleep": 3}, {"Authorization": "Bearer k"}),
                    range(32),
                )
            )
        result["concurrent_32_ok"] = [reply for _, reply in replies] == [
            {"echo": n, "auth": "Bearer k"} for n in range(32)
        ]
        result["concurrent_32_seconds"] = round(time.monotonic() - started, 1)
        result["unload_status"] = call(local, "/v1/unload_lora_adapter", {"lora_name": directory.name})[0]
        if not shared:
            result["server_copy_removed_after_unload"] = not call(local, f"/exists?path={directory}")[1]["exists"]
        # A second version, as each training step publishes one.
        second = pathlib.Path(root) / f"halo-adapter-{run}-b"
        second.mkdir()
        (second / "adapter_model.safetensors").write_bytes(os.urandom(megabytes << 20))
        started = time.monotonic()
        status, again = call(local, "/v1/load_lora_adapter", {"lora_name": second.name, "lora_path": str(second)})
        result["second_load"] = [status, round(time.monotonic() - started, 1), sorted(again.get("files", {}))]
        result["load_of_missing_dir"] = call(
            local, "/v1/load_lora_adapter", {"lora_name": "x", "lora_path": f"{root}/absent"}
        )[0]
    finally:
        rendezvous[f"stop:{run}"] = True
        if shared:
            for leftover in pathlib.Path(root).glob(f"halo-adapter-{run}*"):
                shutil.rmtree(leftover, ignore_errors=True)
            adapters.commit()
    return result


@app.local_entrypoint()
def main() -> None:
    """Run the relay test in shared-volume mode and print the result."""
    print(json.dumps(client.remote(shared=True, megabytes=800), indent=1))
