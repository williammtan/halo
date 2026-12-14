"""HTTP relays that let a Halo trainer and its vLLM rollout server run in two Modal containers.

Modal runs one image per container and has no live shared filesystem between two, while adapter sync needs both: the
trainer writes each adapter version to a directory and asks the server to load it by path. The trainer-side relay
listens where the trainer dials (`rollout_server_url`), and before it forwards a load request it sends the adapter
directory to the server-side relay, which writes it at the same path. Every other request passes through unchanged.
"""

import asyncio
import json
import pathlib
import shutil
import threading

import aiohttp  # ty: ignore[import-not-found]
from aiohttp import web  # ty: ignore[import-not-found]

TOKEN_HEADER = "x-halo-relay-token"
ADAPTER_ROUTE = "/_relay/adapter"
LOAD_ROUTE = "/v1/load_lora_adapter"
UNLOAD_ROUTE = "/v1/unload_lora_adapter"
# Headers a proxy owns itself: the connection's framing and the upstream's address.
_HOP_HEADERS = {"connection", "keep-alive", "transfer-encoding", "content-length", "host", TOKEN_HEADER}
_CHUNK = 1 << 20
# An adapter load or unload is tried this many times: the trainer treats one failed load as fatal for the run.
CONTROL_ATTEMPTS = 6


def _forwarded_headers(headers, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Drop the headers each hop sets for itself, the relay token among them, and add ``extra``.

    Args:
        headers: The request or response headers.
        extra: Headers to add.

    Returns:
        The headers to send on.
    """
    kept = {name: value for name, value in headers.items() if name.lower() not in _HOP_HEADERS}
    return {**kept, **(extra or {})}


async def _forward(
    request, session, upstream: str, extra_headers: dict[str, str] | None = None, body: bytes | None = None
):
    """Send ``request`` to ``upstream`` and stream its response back as it arrives.

    Args:
        request: The incoming request.
        session: The client session to send with.
        upstream: Base URL to forward to.
        extra_headers: Headers to add to the forwarded request.
        body: The request body, when the caller has already read it.

    Returns:
        The streamed response.
    """
    data = await request.read() if body is None else body
    headers = _forwarded_headers(request.headers, extra_headers)
    async with session.request(request.method, upstream + request.rel_url.path_qs, headers=headers, data=data) as reply:
        response = web.StreamResponse(status=reply.status, headers=_forwarded_headers(reply.headers))
        await response.prepare(request)
        async for chunk in reply.content.iter_any():
            await response.write(chunk)
        await response.write_eof()
        return response


async def _forward_control(
    request, session, upstream: str, extra_headers: dict[str, str] | None = None, body: bytes | None = None
):
    """Send an adapter load or unload to ``upstream``, trying again when the connection drops or the reply is a 5xx.

    The reply is read whole before anything is returned, so a failed attempt leaves nothing half-sent. A load that
    an earlier attempt already completed comes back as a success.

    Args:
        request: The incoming request.
        session: The client session to send with.
        upstream: Base URL to forward to.
        extra_headers: Headers to add to the forwarded request.
        body: The request body, when the caller has already read it.

    Returns:
        The upstream's reply, or a 502 naming the last failure once every attempt has failed.
    """
    data = await request.read() if body is None else body
    headers = _forwarded_headers(request.headers, extra_headers)
    failure = "no attempt ran"
    for attempt in range(CONTROL_ATTEMPTS):
        if attempt:
            await asyncio.sleep(min(2.0 * attempt, 10.0))
        try:
            async with session.request(
                request.method, upstream + request.rel_url.path_qs, headers=headers, data=data
            ) as reply:
                payload = await reply.read()
                status = reply.status
                kept = _forwarded_headers(reply.headers)
        except (aiohttp.ClientError, OSError, asyncio.TimeoutError) as error:
            failure = repr(error)
            print(f"relay: {request.path} attempt {attempt + 1} failed: {failure}"[:300], flush=True)
            continue
        if status >= 500:
            failure = f"{status} {payload[:300]!r}"
            print(f"relay: {request.path} attempt {attempt + 1} answered {failure}"[:400], flush=True)
            continue
        if attempt and request.path == LOAD_ROUTE and status in (400, 409) and b"already" in payload.lower():
            return web.json_response({"relay": "the adapter was already loaded by an earlier attempt"})
        return web.Response(status=status, body=payload, headers=kept)
    return web.json_response({"error": f"relay gave up on {request.path}: {failure}"}, status=502)


def _client_session():
    """Open a client session with no total timeout and no connection limit.

    Returns:
        The session. A generation can run for minutes, so only connect and idle reads time out.
    """
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=60, sock_read=7200)
    return aiohttp.ClientSession(timeout=timeout, auto_decompress=False, connector=aiohttp.TCPConnector(limit=0))


def build_server_relay(upstream: str, token: str, adapter_root: str, refresh=None):
    """Build the relay that sits beside the engine.

    It forwards to ``upstream`` and refuses a request without ``token``, since the tunnel that reaches it is
    public. Adapters reach ``adapter_root`` one of two ways: pushed over the tunnel, or through a volume both
    containers mount, which ``refresh`` brings up to date before each load.

    Args:
        upstream: Base URL of the engine.
        token: The shared relay token.
        adapter_root: Directory that adapters are written under.
        refresh: Blocking call that brings the shared volume up to date, or None to accept pushed adapters.

    Returns:
        The aiohttp application.
    """
    root = pathlib.Path(adapter_root).resolve()
    loaded: dict[str, pathlib.Path] = {}

    @web.middleware
    async def require_token(request, handler):
        if request.headers.get(TOKEN_HEADER) != token:
            return web.json_response({"error": "missing or wrong relay token"}, status=403)
        return await handler(request)

    async def receive_adapter(request):
        target = await asyncio.to_thread(pathlib.Path(request.query["path"]).resolve)
        if root not in target.parents:
            return web.json_response({"error": f"{target} is outside {root}"}, status=400)
        staging = target.with_name(target.name + ".incoming")
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        untar = await asyncio.create_subprocess_exec("tar", "-x", "-C", str(staging), stdin=asyncio.subprocess.PIPE)
        stdin = untar.stdin
        assert stdin is not None  # the subprocess was opened with a stdin pipe
        async for chunk in request.content.iter_chunked(_CHUNK):
            stdin.write(chunk)
            await stdin.drain()
        stdin.close()
        if await untar.wait() != 0:
            shutil.rmtree(staging, ignore_errors=True)
            return web.json_response({"error": "tar could not unpack the adapter"}, status=500)
        shutil.rmtree(target, ignore_errors=True)
        staging.rename(target)
        files = sorted(path.name for path in target.iterdir())
        return web.json_response({"path": str(target), "files": files})

    async def forward(request):
        body = await request.read()
        if request.path == LOAD_ROUTE:
            if refresh is not None:
                await asyncio.to_thread(refresh)
            else:
                fields = json.loads(body)
                loaded[fields["lora_name"]] = pathlib.Path(fields["lora_path"])
        send = _forward_control if request.path in (LOAD_ROUTE, UNLOAD_ROUTE) else _forward
        response = await send(request, request.app["session"], upstream, body=body)
        if request.path == UNLOAD_ROUTE and response.status < 300:
            retired = loaded.pop(json.loads(body)["lora_name"], None)
            if retired is not None and root in retired.resolve().parents:
                shutil.rmtree(retired, ignore_errors=True)
        return response

    async def open_session(app):
        app["session"] = _client_session()
        yield
        await app["session"].close()

    app = web.Application(middlewares=[require_token], client_max_size=64 << 20)
    app.cleanup_ctx.append(open_session)
    app.router.add_put(ADAPTER_ROUTE, receive_adapter)
    app.router.add_route("*", "/{tail:.*}", forward)
    return app


def build_trainer_relay(remote: str, token: str, publish=None):
    """Build the relay the trainer dials.

    It forwards to ``remote`` with ``token``. Ahead of a request that loads an adapter it makes the directory
    reach the server: ``publish`` where both mount one volume, a push over the tunnel otherwise.

    Args:
        remote: Base URL of the server relay.
        token: The shared relay token.
        publish: Blocking call that commits the shared volume, or None to push adapters over the tunnel.

    Returns:
        The aiohttp application.
    """
    credentials = {TOKEN_HEADER: token}

    async def tar_stream(directory: pathlib.Path):
        tar = await asyncio.create_subprocess_exec(
            "tar", "-c", "-C", str(directory), ".", stdout=asyncio.subprocess.PIPE
        )
        stdout = tar.stdout
        assert stdout is not None  # the subprocess was opened with a stdout pipe
        while chunk := await stdout.read(_CHUNK):
            yield chunk
        if await tar.wait() != 0:
            raise RuntimeError(f"tar could not read {directory}")

    async def forward(request):
        session = request.app["session"]
        body = await request.read()
        if request.path == LOAD_ROUTE:
            directory = pathlib.Path(json.loads(body)["lora_path"])
            if not await asyncio.to_thread(directory.is_dir):
                return web.json_response({"error": f"{directory} is no directory on the trainer's side"}, status=404)
            if publish is not None:
                await asyncio.to_thread(publish)
            else:
                push = session.put(
                    remote + ADAPTER_ROUTE,
                    params={"path": str(directory)},
                    headers=credentials,
                    data=tar_stream(directory),
                )
                async with push as pushed:
                    if pushed.status != 200:
                        detail = (await pushed.text())[:400]
                        return web.json_response(
                            {"error": f"the adapter push failed: {pushed.status} {detail}"}, status=502
                        )
        try:
            send = _forward_control if request.path in (LOAD_ROUTE, UNLOAD_ROUTE) else _forward
            return await send(request, session, remote, extra_headers=credentials, body=body)
        except aiohttp.ClientError as error:
            return web.json_response({"error": f"relay could not reach the server: {error!r}"}, status=502)

    async def open_session(app):
        app["session"] = _client_session()
        yield
        await app["session"].close()

    app = web.Application(client_max_size=64 << 20)
    app.cleanup_ctx.append(open_session)
    app.router.add_route("*", "/{tail:.*}", forward)
    return app


def serve_in_thread(app, port: int, host: str = "127.0.0.1") -> int:
    """Serve ``app`` from a daemon thread with its own event loop.

    Port 0 takes a free port, which a container that Modal reuses needs: an earlier call's relay still holds
    its port.

    Args:
        app: The aiohttp application.
        port: Port to listen on, or 0 for a free one.
        host: Address to bind.

    Returns:
        The port, once the relay accepts connections.

    Raises:
        RuntimeError: If the relay does not start within 30 seconds.
    """
    ready = threading.Event()
    outcome: dict = {}

    def run() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            runner = web.AppRunner(app)
            loop.run_until_complete(runner.setup())
            site = web.TCPSite(runner, host, port)
            loop.run_until_complete(site.start())
            outcome["port"] = runner.addresses[0][1]
        except Exception as error:
            outcome["error"] = error
        finally:
            ready.set()
        if "port" in outcome:
            loop.run_forever()

    threading.Thread(target=run, daemon=True).start()
    if not ready.wait(30) or "error" in outcome:
        raise RuntimeError(f"the relay did not start on {host}:{port}") from outcome.get("error")
    return outcome["port"]
