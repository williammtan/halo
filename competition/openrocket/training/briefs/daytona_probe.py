"""Run the brief generator's probe stage on Daytona sandboxes, one shard of candidates per sandbox.

    DAYTONA_API_KEY=... python daytona_probe.py test --cpu 16
    DAYTONA_API_KEY=... python daytona_probe.py run --dir gen-s3 --sandboxes 8 --cpu 16

Each sandbox probes its shard in the background; this script polls, then downloads probed/ and the log into
--dir. Briefs already in --dir/probed are skipped.
"""

import argparse
import io
import json
import os
import pathlib
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor

import daytona
from daytona import v0

ROCKET = pathlib.Path(__file__).resolve().parents[2]
JAR_URL = "https://github.com/openrocket/openrocket/releases/download/release-24.12/OpenRocket-24.12.jar"
JAR_SHA256 = "4959b72f52f5f607941e9722abbb7b7f0c4a38ebbbf84204a329db9f31c4f897"
JAR = "/opt/openrocket/OpenRocket-24.12.jar"
LABEL = {"job": "rocket-probe"}


def image() -> v0.Image:
    return (
        v0.Image.debian_slim("3.11")
        .run_commands(
            "apt-get update && apt-get install -y --no-install-recommends default-jre-headless curl ca-certificates"
            " && rm -rf /var/lib/apt/lists/*",
            f"mkdir -p /opt/openrocket && curl -fsSL -o {JAR} {JAR_URL}"
            f" && echo '{JAR_SHA256}  {JAR}' | sha256sum -c -"
            ' && ln -s "$(dirname "$(dirname "$(readlink -f "$(which java)")")")" /opt/java',
        )
        .pip_install("mcp==1.30.0", "orhelper==0.2.1", "cma>=4.0")
        .add_local_dir(str(ROCKET / "openrocket_env"), "/rocket/openrocket_env")
        .add_local_dir(str(ROCKET / "halo_integration"), "/rocket/halo_integration")
        .env({"OPENROCKET_APP": JAR, "JAVA_HOME": "/opt/java", "PYTHONPATH": "/rocket"})
    )


def client():
    return daytona.Daytona(daytona.DaytonaConfig(api_key=os.environ["DAYTONA_API_KEY"])).v0


def create(api, cpu: int, memory: int, name: str):
    params = v0.CreateSandboxFromImageParams(
        name=name,
        image=image(),
        resources=v0.Resources(cpu=cpu, memory=memory, disk=10),
        labels=LABEL,
        auto_stop_interval=0,
        auto_delete_interval=180,
    )
    return api.create(params, timeout=1200, on_snapshot_create_logs=lambda line: None)


def run_shard(api, index: int, names: list[str], folder: pathlib.Path, cpu: int, memory: int) -> dict:
    started = time.monotonic()
    sandbox = create(api, cpu, memory, f"rocket-probe-{index}-{int(time.time())}")
    try:
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            for name in names:
                tar.add(folder / "candidates" / name, arcname=f"candidates/{name}")
        sandbox.fs.upload_file(buffer.getvalue(), "/tmp/candidates.tgz")
        sandbox.process.exec("mkdir -p /work && tar -xzf /tmp/candidates.tgz -C /work", timeout=120)
        sandbox.process.exec(
            # A killed worker ends the stage; the stage skips finished briefs, so it is simply started again.
            f"cd /rocket && (nohup sh -c 'for attempt in $(seq 40); do JAVA_TOOL_OPTIONS=-Xmx1100m python -m"
            f" halo_integration.generate_briefs probe --dir /work --workers {max(1, min(cpu, memory // 2))} --chunk 2"
            f" >> /work/probe.out 2>&1 && break; done; echo $? > /work/exit' > /dev/null 2>&1 &)",
            timeout=60,
        )
        while True:
            time.sleep(30)
            state = sandbox.process.exec(
                "cat /work/exit 2>/dev/null; echo; wc -l < /work/probe_log.jsonl 2>/dev/null", timeout=60
            ).result.split()
            if state and len(state) == 2:
                break
            print(
                f"shard {index}: {state[-1] if state else 0}/{len(names)} after {time.monotonic() - started:.0f}s",
                flush=True,
            )
            if time.monotonic() - started > 3 * 3600:
                break
        sandbox.process.exec("cd /work && tar -czf /tmp/out.tgz probed probe_log.jsonl probe.out", timeout=300)
        data = sandbox.fs.download_file("/tmp/out.tgz")
        target = folder / "shards" / f"{index}"
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            tar.extractall(target, filter="data")
        (folder / "probed").mkdir(exist_ok=True)
        kept = 0
        for path in (target / "probed").glob("*.json"):
            destination = folder / "probed" / path.name
            if not destination.exists():
                destination.write_bytes(path.read_bytes())
            kept += 1
        with (folder / "probe_log.daytona.jsonl").open("a") as log:
            log.write((target / "probe_log.jsonl").read_text())
        return {"shard": index, "candidates": len(names), "probed": kept, "seconds": round(time.monotonic() - started)}
    finally:
        api.delete(sandbox)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["test", "run", "cleanup"])
    parser.add_argument("--dir", type=pathlib.Path, default=pathlib.Path("gen-s3"))
    parser.add_argument("--sandboxes", type=int, default=8)
    parser.add_argument("--cpu", type=int, default=16)
    parser.add_argument("--memory", type=int, default=32)
    parser.add_argument("--plan", default="")
    parser.add_argument("--skip-first", type=int, default=0, help="Leave this many pending candidates to a local run.")
    args = parser.parse_args()
    api = client()
    if args.mode == "cleanup":
        for sandbox in api.list():
            if (sandbox.name or "").startswith("rocket-probe"):
                print("deleting", sandbox.name)
                api.delete(sandbox)
        return
    if args.mode == "test":
        sandbox = create(api, args.cpu, args.memory, f"rocket-probe-test-{int(time.time())}")
        try:
            print(
                sandbox.process.exec(
                    "nproc; free -g | sed -n 2p; java -version 2>&1 | head -1; ls /rocket", timeout=60
                ).result
            )
            check = "import jpype, orhelper; from halo_integration import generate_briefs; print('imports ok')"
            print(sandbox.process.exec(f'cd /rocket && python -c "{check}"', timeout=120).result)
        finally:
            api.delete(sandbox)
        return
    done = {path.name for path in (args.dir / "probed").glob("*.json")}
    pending = sorted(path.name for path in (args.dir / "candidates").glob("*.json") if path.name not in done)
    pending = pending[args.skip_first :]
    # --plan "4:4,4:4,2:2" gives each sandbox its cores:GiB; candidates are dealt out in proportion to cores.
    plan = (
        [tuple(int(part) for part in item.split(":")) for item in args.plan.split(",")]
        if args.plan
        else [(args.cpu, args.memory)] * args.sandboxes
    )
    slots = [index for index, (cpu, memory) in enumerate(plan) for _ in range(max(1, min(cpu, memory // 2)))]
    shards = [[] for _ in plan]
    for position, name in enumerate(pending):
        shards[slots[position % len(slots)]].append(name)
    print(f"{len(pending)} candidates over sandboxes {plan}", flush=True)
    with ThreadPoolExecutor(len(shards)) as pool:
        futures = [
            pool.submit(run_shard, api, index, names, args.dir, plan[index][0], plan[index][1])
            for index, names in enumerate(shards)
        ]
        for future in futures:
            try:
                print(json.dumps(future.result()), flush=True)
            except Exception as error:
                print(f"SHARD_FAILED {error!r}"[:500], flush=True)


if __name__ == "__main__":
    main()
