"""Run the brief generator's probe stage on Modal CPU containers, a few candidates per call.

    uvx modal run modal_probe.py --dir gen-s3

Candidates not yet in --dir/probed are dealt out in small batches; each finished batch is written back as it lands.
"""

import json
import pathlib
import subprocess

import modal

ROCKET = pathlib.Path(__file__).resolve().parents[2]
JAR = "/opt/openrocket/OpenRocket-24.12.jar"
JAR_SHA256 = "4959b72f52f5f607941e9722abbb7b7f0c4a38ebbbf84204a329db9f31c4f897"
WORKERS = 4

app = modal.App("rocket-brief-probe")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("default-jre-headless", "curl", "ca-certificates")
    .run_commands(
        f"mkdir -p /opt/openrocket && curl -fsSL -o {JAR}"
        " https://github.com/openrocket/openrocket/releases/download/release-24.12/OpenRocket-24.12.jar"
        f" && echo '{JAR_SHA256}  {JAR}' | sha256sum -c -"
        ' && ln -s "$(dirname "$(dirname "$(readlink -f "$(which java)")")")" /opt/java',
    )
    .pip_install("mcp==1.30.0", "orhelper==0.2.1", "cma>=4.0")
    .env({"OPENROCKET_APP": JAR, "JAVA_HOME": "/opt/java", "PYTHONPATH": "/rocket", "JAVA_TOOL_OPTIONS": "-Xmx1100m"})
    .add_local_dir(str(ROCKET / "openrocket_env"), "/rocket/openrocket_env", ignore=["**/__pycache__"])
    .add_local_dir(str(ROCKET / "halo_integration"), "/rocket/halo_integration", ignore=["**/__pycache__"])
)


@app.function(image=image, cpu=WORKERS, memory=10240, timeout=1800, retries=1, max_containers=60)
def probe(batch: dict[str, str]) -> dict:
    work = pathlib.Path("/tmp/work")
    (work / "candidates").mkdir(parents=True, exist_ok=True)
    for name, text in batch.items():
        (work / "candidates" / name).write_text(text)
    command = ["python", "-m", "halo_integration.generate_briefs", "probe", "--dir", str(work),
               "--workers", str(WORKERS), "--chunk", "2"]  # fmt: skip
    # A killed worker ends the stage; it skips finished briefs, so it is started again.
    for _ in range(4):
        run = subprocess.run(command, cwd="/rocket", capture_output=True, text=True, check=False)
        if run.returncode == 0:
            break
    log = work / "probe_log.jsonl"
    return {
        "returncode": run.returncode,
        "probed": {path.name: path.read_text() for path in (work / "probed").glob("*.json") if path.name in batch},
        "log": log.read_text() if log.exists() else "",
        "tail": run.stderr[-600:] if run.returncode else "",
    }


@app.local_entrypoint()
def main(dir: str = "gen-s3", batch: int = 8) -> None:
    folder = pathlib.Path(dir)
    (folder / "probed").mkdir(exist_ok=True)
    done = {path.name for path in (folder / "probed").glob("*.json")}
    pending = sorted(path for path in (folder / "candidates").glob("*.json") if path.name not in done)
    batches = [
        {path.name: path.read_text() for path in pending[index : index + batch]}
        for index in range(0, len(pending), batch)
    ]
    print(f"MODAL_PROBE {len(pending)} candidates in {len(batches)} batches", flush=True)
    kept = failed = 0
    with (folder / "probe_log.modal.jsonl").open("a") as log:
        for result in probe.map(batches, order_outputs=False, return_exceptions=True):
            if isinstance(result, Exception) or result["returncode"]:
                failed += 1
                print(f"MODAL_PROBE_FAILED {str(result)[:300]}", flush=True)
                if isinstance(result, Exception):
                    continue
            for name, text in result["probed"].items():
                (folder / "probed" / name).write_text(text)
                kept += 1
            log.write(result["log"])
            log.flush()
    print(json.dumps({"stage": "modal_probe", "kept": kept, "failed_batches": failed}), flush=True)
