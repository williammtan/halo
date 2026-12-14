"""Generate training briefs in stages: sample, probe for a reachable target, then write the mission prose.

    python -m halo_integration.generate_briefs sample --n 3000 --seed 1 --out runs/gen-v2
    python -m halo_integration.generate_briefs probe --dir runs/gen-v2 --workers 10
    python -m halo_integration.generate_briefs prose --dir runs/gen-v2

Without API credentials, the prose can come from agents instead: prose-export writes request files under
prose/requests/, an agent answers each with a reply file under prose/replies/, and prose-import checks and
keeps the missions (--fallback then gives every brief left its template mission).

Each stage reads the previous stage's folder under --dir and writes its own: candidates/, probed/, final/.
A stage skips briefs it has already written, so an interrupted run can continue. The probe stage needs the
OpenRocket app; the prose stage needs Anthropic API credentials and the prose extra (anthropic).
"""

from __future__ import annotations

import json
import os
import time
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from random import Random
from typing import Any

from halo_integration.witness_search import _submission, probe_motors
from openrocket_env.briefs.generate import (
    mission_problems,
    sample_brief,
    set_target,
    target_from_probes,
    template_mission,
    too_close,
)
from openrocket_env.briefs.load import list_briefs, load_brief
from openrocket_env.briefs.render import render_prompt
from openrocket_env.briefs.schema import Brief, validate_brief
from openrocket_env.competition import evaluate
from openrocket_env.constants.generate import GENERATOR_VERSION, PROSE_ATTEMPTS, PROSE_MAX_TOKENS, PROSE_MODEL
from openrocket_env.constants.simulation import DEFAULT_APP
from openrocket_env.simulator import open_worker

try:
    import anthropic
except ImportError:
    anthropic = None

PROSE_SYSTEM = (
    "You write the one- or two-sentence mission statement at the top of a model-rocketry contest brief. "
    "You are given the brief's facts. Write the mission in the voice of a contest rule book: what the team "
    "must fly, carry and recover. Rules: state only facts given to you; do not change or add any number or "
    "unit; do not mention flight time, duration, seconds, egg survival or cracking, points, penalties, or any "
    "requirement not in the facts; do not name a real contest or organisation. Reply with the mission text "
    "only, no heading or quotes."
)


def _write(path: Path, brief: Brief) -> None:
    """Save a brief as JSON.

    Args:
        path: File to write.
        brief: The brief.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(brief, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sample(n: int, seed: int, out: Path) -> None:
    """Sample candidates, dropping any too close to a tier 1 brief.

    Args:
        n: Number of candidates to draw.
        seed: Generator seed.
        out: Working folder; candidates go in out/candidates/.
    """
    tier1 = list_briefs()
    kept = dropped = 0
    for index in range(n):
        brief = sample_brief(seed, index)
        if too_close(brief, tier1):
            dropped += 1
            continue
        _write(out / "candidates" / f"{brief['brief_id']}.json", brief)
        kept += 1
    print(json.dumps({"stage": "sample", "kept": kept, "dropped_close_to_tier1": dropped}))


def _probe_chunk(paths: list[Path], app: str, out: Path) -> list[dict[str, Any]]:
    """Probe a chunk of candidates in one process and JVM, and give each a reachable target.

    Args:
        paths: Candidate brief files.
        app: OpenRocket app path.
        out: Working folder; probed briefs go in out/probed/.

    Returns:
        One log record per candidate.
    """
    tier1 = list_briefs()
    records = []
    with open_worker(Path(app)) as helper:
        for path in paths:
            brief = load_brief(path)
            # Probe with a point objective: a declared objective would fail its declaration check.
            probe_brief = {**brief, "objective": {"kind": "point", "shown": "-", "target_m": 100.0}}
            started = time.time()

            def run(design: dict[str, Any], probe_brief: Brief = probe_brief) -> dict[str, Any]:
                """Fly one probe design."""
                return evaluate(helper, probe_brief, _submission(design, probe_brief, None))

            probes = probe_motors(run, probe_brief)
            legal = [p.apogee_m for p in probes if p.legal and p.apogee_m > 0]
            rng = Random(f"{GENERATOR_VERSION}:probe:{brief['brief_id']}")
            target = target_from_probes(brief, legal, rng)
            record: dict[str, Any] = {
                "brief_id": brief["brief_id"],
                "probes": len(probes),
                "legal_probes": len(legal),
                "seconds": round(time.time() - started, 1),
            }
            if target is None:
                record["result"] = "no_reachable_target"
            else:
                probed = set_target(brief, target, rng)
                errors = validate_brief(probed)
                close = too_close(probed, tier1)
                if errors:
                    record["result"] = "invalid: " + "; ".join(errors)
                elif close:
                    record["result"] = f"close_to_tier1: {close}"
                else:
                    _write(out / "probed" / path.name, probed)
                    record.update(result="probed", target_m=target)
            records.append(record)
    return records


def probe(folder: Path, workers: int, chunk: int, app: str) -> None:
    """Probe every candidate not yet probed, in parallel processes.

    Args:
        folder: Working folder with candidates/.
        workers: Parallel processes, one JVM each.
        chunk: Candidates per process.
        app: OpenRocket app path.
    """
    done = {p.name for p in (folder / "probed").glob("*.json")}
    logged = set()
    log = folder / "probe_log.jsonl"
    if log.exists():
        logged = {json.loads(line)["brief_id"] + ".json" for line in log.read_text(encoding="utf-8").splitlines()}
    todo = [p for p in sorted((folder / "candidates").glob("*.json")) if p.name not in done | logged]
    chunks = [todo[i : i + chunk] for i in range(0, len(todo), chunk)]
    # One JVM per process: JPype cannot restart a JVM, so each chunk gets a fresh worker process.
    with ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=1) as pool, log.open("a", encoding="utf-8") as f:
        futures = [pool.submit(_probe_chunk, c, app, folder) for c in chunks]
        for future in as_completed(futures):
            for record in future.result():
                f.write(json.dumps(record) + "\n")
                f.flush()
                print(json.dumps(record), flush=True)


def _facts(brief: Brief) -> str:
    """Give the prose writer the brief's facts: the prompt without the mission, format guide and example.

    Args:
        brief: The brief.

    Returns:
        The facts text.
    """
    sections = render_prompt({**brief, "mission": template_mission(brief)}).split("\n\n")
    # Title, template mission, objective, limits, launch; the scoring rule, format guide, example and budget
    # guide are the same in every brief.
    return "\n\n".join(sections[1:5])


def _prose_request(brief: Brief, problems: list[str]) -> dict[str, Any]:
    """Build one Message Batches request for a brief's mission.

    Args:
        brief: The brief.
        problems: Why the previous attempt was refused, if any.

    Returns:
        The request params.
    """
    text = f"Brief facts:\n\n{_facts(brief)}"
    if problems:
        text += "\n\nYour previous mission was refused: " + "; ".join(problems) + ". Write it again."
    return {
        "model": PROSE_MODEL,
        "max_tokens": PROSE_MAX_TOKENS,
        "output_config": {"effort": "low"},
        "system": PROSE_SYSTEM,
        "messages": [{"role": "user", "content": text}],
    }


def _run_batch(client: Any, requests: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Send requests through the Message Batches API and wait for the results.

    Args:
        client: Anthropic client.
        requests: custom_id to request params.

    Returns:
        custom_id to the reply text, for requests that succeeded.
    """
    batch = client.messages.batches.create(
        requests=[{"custom_id": cid, "params": params} for cid, params in requests.items()]
    )
    while client.messages.batches.retrieve(batch.id).processing_status != "ended":
        time.sleep(30)
    replies = {}
    for result in client.messages.batches.results(batch.id):
        if result.result.type != "succeeded":
            continue
        message = result.result.message
        if message.stop_reason == "refusal":
            continue
        replies[result.custom_id] = "".join(b.text for b in message.content if b.type == "text").strip()
    return replies


def prose(folder: Path) -> None:
    """Write each probed brief's mission with the LLM, falling back to the template mission.

    Args:
        folder: Working folder with probed/.

    Raises:
        ImportError: The prose extra (anthropic) is not installed.
    """
    if anthropic is None:
        raise ImportError("Install the prose extra: uv sync --extra prose")
    client = anthropic.Anthropic()
    done = {p.name for p in (folder / "final").glob("*.json")}
    briefs = {
        b["brief_id"]: b
        for b in (load_brief(p) for p in sorted((folder / "probed").glob("*.json")) if p.name not in done)
    }
    problems: dict[str, list[str]] = {bid: [] for bid in briefs}
    accepted: dict[str, str] = {}
    log = (folder / "prose_log.jsonl").open("a", encoding="utf-8")
    for attempt in range(PROSE_ATTEMPTS):
        pending = {bid: _prose_request(briefs[bid], problems[bid]) for bid in briefs if bid not in accepted}
        if not pending:
            break
        replies = _run_batch(client, pending)
        for bid, params in pending.items():
            text = replies.get(bid, "")
            found = mission_problems(briefs[bid], text) if text else ["no reply"]
            log.write(
                json.dumps({"brief_id": bid, "attempt": attempt, "request": params, "reply": text, "problems": found})
                + "\n"
            )
            if found:
                problems[bid] = found
            else:
                accepted[bid] = text
    log.close()
    for bid, brief in briefs.items():
        _finalize(folder, brief, accepted.get(bid, brief["mission"]))
    fallback = len(briefs) - len(accepted)
    print(json.dumps({"stage": "prose", "written": len(briefs), "llm": len(accepted), "template": fallback}))


def _finalize(folder: Path, brief: Brief, mission: str) -> None:
    """Save a brief with its final mission.

    Args:
        folder: Working folder; the brief goes in final/.
        brief: The probed brief.
        mission: The accepted mission.

    Raises:
        ValueError: The brief with this mission breaks the brief format.
    """
    final = {**brief, "mission": mission}
    errors = validate_brief(final)
    if errors:
        raise ValueError(f"{brief['brief_id']}: " + "; ".join(errors))
    _write(folder / "final" / f"{brief['brief_id']}.json", final)


def _prose_history(folder: Path) -> dict[str, list[dict[str, Any]]]:
    """Read the prose log, grouped by brief.

    Args:
        folder: Working folder.

    Returns:
        Brief ID to its logged attempts, oldest first.
    """
    history: dict[str, list[dict[str, Any]]] = {}
    log = folder / "prose_log.jsonl"
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            history.setdefault(entry["brief_id"], []).append(entry)
    return history


def prose_export(folder: Path, batch_size: int) -> list[Path]:
    """Write prose requests for agents that cannot call the API: one file per batch of briefs.

    Each request file holds the writing rules and, per brief, its facts and why an earlier mission was
    refused. An agent answers a request file with a reply file of the same name under prose/replies/,
    mapping each brief ID to its mission text.

    Args:
        folder: Working folder with probed/.
        batch_size: Briefs per request file.

    Returns:
        The request files written.
    """
    done = {p.name for p in (folder / "final").glob("*.json")}
    history = _prose_history(folder)
    pending = [load_brief(p) for p in sorted((folder / "probed").glob("*.json")) if p.name not in done]
    pending = [b for b in pending if len(history.get(b["brief_id"], [])) < PROSE_ATTEMPTS]
    requests = folder / "prose" / "requests"
    for old in requests.glob("*.json"):
        old.unlink()
    written = []
    for number, start in enumerate(range(0, len(pending), batch_size)):
        batch = pending[start : start + batch_size]
        path = requests / f"batch-{number:03d}.json"
        _write(
            path,
            {
                "instructions": PROSE_SYSTEM,
                "reply_file": str(folder / "prose" / "replies" / path.name),
                "reply_format": 'One JSON object mapping each brief_id to its mission text: {"gen-...": "..."}',
                "briefs": [
                    {
                        "brief_id": b["brief_id"],
                        "facts": _facts(b),
                        "refused_before": history.get(b["brief_id"], [{}])[-1].get("problems", []),
                    }
                    for b in batch
                ],
            },
        )
        written.append(path)
    print(json.dumps({"stage": "prose-export", "briefs": len(pending), "files": len(written)}))
    return written


def prose_import(folder: Path, model: str, fallback: bool) -> None:
    """Check the missions agents wrote, keep the accepted ones, and log every attempt.

    Args:
        folder: Working folder with probed/ and prose/replies/.
        model: The model that wrote the replies, for the log.
        fallback: Give every brief still without an accepted mission its template mission.
    """
    briefs = {p.stem: p for p in sorted((folder / "probed").glob("*.json"))}
    done = {p.stem for p in (folder / "final").glob("*.json")}
    history = _prose_history(folder)
    accepted = refused = 0
    with (folder / "prose_log.jsonl").open("a", encoding="utf-8") as log:
        for reply_file in sorted((folder / "prose" / "replies").glob("*.json")):
            replies = json.loads(reply_file.read_text(encoding="utf-8"))
            for bid, text in replies.items():
                if bid not in briefs or bid in done:
                    continue
                brief = load_brief(briefs[bid])
                text = text.strip() if isinstance(text, str) else ""
                found = mission_problems(brief, text) if text else ["no reply"]
                attempt = len(history.get(bid, []))
                log.write(
                    json.dumps({"brief_id": bid, "attempt": attempt, "model": model, "reply": text, "problems": found})
                    + "\n"
                )
                history.setdefault(bid, []).append({"problems": found})
                if found:
                    refused += 1
                else:
                    _finalize(folder, brief, text)
                    done.add(bid)
                    accepted += 1
            reply_file.rename(reply_file.with_suffix(".imported"))
    templated = 0
    if fallback:
        for bid, path in briefs.items():
            if bid not in done:
                brief = load_brief(path)
                _finalize(folder, brief, brief["mission"])
                templated += 1
    print(json.dumps({"stage": "prose-import", "accepted": accepted, "refused": refused, "template": templated}))


def main() -> None:
    """Run one generation stage."""
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    sample_parser = stages.add_parser("sample", help="Draw candidate briefs.")
    sample_parser.add_argument("--n", type=int, required=True)
    sample_parser.add_argument("--seed", type=int, required=True)
    sample_parser.add_argument("--out", type=Path, required=True)
    probe_parser = stages.add_parser("probe", help="Fly probe designs and set reachable targets.")
    probe_parser.add_argument("--dir", type=Path, required=True)
    probe_parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    probe_parser.add_argument("--chunk", type=int, default=20, help="Candidates per process (one JVM start each).")
    probe_parser.add_argument("--openrocket-app", default=os.environ.get("OPENROCKET_APP", DEFAULT_APP))
    prose_parser = stages.add_parser("prose", help="Write each mission with the LLM (Message Batches API).")
    prose_parser.add_argument("--dir", type=Path, required=True)
    prose_parser.add_argument("--no-llm-prose", action="store_true", help="Keep the template missions.")
    export_parser = stages.add_parser("prose-export", help="Write prose request files for agents.")
    export_parser.add_argument("--dir", type=Path, required=True)
    export_parser.add_argument("--batch-size", type=int, default=16)
    import_parser = stages.add_parser("prose-import", help="Check and keep the missions agents wrote.")
    import_parser.add_argument("--dir", type=Path, required=True)
    import_parser.add_argument("--model", default=PROSE_MODEL, help="The model that wrote the replies, for the log.")
    import_parser.add_argument("--fallback", action="store_true", help="Template missions for every brief left.")
    args = parser.parse_args()
    if args.stage == "sample":
        sample(args.n, args.seed, args.out)
    elif args.stage == "probe":
        probe(args.dir, args.workers, args.chunk, args.openrocket_app)
    elif args.stage == "prose-export":
        prose_export(args.dir, args.batch_size)
    elif args.stage == "prose-import":
        prose_import(args.dir, args.model, args.fallback)
    elif args.no_llm_prose:
        for path in sorted((args.dir / "probed").glob("*.json")):
            _write(args.dir / "final" / path.name, load_brief(path))
    else:
        prose(args.dir)


if __name__ == "__main__":
    main()
