"""Print a teacher-rollout run's metrics as Markdown: generation funnel, coverage, outcomes, Quality and lengths.

Reads the saved files only. Regraded results (<chunk>.regrade.jsonl) replace failed grades. "Legal and safe" is a
completed flight: Quality is 0 for any illegal or unsafe design, so every Quality threshold also implies it.

Usage: PYTHONPATH=. python evals/halo/train-rollouts/summarize.py --run <run dir> --briefs <final briefs dir>
           [--gen <generation dir>] [--lengths <lengths.jsonl from halo_integration.build_sft_dataset>]
"""

import json
import re
import statistics
import subprocess
import sys
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from halo_integration.build_sft_dataset import read_episodes

THRESHOLDS = (
    ("Quality ≥ 0.3", lambda q: q >= 0.3),
    ("Quality > 0.5", lambda q: q > 0.5),
    ("Quality ≥ 0.85", lambda q: q >= 0.85),
)
LENGTH_CAPS = (32_768, 49_152, 65_536, 73_000, 98_304, 131_072)
LOG_TIME = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")


def pct(part: float, whole: float) -> str:
    """Format a share as a percentage."""
    return f"{100 * part / whole:.1f}%" if whole else "-"


def quantile(values: list[int], q: float) -> int:
    """Return the value at quantile q of a list (nearest rank)."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def table(header: list[str], rows: list[list]) -> str:
    """Render a Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def outcome(episode: dict) -> str:
    """Name an episode's outcome: its grade's status, or why it has none."""
    if episode["status"]:
        return episode["status"]
    error = episode.get("generation_error") or ""
    if "429" in error:
        return "rate limited (HTTP 429), no grade"
    if error:
        return f"API error, no grade ({error.split(':')[0]})"
    return "no submission"


def estimated_spend(run: Path) -> str:
    """Run estimate_spend.py on a run folder and return its dollar figure."""
    script = Path(__file__).with_name("estimate_spend.py")
    return subprocess.run(
        [sys.executable, str(script), str(run)], capture_output=True, text=True, check=True
    ).stdout.strip()


def generation_section(gen: Path) -> str:
    """Summarise the brief generation funnel of a generate_briefs folder."""
    candidates = {
        json.loads(p.read_text())["brief_id"]: json.loads(p.read_text())["family"]
        for p in (gen / "candidates").glob("*.json")
    }
    final = {p.stem for p in (gen / "final").glob("*.json")}
    probed = {p.stem for p in (gen / "probed").glob("*.json")}
    sampled = max(int(brief_id.rsplit("-", 1)[1]) for brief_id in candidates) + 1
    probe_log = [json.loads(line) for line in (gen / "probe_log.jsonl").read_text().splitlines()]
    prose_log = [json.loads(line) for line in (gen / "prose_log.jsonl").read_text().splitlines()]
    results = Counter("probed" if r["result"] == "probed" else r["result"].split(":")[0] for r in probe_log)
    close = Counter(r["result"].split(": ", 1)[1] for r in probe_log if r["result"].startswith("close_to_tier1"))
    done = [r for r in probe_log if r["result"] == "probed"]
    legal = [r["legal_probes"] / r["probes"] for r in done]
    out = ["## Generation", ""]
    out.append(
        table(
            ["Stage", "Briefs", "Dropped"],
            [
                ["Sampled", sampled, "-"],
                ["Candidates", len(candidates), f"{sampled - len(candidates)} too close to a tier 1 brief at sampling"],
                [
                    "Probed",
                    len(probed),
                    f"{results['close_to_tier1']} too close to a tier 1 brief once the probe set the target",
                ],
                ["Final (mission prose)", len(final), len(probed) - len(final)],
            ],
        )
    )
    out += [
        "",
        "Dropped after the probe, by the tier 1 brief they came too close to: "
        + ", ".join(f"`{k}` {n}" for k, n in close.most_common())
        + ".",
        "",
    ]
    families = sorted(set(candidates.values()))
    out.append(
        table(
            ["Family", "Candidates", "Final", "Dropped at probe"],
            [
                [
                    f,
                    sum(v == f for v in candidates.values()),
                    sum(candidates[b] == f for b in final if b in candidates),
                    sum(v == f for b, v in candidates.items() if b not in final),
                ]
                for f in families
            ],
        )
    )
    out += [
        "",
        f"- Probes per brief: {statistics.mean(r['probes'] for r in done):.1f} on average; legal share "
        f"{statistics.mean(legal):.1%} on average, lowest {min(legal):.1%}.",
        f"- Probe compute: {sum(r['seconds'] for r in probe_log) / 3600:.1f} worker-hours.",
        f"- Prose: {dict(Counter(r['model'] for r in prose_log))}; attempts {dict(Counter(r['attempt'] for r in prose_log))}; "
        f"{sum(1 for r in prose_log if r['problems'])} with checker problems.",
        "",
    ]
    return "\n".join(out)


def rollout_section(run: Path, family: dict[str, str]) -> str:
    """Summarise coverage, outcomes, Quality and output tokens of a run folder."""
    paths = sorted(p for p in run.glob("wave*/chunk-*.jsonl") if not p.name.endswith(".regrade.jsonl"))
    episodes = []
    for path in paths:
        errors = {}
        for line in path.read_text().splitlines():
            saved = json.loads(line)
            if saved.get("type") == "episode":
                errors[(saved["id"], saved.get("sample_index", 0))] = saved.get("generation_error")
        for episode in read_episodes(path):
            episode["generation_error"] = errors.get((episode["id"], episode["sample_index"]))
            episode["family"] = family[episode["id"]]
            episodes.append(episode)
    regraded = sum(len(p.read_text().splitlines()) for p in run.glob("wave*/chunk-*.regrade.jsonl"))
    starts = []
    for log in run.glob("wave*/chunk-*.log"):
        with log.open() as f:
            for line in f:
                match = LOG_TIME.search(line)
                if match:
                    starts.append(datetime.fromisoformat(match.group(1)).replace(tzinfo=UTC))
                    break
    ends = [datetime.fromtimestamp(p.stat().st_mtime, UTC) for p in run.glob("wave*/chunk-*.json")]
    per_brief = Counter(e["id"] for e in episodes)
    out = ["## Rollouts", ""]
    out.append(
        f"- {len(episodes)} episodes on {len(per_brief)} briefs, in {len(paths)} chunk runs; regraded locally: {regraded}."
    )
    out.append(
        "- Per wave: "
        + ", ".join(f"wave {w}: {n}" for w, n in sorted(Counter(e["wave"] for e in episodes).items()))
        + "."
    )
    out.append(
        "- Rollouts per brief: "
        + ", ".join(f"{k}: {n} briefs" for k, n in sorted(Counter(per_brief.values()).items()))
        + "."
    )
    if starts and ends:
        out.append(
            f"- Wall clock: first chunk {min(starts):%Y-%m-%d %H:%M} UTC, last result {max(ends):%Y-%m-%d %H:%M} UTC."
        )
    out += [
        "",
        table(
            ["Outcome", "Episodes", "Share"],
            [[name, n, pct(n, len(episodes))] for name, n in Counter(outcome(e) for e in episodes).most_common()],
        ),
        "",
    ]
    rows = []
    for name, keep in THRESHOLDS:
        chosen = [e for e in episodes if keep(e["quality"])]
        rows.append(
            [
                name,
                len(chosen),
                pct(len(chosen), len(episodes)),
                len({e["id"] for e in chosen}),
                pct(len({e["id"] for e in chosen}), len(per_brief)),
            ]
        )
    out += [table(["Threshold", "Episodes", "Share", "Briefs with one", "Share of briefs"], rows), ""]
    by_family = defaultdict(list)
    for e in episodes:
        by_family[e["family"]].append(e)
    out.append(
        table(
            ["Family", "Briefs", "Episodes", "Legal and safe", *[name for name, _ in THRESHOLDS], "Mean Quality"],
            [
                [
                    f,
                    len({e["id"] for e in es}),
                    len(es),
                    pct(sum(e["status"] == "completed" for e in es), len(es)),
                    *[pct(sum(keep(e["quality"]) for e in es), len(es)) for _, keep in THRESHOLDS],
                    f"{statistics.mean(e['quality'] for e in es):.3f}",
                ]
                for f, es in sorted(by_family.items())
            ],
        )
    )
    tokens = [e["completion_tokens"] for e in episodes if e["completion_tokens"]]
    out += [
        "",
        f"- Mean Quality {statistics.mean(e['quality'] for e in episodes):.3f} over all episodes.",
        f"- Output tokens: {sum(tokens) / 1e6:.1f}M in all; per episode mean {statistics.mean(tokens):,.0f}, "
        f"median {quantile(tokens, 0.5):,}, max {max(tokens):,} (episodes that report tokens).",
        f"- Estimated spend: ${estimated_spend(run)} (estimate_spend.py; the provider's bill is the real figure).",
        "",
    ]
    return "\n".join(out)


def length_section(lengths: Path) -> str:
    """Summarise rendered context lengths from build_sft_dataset's lengths.jsonl."""
    rows = [r for r in map(json.loads, lengths.read_text().splitlines()) if r["n_tokens"]]
    sets = [
        ("All", rows),
        *[(name, [r for r in rows if keep(r["quality"])]) for name, keep in THRESHOLDS],
        ("Quality < 0.3", [r for r in rows if r["quality"] < 0.3]),
    ]
    sets += [(f"Status {s}", [r for r in rows if r["status"] == s]) for s in ("completed", "unsafe", "illegal")]
    caps = [f"> {c // 1000}k" if c % 1000 == 0 else f"> {c // 1024}Ki" for c in LENGTH_CAPS]
    out = [
        "## Context lengths",
        "",
        "Whole render per episode (tools, brief, every turn's reasoning), Inkling-2-Mini tokenizer.",
        "",
    ]
    body = []
    for name, chosen in sets:
        n = [r["n_tokens"] for r in chosen]
        body.append(
            [
                name,
                len(n),
                f"{statistics.mean(n) / 1e3:.1f}k",
                f"{quantile(n, 0.5) / 1e3:.1f}k",
                f"{quantile(n, 0.9) / 1e3:.1f}k",
                f"{quantile(n, 0.99) / 1e3:.1f}k",
                f"{max(n) / 1e3:.1f}k",
                *[pct(sum(x > c for x in n), len(n)) for c in LENGTH_CAPS],
                f"{sum(n) / 1e6:.1f}M",
            ]
        )
    out += [table(["Set", "Episodes", "Mean", "Median", "p90", "p99", "Max", *caps, "Tokens"], body), ""]
    good = [r for r in rows if r["quality"] >= 0.3]
    total = sum(r["n_tokens"] for r in good)
    reasoning = sum(r["reasoning_tokens"] for r in good)
    tool = sum(r["tool_result_tokens"] for r in good)
    turns = [r["turns"] for r in good]
    out.append(
        f"- Quality ≥ 0.3 renders: reasoning {reasoning / total:.0%}, tool results {tool / total:.0%}, the rest "
        f"(brief, tool schema, answers, tool calls, template) {1 - (reasoning + tool) / total:.0%}. Turns: median "
        f"{quantile(turns, 0.5)}, p90 {quantile(turns, 0.9)}, max {max(turns)}."
    )
    buckets = ((0, 32_768), (32_768, 49_152), (49_152, 65_536), (65_536, 98_304), (98_304, 10**9))
    parts = []
    for low, high in buckets:
        chosen = [r for r in rows if low < r["n_tokens"] <= high]
        label = f"{low // 1024}-{high // 1024}Ki" if high < 10**9 else f"over {low // 1024}Ki"
        parts.append(f"{label}: {pct(sum(r['quality'] >= 0.3 for r in chosen), len(chosen))} of {len(chosen)}")
    out += ["- Share with Quality ≥ 0.3 by length: " + "; ".join(parts) + ".", ""]
    return "\n".join(out)


def main() -> None:
    """Print the sections the given folders support."""
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--briefs", type=Path, required=True)
    parser.add_argument("--gen", type=Path)
    parser.add_argument("--lengths", type=Path)
    args = parser.parse_args()
    family = {
        json.loads(p.read_text())["brief_id"]: json.loads(p.read_text())["family"] for p in args.briefs.glob("*.json")
    }
    if args.gen:
        print(generation_section(args.gen))
    print(rollout_section(args.run, family))
    if args.lengths:
        print(length_section(args.lengths))


if __name__ == "__main__":
    main()
