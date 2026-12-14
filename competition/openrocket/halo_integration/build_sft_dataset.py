"""Build an SFT dataset from saved teacher rollouts: one row per episode, as Inkling's chat template takes it.

    python -m halo_integration.build_sft_dataset \
        --run runs/gen-v2-train2k/inkling-small-high --briefs runs/gen-v2-train2k/final \
        --out runs/gen-v2-train2k/sft/q05-ctx73k --hf-out runs/gen-v2-train2k/sft/q05-ctx73k-hf

Run it in the Halo eval venv (evals/halo/setup.sh), which has datasets and transformers. The run folder is what
evals/halo/train-rollouts/run.sh writes: wave<k>/chunk-NNNN.jsonl trajectories, with an optional
chunk-NNNN.regrade.jsonl beside a chunk whose Baseten grading failed. A regraded result replaces the saved one.

Every episode with messages is rendered with the student's template, tools included and every turn's reasoning
kept, and counted. A row is kept when its Quality is above --min-quality and its count is at most --max-tokens.
Validation holds out whole briefs, the same number per family.

Writes to --out:
- lengths.jsonl: every rendered episode's token counts, status and Quality, kept or not.
- train.jsonl, val.jsonl: the kept rows, with tool-call arguments as objects and the tools as a list.
- manifest.json: the filter, the split's brief IDs, the counts and how many rows each filter dropped.

--hf-out also writes a datasets.save_to_disk folder with train and validation splits, the form Halo's SFT loader
reads. There the tools and every tool call's arguments are JSON text: Arrow would merge the different tools'
parameter objects into one struct and pad the missing keys with nulls, which would change the render. Halo parses
the text back into objects before the template renders it.
"""

from __future__ import annotations

import json
import random
from argparse import ArgumentParser
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from multiprocessing import Pool
from pathlib import Path
from typing import Any

from openrocket_env.constants.sft import (
    SFT_MAX_TOKENS,
    SFT_MIN_QUALITY,
    SFT_SPLIT_SEED,
    SFT_TOKENIZER,
    SFT_TOKENIZER_REVISION,
    SFT_VAL_BRIEFS_PER_FAMILY,
)

try:
    from datasets import Dataset, DatasetDict  # ty: ignore[import-not-found]
    from transformers import AutoTokenizer  # ty: ignore[import-not-found]
except ImportError:
    Dataset = DatasetDict = AutoTokenizer = None

_worker: dict[str, Any] = {}


def to_template_messages(messages: list[dict]) -> list[dict]:
    """Map saved messages to the fields Inkling's template reads.

    Args:
        messages: Messages as the Halo runner saves them: reasoning under `thinking`, tool-call arguments as JSON text.

    Returns:
        A copy with reasoning under `reasoning_content`, tool-call arguments as objects, and no null content.

    Raises:
        json.JSONDecodeError: A tool call's arguments are not valid JSON.
    """
    out = []
    for message in messages:
        message = dict(message)
        thinking = message.pop("thinking", None)
        if thinking:
            message["reasoning_content"] = thinking
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                arguments = call["function"].get("arguments") or "{}"
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                function = {"name": call["function"]["name"], "arguments": arguments}
                calls.append({"id": call.get("id"), "type": "function", "function": function})
            message["tool_calls"] = calls
        if message.get("content") is None:
            message["content"] = ""
        out.append(message)
    return out


def to_wire_form(messages: list[dict]) -> list[dict]:
    """Return messages with every tool call's arguments as JSON text, the form Arrow stores without padding.

    Args:
        messages: Messages from to_template_messages.

    Returns:
        A copy whose tool-call arguments are JSON strings.
    """
    out = []
    for message in messages:
        if message.get("tool_calls"):
            calls = [
                {**call, "function": {**call["function"], "arguments": json.dumps(call["function"]["arguments"])}}
                for call in message["tool_calls"]
            ]
            message = {**message, "tool_calls": calls}
        out.append(message)
    return out


def read_episodes(path: Path) -> list[dict]:
    """Read one chunk's episodes, with the regraded result in place of a failed grade.

    Args:
        path: A wave<k>/chunk-NNNN.jsonl trajectory file.

    Returns:
        One dict per episode: id, wave, sample_index, status, quality, completion_tokens, reasoning_effort and the
        saved messages.
    """
    regraded = {}
    regrade_path = path.with_name(path.stem + ".regrade.jsonl")
    if regrade_path.exists():
        for line in regrade_path.read_text().splitlines():
            record = json.loads(line)
            regraded[(record["id"], record["sample_index"])] = record["competition_result"]
    wave = int(path.parent.name.removeprefix("wave"))
    episodes = []
    for line in path.read_text().splitlines():
        saved = json.loads(line)
        if saved.get("type") != "episode":
            continue
        key = (saved["id"], saved.get("sample_index", 0))
        result = regraded.get(key) or (saved.get("info") or {}).get("competition_result") or {}
        episodes.append(
            {
                "id": key[0],
                "wave": wave,
                "sample_index": key[1],
                "status": result.get("status"),
                "quality": result.get("quality") or 0.0,
                "completion_tokens": (saved.get("stats") or {}).get("completion_tokens"),
                "reasoning_effort": saved.get("reasoning_effort"),
                "messages": saved.get("messages") or [],
            }
        )
    return episodes


def measure(episode: dict, tokenizer: Any, tools: list[dict]) -> dict:
    """Render one episode with the student's template and count its tokens.

    Args:
        episode: An episode from read_episodes.
        tokenizer: A tokenizer with the Inkling chat template.
        tools: Tool schemas the episode ran with.

    Returns:
        The episode with template messages and counts: n_tokens for the whole render, reasoning_tokens,
        tool_result_tokens and turns (assistant messages). n_tokens is None for an episode with no messages or with
        arguments that are not JSON; error then says which.
    """
    measured = {**episode, "n_tokens": None, "reasoning_tokens": None, "tool_result_tokens": None, "turns": None}
    if not episode["messages"]:
        return {**measured, "error": "no messages"}
    try:
        messages = to_template_messages(episode["messages"])
    except json.JSONDecodeError:
        return {**measured, "error": "tool arguments are not JSON"}

    def count(text: str) -> int:
        """Count a string's tokens without special tokens."""
        return len(tokenizer.encode(text, add_special_tokens=False)) if text else 0

    rendered = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False)
    return {
        **measured,
        "messages": messages,
        "error": None,
        "n_tokens": count(rendered),
        "reasoning_tokens": sum(count(m.get("reasoning_content", "")) for m in messages if m["role"] == "assistant"),
        "tool_result_tokens": sum(count(m["content"]) for m in messages if m["role"] == "tool"),
        "turns": sum(1 for m in messages if m["role"] == "assistant"),
    }


def select(rows: Iterable[dict], min_quality: float, max_tokens: int) -> tuple[list[dict], Counter]:
    """Keep the rows above the Quality threshold whose render fits the token cap.

    Args:
        rows: Measured episodes.
        min_quality: Keep Quality strictly above this.
        max_tokens: Keep a render of at most this many tokens.

    Returns:
        The kept rows and a count of the dropped ones by reason.
    """
    kept, dropped = [], Counter()
    for row in rows:
        if row["error"]:
            dropped[row["error"]] += 1
        elif row["quality"] <= min_quality:
            dropped["quality"] += 1
        elif row["n_tokens"] > max_tokens:
            dropped["too_long"] += 1
        else:
            kept.append(row)
    return kept, dropped


def split_by_brief(rows: list[dict], per_family: int, seed: int) -> tuple[list[dict], list[dict], list[str]]:
    """Hold out whole briefs for validation, the same number from each family.

    Args:
        rows: Kept rows, each with id and family.
        per_family: Briefs per family to hold out.
        seed: Seed for the draw.

    Returns:
        The train rows, the validation rows and the sorted held-out brief IDs.

    Raises:
        ValueError: A family has fewer briefs than per_family.
    """
    briefs = defaultdict(set)
    for row in rows:
        briefs[row["family"]].add(row["id"])
    rng = random.Random(seed)
    held_out = set()
    for family in sorted(briefs):
        if len(briefs[family]) < per_family:
            raise ValueError(f"family {family} has {len(briefs[family])} briefs, fewer than {per_family}")
        held_out.update(rng.sample(sorted(briefs[family]), per_family))
    train = [row for row in rows if row["id"] not in held_out]
    val = [row for row in rows if row["id"] in held_out]
    return train, val, sorted(held_out)


def split_stats(rows: list[dict]) -> dict:
    """Summarise one split.

    Args:
        rows: The split's rows.

    Returns:
        Counts of rollouts, briefs and tokens, the length spread, and the mix by family and by rollouts per brief.
    """
    lengths = sorted(row["n_tokens"] for row in rows)
    return {
        "rollouts": len(rows),
        "briefs": len({row["id"] for row in rows}),
        "tokens": sum(lengths),
        "assistant_tokens_reported": sum(row["completion_tokens"] or 0 for row in rows),
        "mean_tokens": round(sum(lengths) / len(lengths)) if lengths else 0,
        "median_tokens": lengths[len(lengths) // 2] if lengths else 0,
        "max_tokens": lengths[-1] if lengths else 0,
        "by_family": dict(sorted(Counter(row["family"] for row in rows).items())),
        "rollouts_per_brief": dict(sorted(Counter(Counter(row["id"] for row in rows).values()).items())),
    }


def sft_row(row: dict) -> dict:
    """Return the fields a training row carries, without the counts only lengths.jsonl needs.

    Args:
        row: A kept, measured episode.

    Returns:
        The training row, messages in template form.
    """
    keys = ("id", "wave", "sample_index", "family", "quality", "status", "n_tokens", "completion_tokens")
    return {**{key: row[key] for key in keys}, "reasoning_effort": row["reasoning_effort"], "messages": row["messages"]}


def write_hf(train: list[dict], val: list[dict], tools: list[dict], path: Path) -> None:
    """Write the splits as a datasets folder with train and validation, tools and arguments as JSON text.

    Args:
        train: Training rows from sft_row.
        val: Validation rows from sft_row.
        tools: Tool schemas the rollouts ran with.
        path: Output folder.

    Raises:
        RuntimeError: datasets is not installed.
    """
    dataset, dataset_dict = Dataset, DatasetDict
    if dataset is None or dataset_dict is None:
        raise RuntimeError("--hf-out needs the datasets package; run in the Halo eval venv (evals/halo/setup.sh)")
    tools_text = json.dumps(tools)
    splits = {
        name: dataset.from_list(
            [{**row, "messages": to_wire_form(row["messages"]), "tools": tools_text} for row in rows]
        )
        for name, rows in (("train", train), ("validation", val))
    }
    dataset_dict(splits).save_to_disk(str(path))


def _start_worker(tools: list[dict], tokenizer_name: str, revision: str) -> None:
    """Load the tokenizer once in each worker process.

    Args:
        tools: Tool schemas the rollouts ran with.
        tokenizer_name: Hugging Face model whose tokenizer and template render the rows.
        revision: Model revision.

    Raises:
        RuntimeError: transformers is not installed.
    """
    if AutoTokenizer is None:
        raise RuntimeError("measuring needs the transformers package; run in the Halo eval venv (evals/halo/setup.sh)")
    _worker["tokenizer"] = AutoTokenizer.from_pretrained(tokenizer_name, revision=revision)
    _worker["tools"] = tools


def _measure_chunk(path: Path) -> list[dict]:
    """Measure every episode in one chunk file, in a worker.

    Args:
        path: A wave<k>/chunk-NNNN.jsonl trajectory file.

    Returns:
        The measured episodes.
    """
    return [measure(episode, _worker["tokenizer"], _worker["tools"]) for episode in read_episodes(path)]


def measure_run(run: Path, tools: list[dict], workers: int, tokenizer_name: str, revision: str) -> list[dict]:
    """Measure every episode of a run folder in parallel.

    Args:
        run: Run folder with wave<k>/chunk-NNNN.jsonl files.
        tools: Tool schemas the rollouts ran with.
        workers: Worker processes.
        tokenizer_name: Hugging Face model whose tokenizer renders the rows.
        revision: Model revision.

    Returns:
        Every measured episode, sorted by brief and wave.

    Raises:
        RuntimeError: transformers is not installed.
    """
    if AutoTokenizer is None:
        raise RuntimeError("measuring needs the transformers package; run in the Halo eval venv (evals/halo/setup.sh)")
    paths = sorted(path for path in run.glob("wave*/chunk-*.jsonl") if not path.name.endswith(".regrade.jsonl"))
    rows = []
    with Pool(workers, initializer=_start_worker, initargs=(tools, tokenizer_name, revision)) as pool:
        for chunk in pool.imap(_measure_chunk, paths):
            rows.extend(chunk)
    return sorted(rows, key=lambda row: (row["id"], row["wave"], row["sample_index"]))


def write_jsonl(path: Path, rows: Iterable[dict], extra: Callable[[dict], dict] | None = None) -> None:
    """Write rows as JSON lines.

    Args:
        path: Output file.
        rows: Rows to write.
        extra: Optional function returning the dict to write for a row.
    """
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(extra(row) if extra else row) + "\n")


def main() -> None:
    """Measure a run's episodes, filter and split them, and write the dataset."""
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="rollout folder from evals/halo/train-rollouts/run.sh")
    parser.add_argument("--briefs", type=Path, required=True, help="folder of the briefs the rollouts ran on")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hf-out", type=Path, help="also write a datasets folder with train and validation splits")
    parser.add_argument("--min-quality", type=float, default=SFT_MIN_QUALITY, help="keep Quality strictly above this")
    parser.add_argument(
        "--max-tokens", type=int, default=SFT_MAX_TOKENS, help="keep renders of at most this many tokens"
    )
    parser.add_argument("--val-per-family", type=int, default=SFT_VAL_BRIEFS_PER_FAMILY)
    parser.add_argument("--seed", type=int, default=SFT_SPLIT_SEED)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tokenizer", default=SFT_TOKENIZER)
    parser.add_argument("--tokenizer-revision", default=SFT_TOKENIZER_REVISION)
    args = parser.parse_args()

    first = next(
        path for path in sorted(args.run.glob("wave*/chunk-*.jsonl")) if not path.name.endswith(".regrade.jsonl")
    )
    meta = json.loads(first.read_text().splitlines()[0])
    tools = meta["tools"]
    family = {}
    for path in args.briefs.glob("*.json"):
        brief = json.loads(path.read_text())
        family[brief["brief_id"]] = brief["family"]

    rows = [
        {**row, "family": family[row["id"]]}
        for row in measure_run(args.run, tools, args.workers, args.tokenizer, args.tokenizer_revision)
    ]
    kept, dropped = select(rows, args.min_quality, args.max_tokens)
    train, val, held_out = split_by_brief(kept, args.val_per_family, args.seed)

    args.out.mkdir(parents=True, exist_ok=True)
    count_keys = (
        "id",
        "wave",
        "sample_index",
        "family",
        "status",
        "quality",
        "n_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "tool_result_tokens",
        "turns",
        "error",
    )
    write_jsonl(args.out / "lengths.jsonl", rows, lambda row: {key: row[key] for key in count_keys})
    write_jsonl(args.out / "train.jsonl", train, lambda row: {**sft_row(row), "tools": tools})
    write_jsonl(args.out / "val.jsonl", val, lambda row: {**sft_row(row), "tools": tools})
    (args.out / "tools.json").write_text(json.dumps(tools))
    manifest = {
        "teacher": meta["model"],
        "teacher_reasoning_effort": sorted({str(row["reasoning_effort"]) for row in rows}),
        "teacher_sampling": {key: meta["rollout"][key] for key in ("temperature", "top_p", "max_tokens")},
        "tokenizer": f"{args.tokenizer}@{args.tokenizer_revision}",
        "length_counts": "apply_chat_template(messages, tools=tools) with every turn's reasoning, no special tokens added",
        "filter": {"quality_gt": args.min_quality, "rendered_tokens_le": args.max_tokens},
        "episodes": len(rows),
        "dropped": dict(sorted(dropped.items())),
        "val_split": {"seed": args.seed, "briefs_per_family": args.val_per_family, "brief_ids": held_out},
        "train": split_stats(train),
        "val": split_stats(val),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    if args.hf_out:
        write_hf([sft_row(row) for row in train], [sft_row(row) for row in val], tools, args.hf_out)
        (args.hf_out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({key: manifest[key] for key in ("episodes", "dropped", "train", "val")}, indent=1))


if __name__ == "__main__":
    main()
