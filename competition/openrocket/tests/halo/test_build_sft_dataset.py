"""Check the SFT dataset builder's conversion, grading override, filter and split.

Imports halo_integration, so it runs with tests/halo. A stand-in tokenizer replaces Inkling's; only the datasets
folder test needs the Halo eval venv.
"""

import json
from collections import Counter

import pytest

from halo_integration import build_sft_dataset as builder


class WordTokenizer:
    """Stand in for the Inkling tokenizer: one token per whitespace-separated word, the template as JSON."""

    def encode(self, text, add_special_tokens=False):
        """Split text into words."""
        return text.split()

    def apply_chat_template(self, messages, tools=None, tokenize=False):
        """Render the conversation and tools as JSON text."""
        return json.dumps({"tools": tools, "messages": messages}, indent=1)


def saved_messages():
    """Return messages in the form the Halo runner saves them."""
    return [
        {"role": "user", "content": "design a rocket"},
        {
            "role": "assistant",
            "content": None,
            "thinking": "check the motors first",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "index": 0,
                    "function": {"name": "search_motors", "arguments": '{"impulse_class": "C"}'},
                }
            ],
        },
        {"role": "tool", "content": "C6-5", "name": "search_motors", "tool_call_id": "c1"},
    ]


def write_chunk(folder, episodes, regrades=None):
    """Write a wave1 chunk file with a meta line, and an optional regrade file beside it."""
    wave = folder / "wave1"
    wave.mkdir(parents=True, exist_ok=True)
    lines = [{"type": "meta", "model": "teacher", "tools": [], "rollout": {}}, *episodes]
    path = wave / "chunk-0000.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    if regrades:
        (wave / "chunk-0000.regrade.jsonl").write_text("".join(json.dumps(r) + "\n" for r in regrades))
    return path


def episode(brief_id, quality, status="completed", messages=None):
    """Return a saved episode line."""
    return {
        "type": "episode",
        "id": brief_id,
        "sample_index": 0,
        "reasoning_effort": "high",
        "stats": {"completion_tokens": 10},
        "info": {"competition_result": {"status": status, "quality": quality}},
        "messages": saved_messages() if messages is None else messages,
    }


def test_template_messages_move_reasoning_and_parse_arguments():
    """Reasoning moves to reasoning_content, arguments become objects and null content becomes empty."""
    messages = builder.to_template_messages(saved_messages())
    assistant = messages[1]
    assert assistant["reasoning_content"] == "check the motors first"
    assert "thinking" not in assistant
    assert assistant["content"] == ""
    assert assistant["tool_calls"] == [
        {"id": "c1", "type": "function", "function": {"name": "search_motors", "arguments": {"impulse_class": "C"}}}
    ]
    assert messages[2] == saved_messages()[2]


def test_wire_form_round_trips_the_arguments():
    """Arguments stored as JSON text parse back to the same objects."""
    messages = builder.to_template_messages(saved_messages())
    wire = builder.to_wire_form(messages)
    text = wire[1]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(text, str)
    assert json.loads(text) == messages[1]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(messages[1]["tool_calls"][0]["function"]["arguments"], dict)


def test_regraded_result_replaces_a_failed_grade(tmp_path):
    """A regrade line replaces the saved result of the same episode only."""
    path = write_chunk(
        tmp_path,
        [episode("gen-s2-0001", 0.0, status="worker_error"), episode("gen-s2-0002", 0.7)],
        regrades=[
            {"id": "gen-s2-0001", "sample_index": 0, "competition_result": {"status": "completed", "quality": 0.6}}
        ],
    )
    episodes = {e["id"]: e for e in builder.read_episodes(path)}
    assert (episodes["gen-s2-0001"]["status"], episodes["gen-s2-0001"]["quality"]) == ("completed", 0.6)
    assert (episodes["gen-s2-0002"]["status"], episodes["gen-s2-0002"]["quality"]) == ("completed", 0.7)
    assert episodes["gen-s2-0002"]["wave"] == 1


def test_measure_counts_the_whole_render_and_flags_empty_episodes():
    """n_tokens counts the rendered conversation; an episode without messages is flagged, not counted."""
    tokenizer = WordTokenizer()
    base = {
        "id": "gen-s2-0001",
        "wave": 1,
        "sample_index": 0,
        "quality": 0.7,
        "status": "completed",
        "completion_tokens": 10,
        "reasoning_effort": "high",
    }
    measured = builder.measure({**base, "messages": saved_messages()}, tokenizer, [])
    rendered = tokenizer.apply_chat_template(measured["messages"], tools=[])
    assert measured["n_tokens"] == len(rendered.split())
    assert measured["reasoning_tokens"] == 4
    assert measured["tool_result_tokens"] == 1
    assert measured["turns"] == 1
    assert measured["error"] is None
    empty = builder.measure({**base, "messages": []}, tokenizer, [])
    assert (empty["n_tokens"], empty["error"]) == (None, "no messages")


def test_select_keeps_quality_strictly_above_and_length_at_most_the_cap():
    """The Quality bound is exclusive and the length cap inclusive."""
    rows = [
        {"quality": 0.5, "n_tokens": 10, "error": None},
        {"quality": 0.51, "n_tokens": 100, "error": None},
        {"quality": 0.9, "n_tokens": 101, "error": None},
        {"quality": 0.9, "n_tokens": None, "error": "no messages"},
    ]
    kept, dropped = builder.select(rows, min_quality=0.5, max_tokens=100)
    assert kept == [rows[1]]
    assert dropped == Counter({"quality": 1, "too_long": 1, "no messages": 1})


def test_split_holds_out_whole_briefs_per_family():
    """Every brief lands on one side, each family gives the same number, and the draw repeats for a seed."""
    rows = [
        {"id": f"{family}-{index}", "family": family, "wave": wave}
        for family in ("club", "university")
        for index in range(6)
        for wave in (1, 2)
    ]
    train, val, held_out = builder.split_by_brief(rows, per_family=2, seed=0)
    assert {row["id"] for row in train}.isdisjoint({row["id"] for row in val})
    assert len(train) + len(val) == len(rows)
    assert Counter(brief.split("-")[0] for brief in held_out) == {"club": 2, "university": 2}
    assert builder.split_by_brief(rows, per_family=2, seed=0)[2] == held_out
    with pytest.raises(ValueError, match="fewer than"):
        builder.split_by_brief(rows, per_family=7, seed=0)


def test_split_stats_count_rollouts_briefs_and_tokens():
    """The summary counts rollouts, distinct briefs and tokens."""
    rows = [
        {"id": "a", "family": "club", "n_tokens": 10, "completion_tokens": 4},
        {"id": "a", "family": "club", "n_tokens": 30, "completion_tokens": 6},
        {"id": "b", "family": "university", "n_tokens": 20, "completion_tokens": None},
    ]
    stats = builder.split_stats(rows)
    assert (stats["rollouts"], stats["briefs"], stats["tokens"]) == (3, 2, 60)
    assert stats["assistant_tokens_reported"] == 10
    assert (stats["median_tokens"], stats["max_tokens"]) == (20, 30)
    assert stats["rollouts_per_brief"] == {1: 1, 2: 1}


@pytest.mark.skipif(builder.DatasetDict is None, reason="needs the datasets package (Halo eval venv)")
def test_hf_folder_stores_tools_and_arguments_as_text(tmp_path):
    """The saved folder has train and validation splits, with tools and arguments as JSON text."""
    row = builder.sft_row(
        {
            "id": "gen-s2-0001",
            "wave": 1,
            "sample_index": 0,
            "family": "club",
            "quality": 0.7,
            "status": "completed",
            "n_tokens": 5,
            "completion_tokens": 10,
            "reasoning_effort": "high",
            "messages": builder.to_template_messages(saved_messages()),
        }
    )
    tools = [{"type": "function", "function": {"name": "search_motors", "parameters": {"type": "object"}}}]
    builder.write_hf([row], [row], tools, tmp_path / "hf")
    from datasets import load_from_disk  # noqa: PLC0415  # ty: ignore[import-not-found]

    saved = load_from_disk(str(tmp_path / "hf"))
    assert set(saved) == {"train", "validation"}
    first = saved["train"][0]
    assert json.loads(first["tools"]) == tools
    assert json.loads(first["messages"][1]["tool_calls"][0]["function"]["arguments"]) == {"impulse_class": "C"}
