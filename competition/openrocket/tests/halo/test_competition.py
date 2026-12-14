"""Exercise the competition adapter with Halo's episode lifecycle (needs the Halo runtime and OpenRocket)."""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from halo.environments.episodes.messages import Message  # ty: ignore[import-not-found]
from halo.environments.episodes.reasoning_effort import EpisodeEffort  # ty: ignore[import-not-found]
from halo.environments.registry import build_environment  # ty: ignore[import-not-found]
from halo.environments.rollout_config import RolloutConfig  # ty: ignore[import-not-found]
from halo.environments.rollouts import eval_runner  # ty: ignore[import-not-found]
from halo.environments.rollouts.episode_loop import TurnGeneration  # ty: ignore[import-not-found]

from halo_integration.competition_env import CompetitionEnvironment, register_competition
from halo_integration.dataset_briefs import brief_rows, overfit_rows
from halo_integration.evaluate import _with_saved_reasoning
from openrocket_env.briefs.generate import sample_brief
from openrocket_env.briefs.render import EXAMPLE_DESIGN, render_prompt
from openrocket_env.constants.briefs import TIER1_WITNESS_DIR
from openrocket_env.constants.halo import COMPETITION_ENVIRONMENT_NAME, EPISODE_TOKEN_LIMIT


@pytest.fixture(scope="module")
def env() -> CompetitionEnvironment:
    """Build the environment by its registered name.

    Returns:
        A competition environment.
    """
    register_competition()
    return build_environment(
        COMPETITION_ENVIRONMENT_NAME,
        {"reward_terms": [{"source": "environment"}], "tokenizer_name": "unsloth/gpt-oss-20b-BF16"},
    )


def test_dataset_rows_cover_every_tier1_brief() -> None:
    """Write one test row per brief, with the brief as the private answer."""
    rows = brief_rows()
    assert len(rows) == 25
    assert all(json.loads(row["answer"])["brief_id"] == row["id"] for row in rows)


def test_an_overfit_split_holds_only_its_brief() -> None:
    """Write one named tier 1 brief as the overfit train split, and refuse an unknown name."""
    rows = overfit_rows("koshien-2026-qualifier-b")
    assert [row["id"] for row in rows] == ["koshien-2026-qualifier-b"]
    assert json.loads(rows[0]["answer"])["brief_id"] == "koshien-2026-qualifier-b"
    with pytest.raises(ValueError, match="No tier 1 brief"):
        overfit_rows("no-such-brief")


def test_reset_refuses_a_prompt_that_does_not_match_its_brief(env: CompetitionEnvironment) -> None:
    """Refuse to grade a row whose prompt belongs to another brief."""
    first, second, *_ = brief_rows()
    with pytest.raises(ValueError, match="do not match"):
        env.reset([first["prompt"]], [{"answer": second["answer"]}])


def _play(env: CompetitionEnvironment, row: dict[str, str], script: list[TurnGeneration]) -> tuple[Any, list]:
    """Play one scripted episode through Halo's episode loop and the real MCP transport.

    Args:
        env: The competition environment.
        row: Prompt and private brief.
        script: Generations in engine request order.

    Returns:
        The closed episode and the messages sent with each engine request.
    """
    requests: list[list[dict[str, Any]]] = []
    replies = iter(script)

    async def run() -> Any:
        """Run the episode and release the MCP subprocess on this loop.

        Returns:
            The closed episode.
        """
        rollout = RolloutConfig(max_tokens=EPISODE_TOKEN_LIMIT)
        effort = EpisodeEffort(level=None, thinking_cap=None, max_tokens=rollout.max_tokens)

        async def request(messages: list[dict[str, Any]], turn: RolloutConfig, effort: EpisodeEffort) -> TurnGeneration:
            """Record the request and return the next scripted generation.

            Args:
                messages: The messages sent to the engine.
                turn: The engine settings.
                effort: The episode's generation settings.

            Returns:
                The next scripted generation.
            """
            requests.append(messages)
            return next(replies)

        try:
            return await eval_runner.play_episode(
                env,
                row["prompt"],
                {"answer": row["answer"]},
                effort,
                request,
                rollout,
                log_prefix="scripted competition",
                keep_lost=lambda error: False,
            )
        finally:
            await env.disconnect()

    return asyncio.run(run()), requests


def test_catalog_tool_calls_reach_the_design_server(env: CompetitionEnvironment) -> None:
    """Answer a catalog call mid-episode through the inherited classroom MCP plumbing."""
    row = brief_rows()[0]
    lookup = TurnGeneration(
        text="",
        tokens=20,
        reasoning="Read the format first.",
        tool_calls=[{"id": "rules", "type": "function", "function": {"name": "get_rules", "arguments": "{}"}}],
        finish_reason="tool_calls",
    )
    final = TurnGeneration(text="No design.", tokens=5, reasoning="", tool_calls=[], finish_reason="stop")
    episode, requests = _play(env, row, [lookup, final])
    assert len(requests) == 2
    tool_reply = requests[1][-1]
    assert tool_reply["role"] == "tool"
    assert "envelope" in tool_reply["content"]
    assert episode.trajectory.total_reward == 0.0


def _call(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    """Write one tool call in the wire form an engine returns.

    Args:
        call_id: The call's ID.
        name: The tool's name.
        arguments: The arguments as the model wrote them.

    Returns:
        The call.
    """
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def test_a_call_with_malformed_arguments_is_refused_and_the_episode_goes_on(env: CompetitionEnvironment) -> None:
    """Answer arguments that are not JSON with an error the model can act on, and keep the episode open."""
    row = brief_rows()[0]
    written = '{"design": {"name": "x"]}'
    broken = TurnGeneration(
        text="",
        tokens=20,
        reasoning="Submit.",
        tool_calls=[_call("first", "submit_design", written)],
        finish_reason="tool_calls",
    )
    final = TurnGeneration(text="No design.", tokens=5, reasoning="", tool_calls=[], finish_reason="stop")
    episode, requests = _play(env, row, [broken, final])
    assert len(requests) == 2
    shown, reply = requests[1][-2:]
    assert shown["tool_calls"][0]["function"]["arguments"] in ("{}", {})
    assert reply["role"] == "tool"
    assert "not a JSON object" in reply["content"]
    assert "Send it again" in reply["content"]
    turn = next(message for message in episode.trajectory.messages if message.role == "assistant")
    assert turn.calls_rejected
    assert not turn.truncated
    assert written in turn.call_notes["first"]
    assert episode.trajectory.total_reward == 0.0


def test_a_turn_with_one_malformed_call_runs_none_of_its_calls(env: CompetitionEnvironment) -> None:
    """Refuse a well-formed call that shares a message with a malformed one, so nothing runs half a turn."""
    row = brief_rows()[0]
    mixed = TurnGeneration(
        text="",
        tokens=20,
        reasoning="Look up and submit.",
        tool_calls=[_call("rules", "get_rules", "{}"), _call("design", "submit_design", '{"design": ')],
        finish_reason="tool_calls",
    )
    final = TurnGeneration(text="No design.", tokens=5, reasoning="", tool_calls=[], finish_reason="stop")
    episode, requests = _play(env, row, [mixed, final])
    assert len(requests) == 2
    lookup, submit = requests[1][-2:]
    assert [lookup["role"], submit["role"]] == ["tool", "tool"]
    assert "not run" in lookup["content"]
    assert "envelope" not in lookup["content"]
    assert "not a JSON object" in submit["content"]
    turn = next(message for message in episode.trajectory.messages if message.role == "assistant")
    assert turn.calls_rejected
    assert set(turn.refused_call_ids) == {"rules", "design"}


def test_a_witness_earns_a_safe_reward(env: CompetitionEnvironment) -> None:
    """Grade a saved witness live and give it a reward above the safety line."""
    path = next(iter(sorted(TIER1_WITNESS_DIR.glob("*.json"))), None)
    if path is None:
        pytest.skip("No witness saved yet.")
    witness = json.loads(path.read_text())
    row = next(r for r in brief_rows() if r["id"] == witness["brief_id"])
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    step = env.step(ids, [json.dumps(witness["submission"])])[0]
    assert step.done
    assert step.trajectory.total_reward > 0.3
    env.cleanup(ids)


def test_the_design_server_transport_uses_the_classroom_hook(env: CompetitionEnvironment) -> None:
    """Open the design server's transport through the classroom hook that eval episodes call."""
    assert env._transport_context(None) is not None


def test_saved_trajectories_keep_reasoning_when_asked() -> None:
    """Write a turn's reasoning into the results file only after --save_reasoning."""
    message = Message(role="assistant", content="", thinking="aim 5% high for wind")
    before = eval_runner._SERIALIZED_TURN_FIELDS
    try:
        _with_saved_reasoning()
        assert eval_runner._serialized_message(message)["thinking"] == "aim 5% high for wind"
        assert "thinking" not in message.to_dict()
    finally:
        eval_runner._SERIALIZED_TURN_FIELDS = before


def test_tools_find_a_generated_brief_in_an_extra_dir(env: CompetitionEnvironment, tmp_path: Path) -> None:
    """Serve validate_design for a generated brief when the env names its folder in extra_brief_dirs."""
    brief = sample_brief(1, 0)
    (tmp_path / f"{brief['brief_id']}.json").write_text(json.dumps(brief), encoding="utf-8")
    # The env fixture has registered the environment type; build a second one with the extra folder.
    generated_env = build_environment(
        COMPETITION_ENVIRONMENT_NAME,
        {
            "reward_terms": [{"source": "environment"}],
            "tokenizer_name": "unsloth/gpt-oss-20b-BF16",
            "extra_brief_dirs": [str(tmp_path)],
        },
    )
    row = {"id": brief["brief_id"], "prompt": render_prompt(brief), "answer": json.dumps(brief)}
    arguments = json.dumps({"design": json.loads(EXAMPLE_DESIGN), "brief_id": brief["brief_id"]})
    check = TurnGeneration(
        text="",
        tokens=20,
        reasoning="",
        tool_calls=[_call("v", "validate_design", arguments)],
        finish_reason="tool_calls",
    )
    final = TurnGeneration(text="No design.", tokens=5, reasoning="", tool_calls=[], finish_reason="stop")
    _, requests = _play(generated_env, row, [check, final])
    reply = requests[1][-1]["content"]
    assert "Unknown brief" not in reply
    assert '"status"' in reply
