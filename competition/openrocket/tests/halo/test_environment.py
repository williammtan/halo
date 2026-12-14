"""Exercise the classroom adapter with Halo's real episode lifecycle."""

import asyncio
import json
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from halo.environments.episodes.reasoning_effort import EpisodeEffort  # ty: ignore[import-not-found]
from halo.environments.registry import build_environment  # ty: ignore[import-not-found]
from halo.environments.rollout_config import RolloutConfig  # ty: ignore[import-not-found]
from halo.environments.rollouts import eval_runner, ray_actors  # ty: ignore[import-not-found]
from halo.environments.rollouts.episode_loop import TurnGeneration  # ty: ignore[import-not-found]

from halo_integration import environment as classroom_adapter
from halo_integration import token_budget
from halo_integration.dataset import finals_rows, preset_rows, task_rows
from halo_integration.egg_tasks import egg_task_specifications
from halo_integration.environment import ClassroomEnvironment, register_classroom
from halo_integration.token_budget import ACTIVE_BUDGET, TranscriptBudget, play_budgeted_episode
from openrocket_env.constants.editor_controls import (
    ADD_EDITOR_PART,
    EDITOR_CONTROL_PRESET_TYPES,
    OPTIONAL_EDITOR_PRESET_TYPES,
)
from openrocket_env.constants.egg_payload import EGG_PAYLOAD_BODY_PRESET_ID, EGG_PAYLOAD_KIT, FIXED_EGG_PAYLOAD_KIT
from openrocket_env.constants.halo import ENVIRONMENT_NAME, EPISODE_TOKEN_LIMIT, FINALS_PROMPTS
from openrocket_env.constants.kit import APPROVED_CONFIGURATIONS
from openrocket_env.constants.native_presets import NATIVE_PRESET_PARTS
from openrocket_env.constants.prompts import FIXED_EGG_PROMPT_BACKGROUND
from openrocket_env.flight_table import load_flight_table
from openrocket_env.prompts import format_prompt
from openrocket_env.tasks import parse_task

PILOT_TEST_TARGETS_CM = range(5065, 5066)


class ScriptTokenizer:
    """Use a simple reversible byte count to test the boundary without a model."""

    @staticmethod
    def apply_chat_template(
        messages: list[dict[str, Any]], tools: list[dict[str, Any]], add_generation_prompt: bool, **kwargs: Any
    ) -> str:
        """Render deterministic messages with a byte of generation framing.

        Args:
            messages: Messages in the current scripted request.
            tools: Catalog tool declarations.
            add_generation_prompt: Include the assistant framing.
            **kwargs: Remaining tokenizer options.

        Returns:
            The rendered scripted chat.
        """
        return json.dumps({"messages": messages, "tools": tools}, separators=(",", ":")) + (
            "\x01" if add_generation_prompt else ""
        )

    @staticmethod
    def encode(text: str, **kwargs: Any) -> bytes:
        """Encode each UTF-8 byte as one test token.

        Args:
            text: Rendered message text.
            **kwargs: Remaining tokenizer options.

        Returns:
            One byte for each test token.
        """
        return text.encode()


@pytest.fixture(scope="module")
def env() -> ClassroomEnvironment:
    """Build the environment by its recipe name and substitute a test tokenizer.

    Returns:
        The registered environment with a deterministic test tokenizer.
    """
    register_classroom()
    built = build_environment(ENVIRONMENT_NAME, {"reward_terms": [{"source": "environment"}]})
    built.__dict__["classroom_tokenizer"] = ScriptTokenizer()
    return built


@pytest.fixture(scope="module")
def interactive_env(env: ClassroomEnvironment) -> ClassroomEnvironment:
    """Build the opt-in adapter with the same scripted tokenizer.

    Args:
        env: The fixture that registers the classroom environment.

    Returns:
        An interactive adapter built through the Halo registry.
    """
    built = build_environment(ENVIRONMENT_NAME, {"interactive": True, "reward_terms": [{"source": "environment"}]})
    built.__dict__["classroom_tokenizer"] = ScriptTokenizer()
    return built


def _generation(text: str, tokens: int = 40) -> TurnGeneration:
    """Record the engine tokens for a scripted final response.

    Args:
        text: Scripted model output.
        tokens: Token usage reported by the scripted engine.

    Returns:
        The final generation.
    """
    return TurnGeneration(text=text, tokens=tokens, reasoning="", tool_calls=[], finish_reason="stop")


def _tool_generation(tokens: int = 20) -> TurnGeneration:
    """Record a native tool call for a saved preset.

    Args:
        tokens: Token usage reported by the scripted engine.

    Returns:
        A generation that requests a catalog lookup.
    """
    return TurnGeneration(
        text="",
        tokens=tokens,
        reasoning="A lookup is useful.",
        tool_calls=[
            {
                "id": "lookup",
                "type": "function",
                "function": {
                    "name": "get_properties",
                    "arguments": '{"component":"body_tube","variant_id":"preset-0001"}',
                },
            }
        ],
        finish_reason="tool_calls",
    )


def _play(
    env: ClassroomEnvironment,
    row: dict[str, str],
    script: Iterator[TurnGeneration | Callable[[int], TurnGeneration]],
) -> tuple[Any, list[tuple[list[dict[str, Any]], int]]]:
    """Play one scripted episode through the shared driver and real MCP transport.

    Args:
        env: Registered classroom environment under test.
        row: Prompt and private task data.
        script: Generations in engine request order.

    Returns:
        The closed episode and the captured engine requests.
    """
    requests = []

    async def run() -> Any:
        """Run the episode and release the MCP subprocess on this loop.

        Returns:
            The closed episode.
        """
        rollout = RolloutConfig(max_tokens=EPISODE_TOKEN_LIMIT)
        effort = EpisodeEffort(level=None, thinking_cap=None, max_tokens=rollout.max_tokens)

        async def request(messages: list[dict[str, Any]], turn: RolloutConfig, effort: EpisodeEffort) -> TurnGeneration:
            """Receive the actual inputs and supply the next scripted response.

            Args:
                messages: The messages sent to the engine.
                turn: The engine settings, including its private token limit.
                effort: The episode's generation settings.

            Returns:
                The next scripted response.
            """
            requests.append((messages, turn.max_tokens))
            result = next(script)
            return result(turn.max_tokens) if callable(result) else result

        try:
            return await eval_runner.play_episode(
                env,
                row["prompt"],
                {"answer": row["answer"]},
                effort,
                request,
                rollout,
                log_prefix="scripted classroom",
                keep_lost=lambda error: False,
            )
        finally:
            await env.disconnect()

    return asyncio.run(run()), requests


def test_budget_resets_to_the_reported_prompt_count() -> None:
    """Replace the local transcript estimate with the provider's prompt count after each response."""
    budget = TranscriptBudget(ScriptTokenizer(), {}, limit=10_000)
    prompt = [{"role": "user", "content": "design a rocket"}]
    budget.start(prompt, None)
    budget.report_prompt(900)
    budget.receive(_generation("", tokens=50), budget.remaining)
    assert (budget.used, budget.prompt_size, budget.exact) == (950, 900, True)

    prefix = [*prompt, {"role": "assistant", "content": ""}]
    reply = [{"role": "tool", "content": "ok"}]
    added = budget._count([*prefix, *reply], generate=True) - budget._count(prefix, generate=False)
    assert budget.accept_observations(prefix, reply)
    assert budget.used == budget.prompt_size == 950 + added

    budget.receive(_generation("", tokens=10), budget.remaining)
    assert (budget.used, budget.exact) == (950 + added + 10, False)


@pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": 0}, {"prompt_tokens": True}, {"prompt_tokens": "9"}])
def test_budget_keeps_the_local_count_without_usable_prompt_usage(usage: dict[str, Any] | None) -> None:
    """Fall back to the local count when the response gives no valid prompt usage.

    Args:
        usage: The response's usage block.
    """
    budget = TranscriptBudget(ScriptTokenizer(), {}, limit=10_000)
    budget.start([{"role": "user", "content": "design a rocket"}], None)
    start = budget.used
    budget.report_prompt((usage or {}).get("prompt_tokens"))
    budget.receive(_generation("", tokens=50), budget.remaining)
    assert (budget.used, budget.exact) == (start + 50, False)


def test_eval_completions_report_prompt_usage_to_the_active_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass a parsed eval completion's prompt usage to the budget of the episode that sent it.

    Args:
        monkeypatch: Fixture for replacing Halo's response parser.
    """
    parsed = _generation("done")
    monkeypatch.setattr(token_budget, "_parse_chat_completion", lambda data, config: parsed)
    token_budget.install_budgeted_driver()
    budget = TranscriptBudget(ScriptTokenizer(), {})
    token = ACTIVE_BUDGET.set(budget)
    try:
        assert eval_runner.turn_from_chat_completion({"usage": {"prompt_tokens": 1234}}, None) is parsed
    finally:
        ACTIVE_BUDGET.reset(token)
    assert budget.reported_prompt == 1234


def test_grpo_group_receives_only_terminal_rewards(
    env: ClassroomEnvironment, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the same terminal scores after lookup from a different directory.

    Args:
        env: Registered classroom environment under test.
        tmp_path: A working directory that does not contain the package.
        monkeypatch: The fixture that changes the working directory.
    """
    monkeypatch.chdir(tmp_path)
    row = next(task_rows(PILOT_TEST_TARGETS_CM))
    assert ray_actors.play_episode is eval_runner.play_episode is play_budgeted_episode
    rewards = []
    for parts in APPROVED_CONFIGURATIONS:
        final = _generation(json.dumps({"parts": parts}))
        episode, requests = _play(env, row, iter([_tool_generation(), final]))
        rewards.append(episode.trajectory.total_reward)
        initial, followup = requests
        assert initial[0] == [{"role": "user", "content": row["prompt"]}]
        assert [message["role"] for message in followup[0]] == ["user", "assistant", "tool"]
        assert "preset-0001" in followup[0][-1]["content"]
        assert "65536" not in str(followup[0])
        assert "remaining_tokens" not in str(followup[0])
        assert 0 < initial[1] - followup[1] < initial[1]
        assert not episode.trajectory.truncated
    assert rewards == pytest.approx([0.712342, 0.166041, 0.792909], abs=1e-6)


@pytest.mark.parametrize(
    "submission", ["no choice", "", '{"parts":', json.dumps({"parts": APPROVED_CONFIGURATIONS[1]})]
)
def test_invalid_output_earns_zero(env: ClassroomEnvironment, submission: str) -> None:
    """End an invalid or task-ineligible response with zero reward.

    Args:
        env: Registered classroom environment under test.
        submission: Sample invalid or ineligible model output.
    """
    row = list(task_rows(PILOT_TEST_TARGETS_CM))[1]
    played, requests = _play(env, row, iter([_generation(submission)]))
    assert len(requests) == 1
    assert played.trajectory.done
    assert played.trajectory.total_reward == 0.0


def test_spending_the_remaining_budget_on_lookup_earns_zero(env: ClassroomEnvironment) -> None:
    """Stop before sending an over-budget tool reply or asking for more tokens.

    Args:
        env: Registered classroom environment under test.
    """
    row = next(task_rows(PILOT_TEST_TARGETS_CM))
    played, requests = _play(env, row, iter([lambda remaining: _tool_generation(remaining - 1)]))
    assert len(requests) == 1
    trajectory = played.trajectory
    assert trajectory.done
    assert trajectory.truncated
    assert trajectory.total_reward == 0.0
    assert [message.role for message in trajectory.messages] == ["user", "assistant"]


def test_final_submission_at_token_limit_is_scored(env: ClassroomEnvironment) -> None:
    """Count a complete JSON that uses the final allowed token.

    Args:
        env: Registered classroom environment under test.
    """
    row = next(task_rows(PILOT_TEST_TARGETS_CM))
    answer = json.dumps({"parts": APPROVED_CONFIGURATIONS[0]})
    played, requests = _play(
        env,
        row,
        iter([_tool_generation(), lambda remaining: replace(_generation(answer, remaining), finish_reason="length")]),
    )
    assert len(requests) == 2
    assert played.trajectory.total_reward == pytest.approx(0.712342, abs=1e-6)


def test_dataset_has_disjoint_valid_tasks() -> None:
    """Hold out distinct finals tasks inside the range of pilot training targets."""
    training_rows = list(preset_rows())
    finals = list(finals_rows())
    train = [json.loads(row["answer"]) for row in training_rows]
    test = [json.loads(row["answer"]) for row in finals]
    assert len(train) == 162
    assert len(test) == 100
    ids = [task["task_id"] for task in train + test]
    assert len(ids) == len(set(ids))
    train_targets = {task["target_peak_altitude_m"] for task in train}
    test_targets = {task["target_peak_altitude_m"] for task in test}
    assert train_targets.isdisjoint(test_targets)
    assert min(train_targets) < min(test_targets) <= max(test_targets) < max(train_targets)
    for split in (train, test):
        for slot, available in NATIVE_PRESET_PARTS.items():
            assert {part for task in split for part in task["allowed_parts"][slot]} == set(available)
            assert all(task["allowed_parts"][slot] == sorted(task["allowed_parts"][slot]) for task in split)
    assert all(task["kit"] == FIXED_EGG_PAYLOAD_KIT for task in train + test)
    assert all(set(task["allowed_parts"]) == set(NATIVE_PRESET_PARTS) for task in train + test)
    prefixes = set()
    evaluator_terms = ("openrocket", "simulat", "reward", "white circle", "american rocketry challenge")
    for row, task in zip(training_rows + finals, train + test, strict=True):
        prefix, boundary, task_text = row["prompt"].partition("\n\nTask brief\n")
        assert boundary
        prefixes.add(prefix)
        prompt_text = row["prompt"].casefold()
        assert all(term not in prompt_text for term in evaluator_terms)
        assert prefix.startswith(FIXED_EGG_PROMPT_BACKGROUND)
        assert "Estes D12-3" in prefix
        assert "0.12 kg and stays in the middle slot" in prefix
        assert "Required slot parents\nnose_cone | stage\nparachute | body_tube\nlaunch_lug | body_tube" in prefix
        assert "payload position ID" not in prefix
        assert all(f"\n{control} | " in prefix for control in OPTIONAL_EDITOR_PRESET_TYPES)
        assert json.loads(prefix.rsplit("\n", 1)[-1]) == {"parts": dict.fromkeys(NATIVE_PRESET_PARTS, "part_id")}
        brief, inventory_heading, inventory = task_text.partition("\n\nValid preset numbers\n")
        assert "competition" not in f"{prefix}\n{brief}".casefold()
        assert task["brief"] in brief
        assert f"Target peak altitude is {task['target_peak_altitude_m']} m." in brief
        assert inventory_heading
        parsed = parse_task(row["answer"])
        controls = set(OPTIONAL_EDITOR_PRESET_TYPES)
        for line in inventory.splitlines():
            slot, compact = line.split(" | ")
            controls.add(slot)
            represented = set()
            for entry in compact.split(", "):
                low, _, high = entry.partition("-")
                represented.update(f"preset-{number:04d}" for number in range(int(low), int(high or low) + 1))
            assert represented == {parts[slot] for parts in parsed["approved_configurations"]}
        assert controls == set(EDITOR_CONTROL_PRESET_TYPES)
        assert len(controls) == 21
    assert len(prefixes) == 1


def test_finals_reward_depends_on_target_and_inventory() -> None:
    """Verify that targets and inventory restrictions affect the best design."""
    altitudes = load_flight_table(kit=FIXED_EGG_PAYLOAD_KIT)
    winners = Counter()
    winners_by_target = {}
    task_keys = set()
    for row in finals_rows():
        task = parse_task(row["answer"])
        target = task["target_peak_altitude_m"]
        choices = [tuple(sorted(parts.items())) for parts in task["approved_configurations"]]
        task_key = (target, len(choices))
        assert task_key not in task_keys
        task_keys.add(task_key)
        outcomes = {choice: altitudes[choice] for choice in choices}
        assert min(outcomes.values()) <= target <= max(outcomes.values())
        errors = {choice: abs(altitude - target) for choice, altitude in outcomes.items()}
        winner = min(errors, key=errors.__getitem__)
        winners[winner] += 1
        winners_by_target.setdefault(target, set()).add(winner)

    assert len(winners) > 3
    assert any(len(choices) > 1 for choices in winners_by_target.values())


def test_finals_use_the_checked_in_prompt_permutations() -> None:
    """Use each equivalent prompt form 25 times with distinct rendered briefs."""
    bundle = json.loads(FINALS_PROMPTS.read_text(encoding="utf-8"))
    prompts = bundle["prompts"]
    assert "standard" in prompts
    assert len(prompts) == 4
    counts = Counter()
    briefs = set()
    rows = list(finals_rows())
    assert [row["answer"] for row in rows] == list(egg_task_specifications(finals=True))
    for row in rows:
        task = json.loads(row["answer"])
        requirements = next(
            inventory["requirements"]
            for name, inventory in bundle["inventories"].items()
            if task["task_id"].endswith(f"-{name}")
        )
        matches = [
            name
            for name, template in prompts.items()
            if template.format(
                target_peak_altitude_m=task["target_peak_altitude_m"],
                kit_requirements=requirements,
            )
            == task["brief"]
        ]
        assert len(matches) == 1, task["task_id"]
        counts[matches[0]] += 1
        briefs.add(task["brief"])

    assert counts == dict.fromkeys(prompts, 25)
    assert len(briefs) == 100


def test_egg_presets_score_the_fixed_payload_position(env: ClassroomEnvironment) -> None:
    """Score at the fixed position and reject incompatible or extra choices.

    Args:
        env: Registered classroom environment under test.
    """
    row = next(finals_rows())
    task = parse_task(row["answer"])
    parts = task["approved_configurations"][0]
    archive = load_flight_table(kit=EGG_PAYLOAD_KIT)
    measured = archive[tuple(sorted({**parts, "payload_position": "middle"}.items()))]
    expected = 1 / (1 + abs(task["target_peak_altitude_m"] - measured))
    fitting = {design["nose_cone"] for design in task["approved_configurations"]}
    unusable = next(part for part in task["editable_parts"]["nose_cone"] if part not in fitting)
    explicit = {"parts": {**parts, "nose_cone": {"preset_id": parts["nose_cone"], "parent": "stage"}}}
    placement_lookup = replace(
        _tool_generation(),
        tool_calls=[
            {
                "id": "placement",
                "type": "function",
                "function": {"name": "list_components", "arguments": '{"parent":"stage"}'},
            }
        ],
    )
    placed, requests = _play(env, row, iter([placement_lookup, _generation(json.dumps(explicit))]))
    assert "nose_cone" in requests[1][0][-1]["content"]
    assert placed.trajectory.total_reward == pytest.approx(expected)

    submissions = [
        {"parts": parts},
        {"parts": {**parts, "nose_cone": {"preset_id": parts["nose_cone"], "parent": "body_tube"}}},
        {"parts": {**parts, "body_tube": EGG_PAYLOAD_BODY_PRESET_ID}},
        {"parts": {**parts, "stage": ADD_EDITOR_PART}},
        {"parts": {**parts, "nose_cone": unusable}},
        {"parts": {**parts, "payload_position": "aft"}},
        {"parts": parts, "background": FIXED_EGG_PROMPT_BACKGROUND},
    ]
    rewards = []
    for submission in submissions:
        played, _ = _play(env, row, iter([_generation(json.dumps(submission))]))
        assert played.trajectory.done
        rewards.append(played.trajectory.total_reward)
    assert rewards == pytest.approx([expected, 0.0, expected, 0.0, 0.0, 0.0, 0.0])


def test_reject_turn_overrides_and_mismatched_rows(env: ClassroomEnvironment) -> None:
    """Reject separate turn limits and different private task requirements.

    Args:
        env: Registered classroom environment under test.
    """
    with pytest.raises(ValueError, match="transcript budget"):
        ClassroomEnvironment(max_turns=2)
    first, second, *_ = task_rows(PILOT_TEST_TARGETS_CM)
    mismatched = {"prompt": first["prompt"], "answer": second["answer"]}
    with pytest.raises(ValueError, match="do not match"):
        _play(env, mismatched, iter([]))


def _draft_generation(*calls: tuple[str, dict[str, Any]], tokens: int = 20) -> TurnGeneration:
    """Build a scripted interactive tool turn.

    Args:
        calls: Tool names and arguments in the order the model requests them.
        tokens: Completion token usage reported by the scripted engine.

    Returns:
        A generation with structured tool calls.
    """
    return TurnGeneration(
        text="",
        tokens=tokens,
        reasoning="",
        tool_calls=[
            {
                "id": f"draft-{index}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
            for index, (name, arguments) in enumerate(calls)
        ],
        finish_reason="tool_calls",
    )


def test_interactive_finishes_the_committed_draft(
    interactive_env: ClassroomEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finish the repaired draft exactly once using the row's private inventory.

    Args:
        interactive_env: The opt-in classroom environment.
        monkeypatch: Fixture for counting calls into the existing grader.
    """
    source = json.loads(next(finals_rows())["answer"])
    initial_task = parse_task(json.dumps(source))
    parts = initial_task["approved_configurations"][0]
    other = next(option for option in initial_task["approved_configurations"] if option != parts)
    wrong_slot = next(slot for slot in parts if parts[slot] != other[slot])
    source["allowed_parts"] = {slot: [part] for slot, part in parts.items()}
    specification = json.dumps(source)
    task = parse_task(specification)
    row = {"answer": specification, "prompt": format_prompt(task)}
    grader = Mock(wraps=classroom_adapter.score_attempt)
    monkeypatch.setattr(classroom_adapter, "score_attempt", grader)

    stage = {"parent_id": "rocket", "component": "stage", "variant_id": "editor"}
    body = {"parent_id": "component-1", "component": "body_tube", "variant_id": EGG_PAYLOAD_BODY_PRESET_ID}
    selections = [
        (
            "add_component",
            {
                "parent_id": "component-1" if slot == "nose_cone" else "component-2",
                "component": slot,
                "variant_id": other[slot] if slot == wrong_slot else part,
            },
        )
        for slot, part in parts.items()
    ]
    wrong_id = f"component-{3 + list(parts).index(wrong_slot)}"
    script = [
        _draft_generation(("get_draft", {})),
        _draft_generation(("finish", {})),
        _draft_generation(("add_component", stage), ("add_component", body)),
        _draft_generation(("set_motor", {"selected": True})),
        _draft_generation(*selections),
        _draft_generation(("finish", {})),
        _draft_generation(("replace_component", {"component_id": wrong_id, "variant_id": parts[wrong_slot]})),
        _draft_generation(("finish", {}), ("remove_component", {"component_id": wrong_id})),
        _draft_generation(("finish", {})),
    ]
    played, requests = _play(interactive_env, row, iter(script))
    prompt = requests[0][0][-1]["content"]
    assert "Call finish" in prompt
    assert "Return only one JSON object" not in prompt
    replies = [message.content for message in played.trajectory.messages if message.role == "tool"]
    assert json.loads(replies[0])["components"] == []
    assert "Draft is not ready" in replies[1]
    assert f"Select an approved part ID for {wrong_slot}" in replies[8]
    assert json.loads(replies[9])["ready"]
    assert all("Call finish on its own" in reply for reply in replies[10:12])
    assert replies[-1] == "Draft committed."
    assert len(requests) == len(script)
    assert played.trajectory.done
    assert not played.trajectory.truncated
    grader.assert_called_once()
    measured = load_flight_table(kit=FIXED_EGG_PAYLOAD_KIT)[tuple(sorted(parts.items()))]
    assert played.trajectory.total_reward == pytest.approx(1 / (1 + abs(task["target_peak_altitude_m"] - measured)))


def test_interactive_episode_drafts_are_isolated(interactive_env: ClassroomEnvironment) -> None:
    """Keep two active drafts on the same Halo environment independent.

    Args:
        interactive_env: The opt-in classroom environment.
    """

    async def run() -> None:
        """Edit one open episode and then check both sessions."""
        row = next(finals_rows())
        context = {"answer": row["answer"]}
        ids, steps = await interactive_env.reset_async([row["prompt"]] * 2, [context] * 2)

        async def call(index: int, generation: TurnGeneration) -> dict[str, Any]:
            """Send one tool step under the selected episode's budget.

            Args:
                index: Which open episode to step.
                generation: The fake engine result for this step.

            Returns:
                The structured tool observation.
            """
            budget = TranscriptBudget(ScriptTokenizer(), {})
            budget.start(steps[index].observation, interactive_env.get_tools_schema())
            budget.receive(generation, budget.remaining)
            token = ACTIVE_BUDGET.set(budget)
            try:
                result = await interactive_env.step_async(
                    [ids[index]],
                    [generation.text],
                    [{**context, "tool_calls": generation.tool_calls, "finish_reason": generation.finish_reason}],
                )
                steps[index] = result[0]
                return json.loads(result[0].observation[-1]["content"])
            finally:
                ACTIVE_BUDGET.reset(token)

        try:
            await call(
                0,
                _draft_generation(
                    ("add_component", {"parent_id": "rocket", "component": "stage", "variant_id": "editor"})
                ),
            )
            first, second = await asyncio.gather(
                call(0, _draft_generation(("get_draft", {}))),
                call(1, _draft_generation(("get_draft", {}))),
            )
            assert [node["component"] for node in first["components"]] == ["stage"]
            assert second["components"] == []
        finally:
            interactive_env.cleanup(ids)
            await interactive_env.disconnect()

    asyncio.run(run())


def test_capped_batch_still_refuses_finish(
    interactive_env: ClassroomEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse a batched finish even when Halo retains only its first call.

    Args:
        interactive_env: The opt-in classroom environment.
        monkeypatch: Fixture for restricting the admitted call count.
    """
    monkeypatch.setattr(interactive_env, "max_tool_calls_per_turn", 1)
    row = next(finals_rows())
    script = [_draft_generation(("finish", {}), ("get_draft", {})), _generation("")]
    played, _ = _play(interactive_env, row, iter(script))
    replies = [message for message in played.trajectory.messages if message.role == "tool"]
    assert len(replies) == 1
    assert "Call finish on its own" in replies[0].content
    assert played.trajectory.total_reward == 0.0


@pytest.mark.parametrize("stop", ["text", "budget"])
def test_interactive_requires_a_finish_tool(interactive_env: ClassroomEnvironment, stop: str) -> None:
    """Give zero when an interactive episode stops without a committed draft.

    Args:
        interactive_env: The opt-in classroom environment.
        stop: Whether the model sends text or runs out of budget.
    """
    row = next(finals_rows())
    parts = parse_task(row["answer"])["approved_configurations"][0]
    generation = (
        _generation(json.dumps({"parts": parts}))
        if stop == "text"
        else lambda remaining: _draft_generation(("get_draft", {}), tokens=remaining - 1)
    )
    played, requests = _play(interactive_env, row, iter([generation]))
    assert len(requests) == 1
    assert played.trajectory.done
    assert played.trajectory.total_reward == 0.0
    assert played.trajectory.truncated == (stop == "budget")
