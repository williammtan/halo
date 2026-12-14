"""Adapt the OpenRocket classroom benchmark to Halo's terminal reward API."""

import json
import sys
from functools import cached_property
from pathlib import Path
from typing import Any

from halo.data.conversation import parse_tool_call_arguments  # ty: ignore[import-not-found]
from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY, CONTEXT_KEY  # ty: ignore[import-not-found]
from halo.environments.episodes.episode_scoring import EpisodeGrade  # ty: ignore[import-not-found]
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory  # ty: ignore[import-not-found]
from halo.environments.protocols.mcp import NativeMCPClientEnvironment, _format_mcp_tool_result  # ty: ignore[import-not-found]
from halo.environments.registry import register_environment  # ty: ignore[import-not-found]
from halo.environments.tools.definitions import NativeToolCall, NativeToolResult, ToolCallRefused  # ty: ignore[import-not-found]
from halo.inference.response import ENGINE_CUT_FINISH_REASONS, FINISH_REASON_ABORT  # ty: ignore[import-not-found]
from halo.rewards.samples import CUT_TOOL_CALLS_KEY  # ty: ignore[import-not-found]

from halo_integration.token_budget import ACTIVE_BUDGET, install_budgeted_driver, load_tokenizer
from openrocket_env.constants.halo import ENVIRONMENT_NAME, EPISODE_TOKEN_LIMIT
from openrocket_env.constants.interactive import DRAFT_TASK_ENV, DRAFT_TASK_FILENAME, FINISH_TOOL
from openrocket_env.constants.kit import DEFAULT_TASK, KIT_CATALOGS
from openrocket_env.flight_table import load_flight_table
from openrocket_env.json_input import json_object_fault
from openrocket_env.prompts import format_interactive_prompt, format_prompt
from openrocket_env.scoring import score_attempt
from openrocket_env.tasks import parse_task, validate_submission

_DRAFT_COMMIT_KEY = "classroom_draft_commit"


class ClassroomEnvironment(NativeMCPClientEnvironment):
    """Score one final classroom submission in either MCP mode."""

    # Halo uses an integer loop bound. Every continuing assistant turn has
    # at least one sampled token, so the transcript budget binds first.
    DEFAULT_MAX_TURNS = EPISODE_TOKEN_LIMIT
    requires_answer = True

    def __init__(
        self,
        *,
        tokenizer_name: str | None = None,
        tokenizer_revision: str | None = None,
        tokenizer_template: str | None = None,
        max_turns: int | None = None,
        interactive: bool = False,
        **kwargs: Any,
    ) -> None:
        """Load the recorded flights and connect to the pinned, local catalog server.

        Args:
            tokenizer_name: Served policy tokenizer or local model directory.
            tokenizer_revision: Optional pinned tokenizer revision.
            tokenizer_template: Optional trainer template override.
            max_turns: Halo's loop bound, which must allow the full transcript.
            interactive: Give each episode an editable draft and a finish tool.
            **kwargs: Common Halo environment options.

        Raises:
            TypeError: The interactive option is not a boolean.
            ValueError: The recipe imposes a separate turn limit or a table is invalid.
        """
        if max_turns is not None and max_turns != self.DEFAULT_MAX_TURNS:
            raise ValueError("OpenRocket classroom episodes use the transcript budget as their turn limit.")
        if not isinstance(interactive, bool):
            raise TypeError("Set environment_kwargs.interactive to a boolean.")
        self._interactive = interactive
        draft_options = (
            {"episode_scratch": True, "scratch_env": {DRAFT_TASK_ENV: DRAFT_TASK_FILENAME}} if interactive else {}
        )
        module = "openrocket_env.mcp.interactive" if interactive else "openrocket_env.mcp"
        super().__init__(
            max_turns=self.DEFAULT_MAX_TURNS,
            server_command=sys.executable,
            server_args=["-m", module],
            # The MCP client does not inherit the worker's Python module search path.
            server_env={"PYTHONPATH": str(Path(__file__).resolve().parents[1])},
            tool_success_reward=0.0,
            tool_error_penalty=0.0,
            **draft_options,
            **kwargs,
        )
        self._tokenizer_settings = (tokenizer_name, tokenizer_revision, tokenizer_template)
        self._altitudes = {kit: load_flight_table(kit=kit) for kit in KIT_CATALOGS}

    @cached_property
    def classroom_tokenizer(self) -> Any:
        """Load the served policy's tokenizer before applying the transcript budget.

        Returns:
            The tokenizer for this configured worker.

        Raises:
            ValueError: The recipe does not identify the served tokenizer.
        """
        name, revision, template = self._tokenizer_settings
        if name is None:
            raise ValueError("Set environment_kwargs.tokenizer_name to the served model's tokenizer.")
        return load_tokenizer(name, revision, template)

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        """Start an episode using the task in the row's private context.

        Args:
            prompt: The model-facing dataset prompt.
            context: The row context containing a separate JSON task specification.

        Returns:
            A trajectory with the model-facing prompt and private grading context.

        Raises:
            TypeError: The row lacks a string task specification.
            ValueError: The task is invalid or its prompt does not match.
        """
        raw_task = (context or {}).get(ANSWER_KEY)
        if not isinstance(raw_task, str):
            raise TypeError("The dataset answer column must contain a JSON task specification.")
        task = parse_task(raw_task)
        expected = format_prompt(task)
        if prompt != expected and prompt != [{"role": "user", "content": expected}]:
            raise ValueError("The dataset prompt and grading task do not match.")
        model_prompt = format_interactive_prompt(task) if self._interactive else expected
        trajectory = super()._reset_single(model_prompt, context)
        trajectory.info["classroom_task"] = task
        return trajectory

    def _transport_context(self, scratch_dir: str | None) -> Any:
        """Start the configured stdio process with its private draft task.

        Args:
            scratch_dir: Process-local directory allocated by Halo.

        Returns:
            The transport context for the new MCP connection.

        Raises:
            RuntimeError: An interactive process lacks its private task directory.
        """
        if self._interactive:
            if scratch_dir is None:
                raise RuntimeError("An interactive MCP process needs its own task directory.")
            episode = self.active_trajectory()
            raw_task = (
                episode.info[CONTEXT_KEY][ANSWER_KEY]
                if episode is not None
                else DEFAULT_TASK.read_text(encoding="utf-8")
            )
            (Path(scratch_dir) / DRAFT_TASK_FILENAME).write_text(raw_task, encoding="utf-8")
        return super()._transport_context(scratch_dir)

    async def _execute_classroom_tools(
        self, tool_calls: list[NativeToolCall], trajectory: Trajectory, requested: int
    ) -> tuple[list[NativeToolResult], float]:
        """Keep edits ordered and require finish to be its own call.

        Args:
            tool_calls: Calls in the model's declared order.
            trajectory: The episode whose draft the tools can edit.
            requested: Number of requests before Halo capped the turn.

        Returns:
            Tool results and Halo's per-step tool reward.
        """
        if not self._interactive:
            return await super()._execute_tool_calls_async(tool_calls, trajectory)
        admitted = tool_calls[: self.max_tool_calls_per_turn]
        if requested > 1 and any(call.name == FINISH_TOOL for call in admitted):
            refusal = ToolCallRefused("Call finish on its own.")
            results = [
                self._result_from_call(call, refusal)
                if self.registry.get(call.name)
                else self._unknown_tool_result(call)
                for call in admitted
            ]
            return results, sum(self._account_tool_result(result, trajectory) for result in results)
        results = []
        reward = 0.0
        for call in admitted:
            outcome, delta = await super()._execute_tool_calls_async([call], trajectory)
            results.extend(outcome)
            reward += delta
        return results, reward

    async def _call_mcp_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Keep the successful finish receipt in the trajectory for grading.

        Args:
            name: Name of the bound stdio tool.
            arguments: Arguments admitted by Halo's tool registry.

        Returns:
            The model-facing tool observation.

        Raises:
            RuntimeError: The finish request fails or lacks a bound episode.
            ValueError: The committed submission fails the existing task validator.
        """
        if not self._interactive or name != FINISH_TOOL:
            return await super()._call_mcp_tool(name, arguments)
        episode = self.active_trajectory()
        if episode is None:
            raise RuntimeError("Finish needs an active classroom episode.")
        session = await self._call_session()
        result = await session.call_tool(name, arguments=arguments)
        if result.isError:
            raise RuntimeError(_format_mcp_tool_result(result) or "The draft could not finish.")
        submission = json.dumps(result.structuredContent, separators=(",", ":"))
        validate_submission(episode.info["classroom_task"], submission)
        episode.info[_DRAFT_COMMIT_KEY] = submission
        return "Draft committed."

    async def _step_single_async(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        """Process MCP tools and finish through the selected submission mode.

        Args:
            trajectory: Current episode with the latest assistant message appended.
            action: The assistant's visible response.
            context: Halo's structured generation metadata.

        Returns:
            The next tool observation or the terminal submission.

        Raises:
            RuntimeError: The caller did not install the classroom budget driver.
        """
        budget = ACTIVE_BUDGET.get()
        if budget is None:
            raise RuntimeError("Step classroom episodes through the classroom rollout driver.")
        metadata = context or {}
        cut = metadata.get("finish_reason") in ENGINE_CUT_FINISH_REASONS
        tool_calls = metadata.get("tool_calls") or []
        if tool_calls and not cut:
            assistant = trajectory.last_assistant_message()
            if budget.remaining > 0:
                faults = self._argument_faults(assistant)
                if faults:
                    results = self._refuse_malformed_turn(trajectory, faults)
                else:
                    parsed = parse_tool_call_arguments([assistant.to_dict()])
                    calls = self._coerce_tool_calls(parsed[0]["tool_calls"])
                    results, _ = await self._execute_classroom_tools(calls, trajectory, len(tool_calls))
                committed = (
                    trajectory.info.pop(_DRAFT_COMMIT_KEY, None)
                    if len(results) == 1 and results[0].name == FINISH_TOOL and results[0].success
                    else None
                )
                prefix = [
                    message.to_dict(include_thinking=True) for message in self.observation_view(trajectory.messages)
                ]
                replies = [result.to_message().to_dict() for result in results]
                if budget.accept_observations(prefix, replies, terminal=committed is not None):
                    info = self._record_tool_interaction(results, trajectory)
                    if committed is not None:
                        trajectory.info["final_response"] = committed
                        info[COMPLETED_KEY] = True
                        return StepOutcome(trajectory, 0.0, True, False, info)
                    return StepOutcome(trajectory, 0.0, False, False, info)
            # A tool reply that exceeds the shared cap stays off the transcript.
            return self._cut_tool_turn(trajectory)

        completed = (
            not self._interactive
            and bool(action.strip())
            and not (
                tool_calls or metadata.get(CUT_TOOL_CALLS_KEY) or metadata.get("finish_reason") == FINISH_REASON_ABORT
            )
        )
        if completed:
            trajectory.info["final_response"] = action
        return StepOutcome(trajectory, 0.0, True, cut, {COMPLETED_KEY: completed})

    @staticmethod
    def _argument_faults(assistant: Message) -> dict[int, str]:
        """Find the tool calls whose arguments are not a JSON object.

        Args:
            assistant: The assistant message, its calls in the wire form.

        Returns:
            Each faulty call's position in the message, with the reason.
        """
        faults: dict[int, str] = {}
        for index, call in enumerate(assistant.tool_calls or []):
            function = call["function"] if isinstance(call.get("function"), dict) else call
            arguments = function.get("arguments")
            fault = json_object_fault(arguments) if isinstance(arguments, str) else None
            if fault is not None:
                faults[index] = fault
        return faults

    def _refuse_malformed_turn(self, trajectory: Trajectory, faults: dict[int, str]) -> list[NativeToolResult]:
        """Refuse every call of a turn in which some call's arguments are not a JSON object.

        The chat template cannot render such arguments, so the transcript keeps the call with an empty
        object in their place and the text as written moves to the message's call notes. Every result is a
        refusal, which marks the turn as rejected: it is no longer what the model sampled.

        Args:
            trajectory: The episode after the assistant generated tool calls.
            faults: Each faulty call's position in the message, with the reason.

        Returns:
            One reply per admitted call, booked on the trajectory. No tool ran.
        """
        assistant = trajectory.last_assistant_message()
        notes = dict(assistant.call_notes or {})
        kept = []
        for index, call in enumerate(assistant.tool_calls or []):
            if index not in faults:
                kept.append(call)
                continue
            function = call["function"] if isinstance(call.get("function"), dict) else call
            if call.get("id"):
                notes[call["id"]] = f"arguments as written, not a JSON object: {function['arguments']}"
            blank = {**function, "arguments": "{}"}
            kept.append(blank if function is call else {**call, "function": blank})
        assistant.tool_calls = kept
        assistant.call_notes = notes or None
        results = []
        for index, call in enumerate(self._coerce_tool_calls(kept)[: self.max_tool_calls_per_turn]):
            if not self.registry.get(call.name):
                results.append(self._unknown_tool_result(call))
                continue
            reason = (
                f"{call.name}: the arguments are not a JSON object ({faults[index]}), so the call did not run "
                "and is shown above without arguments. Send it again with the arguments as one complete JSON object."
                if index in faults
                else f"{call.name}: not run, because another call in the same message had arguments that are "
                "not a JSON object. Send it again."
            )
            results.append(self._result_from_call(call, ToolCallRefused(reason)))
        for result in results:
            self._account_tool_result(result, trajectory)
        return results

    @staticmethod
    def _cut_tool_turn(trajectory: Trajectory) -> StepOutcome:
        """Close a trajectory whose last tool batch cannot continue.

        Args:
            trajectory: The episode after the assistant generated tool calls.

        Returns:
            A terminal zero-reward step without unmatched tool calls.
        """
        assistant = trajectory.last_assistant_message()
        assistant.cut_tool_calls = assistant.tool_calls
        assistant.tool_calls = None
        assistant.truncated = True
        return StepOutcome(trajectory, 0.0, True, True, {COMPLETED_KEY: False})

    def _episode_shaping(self, trajectory: Trajectory) -> dict[str, float]:
        """Keep the objective reward independent of catalog use.

        Args:
            trajectory: Finished classroom episode.

        Returns:
            An empty mapping of shaping rewards.
        """
        return {}

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        """Give Halo the same altitude reward as a completed CLI attempt.

        Args:
            trajectory: The finished episode with its task and assistant output.
            context: Inference metadata from Halo.

        Returns:
            The objective reward, or zero for an invalid or incomplete submission.
        """
        if not trajectory.info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0)
        task = trajectory.info["classroom_task"]
        try:
            parts = validate_submission(task, trajectory.info["final_response"])
        except (ValueError, RecursionError):
            return EpisodeGrade(0.0)
        reward = score_attempt(
            task["target_peak_altitude_m"],
            {"status": "completed", "peak_altitude_m": self._altitudes[task["kit"]][tuple(sorted(parts.items()))]},
        )["reward"]
        if reward is None:
            return self._invalid_grade(trajectory, "The OpenRocket flight has no usable reward.")
        return EpisodeGrade(reward)


def _build_environment(config: dict[str, Any]) -> ClassroomEnvironment:
    """Build the classroom environment with the Halo recipe's settings.

    Args:
        config: Per-environment options from the Halo recipe.

    Returns:
        The registered classroom catalog environment.

    Raises:
        OSError: The flight table or fixture cannot be read.
        ValueError: The recipe or flight table is invalid.
    """
    install_budgeted_driver()
    return ClassroomEnvironment(**config)


def register_classroom() -> None:
    """Register the classroom factory for Halo training and evaluation.

    Raises:
        ValueError: The Halo registry already has a factory with this name.
    """
    install_budgeted_driver()
    register_environment(ENVIRONMENT_NAME, _build_environment)
