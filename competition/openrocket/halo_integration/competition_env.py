"""Adapt the competition briefs to Halo: catalog tools during the episode, live OpenRocket grading at the end."""

import hashlib
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from halo.data.conversation import parse_tool_call_arguments  # ty: ignore[import-not-found]
from halo.environments.episodes.episode_keys import (  # ty: ignore[import-not-found]
    ANSWER_KEY,
    COMPLETED_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade  # ty: ignore[import-not-found]
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory  # ty: ignore[import-not-found]
from halo.environments.protocols.mcp import NativeMCPClientEnvironment  # ty: ignore[import-not-found]
from halo.environments.registry import register_environment  # ty: ignore[import-not-found]
from halo.inference.response import ENGINE_CUT_FINISH_REASONS  # ty: ignore[import-not-found]

from halo_integration.baseten_grading import BasetenFlightPool
from halo_integration.environment import ClassroomEnvironment
from halo_integration.token_budget import install_budgeted_driver
from openrocket_env.briefs.render import render_prompt
from openrocket_env.briefs.schema import validate_brief
from openrocket_env.constants.briefs import EXTRA_BRIEF_DIRS_ENV
from openrocket_env.constants.halo import COMPETITION_ENVIRONMENT_NAME, EPISODE_TOKEN_LIMIT, REPEAT_CALL_LIMIT
from openrocket_env.constants.simulation import DEFAULT_APP
from openrocket_env.flight.worker import DEFAULT_TIMEOUT_S, FlightWorker
from openrocket_env.json_input import unique_fields
from openrocket_env.mcp.design_tools import unparseable_design

SUBMIT_TOOL = "submit_design"
SEEN_CALLS_KEY = "seen_call_digests"
REPEAT_STREAK_KEY = "repeat_call_streak"
REPEATED_CALLS_KEY = "repeated_calls"
STOPPED_KEY = "stopped_reason"


def _call_digest(call: Any) -> str:
    """Identify a tool call by its name and arguments.

    Args:
        call: Halo tool call.

    Returns:
        A short digest that is equal for identical calls.
    """
    text = call.name + json.dumps(call.arguments, sort_keys=True, default=str)
    return hashlib.sha1(text.encode()).hexdigest()[:16]


class CompetitionEnvironment(ClassroomEnvironment):
    """Serve the design catalog, then fly the final design live and grade it with the training reward."""

    def __init__(
        self,
        *,
        tokenizer_name: str | None = None,
        tokenizer_revision: str | None = None,
        tokenizer_template: str | None = None,
        max_turns: int | None = None,
        openrocket_app: str | None = None,
        flight_timeout_s: float = DEFAULT_TIMEOUT_S,
        grading_backend: str = "local",
        baseten_pool_size: int = 4,
        episode_token_limit: int = EPISODE_TOKEN_LIMIT,
        repeat_call_guard: bool = False,
        extra_brief_dirs: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Connect the design catalog server and prepare a live flight worker.

        Args:
            tokenizer_name: Served policy tokenizer or local model directory.
            tokenizer_revision: Optional pinned tokenizer revision.
            tokenizer_template: Optional trainer template override.
            max_turns: Halo's loop bound, which must allow the full transcript.
            openrocket_app: OpenRocket install path; defaults to OPENROCKET_APP or the macOS bundle.
            flight_timeout_s: Longest wait for one live evaluation.
            grading_backend: "local" flies designs in an OpenRocket subprocess on this host; "baseten" flies
                them in Baseten Sandboxes (needs BASETEN_API_KEY), so the host needs no Java.
            baseten_pool_size: Sandboxes to keep for grading; Baseten allows at most 10 per organization.
            episode_token_limit: Tokens allowed for the whole transcript (prompt, output, tool replies). Report
                it with any result; it should not exceed the served model's context window.
            repeat_call_guard: Answer an exact repeat of an earlier tool call with a pointer to its earlier reply,
                and end the episode after REPEAT_CALL_LIMIT repeats in a row. Off by default, since it changes
                what the model sees.
            extra_brief_dirs: Brief folders the design tools search after tier 1, such as generated training
                briefs. Grading always uses the dataset row's brief; this only lets validate_design and
                submit_design find a brief that is not in tier 1.
            **kwargs: Common Halo environment options.

        Raises:
            ValueError: The recipe imposes a separate turn limit.
        """
        if max_turns is not None and max_turns not in (self.DEFAULT_MAX_TURNS, episode_token_limit):
            raise ValueError("Competition episodes use the transcript budget as their turn limit.")
        if episode_token_limit < 1:
            raise ValueError("episode_token_limit must be positive.")
        self.episode_token_limit = episode_token_limit
        self.repeat_call_guard = repeat_call_guard
        # The classroom step and tool methods read this flag; competition episodes have no draft or finish tool.
        self._interactive = False
        # Skip the classroom constructor: it starts the preset catalog and loads lookup tables.
        NativeMCPClientEnvironment.__init__(
            self,
            # Every continuing turn samples at least one token, so the transcript budget binds first.
            max_turns=episode_token_limit,
            server_command=sys.executable,
            server_args=["-m", "openrocket_env.mcp.design_server"],
            server_env={
                "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                **({EXTRA_BRIEF_DIRS_ENV: os.pathsep.join(map(str, extra_brief_dirs))} if extra_brief_dirs else {}),
            },
            tool_success_reward=0.0,
            tool_error_penalty=0.0,
            **kwargs,
        )
        self._tokenizer_settings = (tokenizer_name, tokenizer_revision, tokenizer_template)
        # The inherited classroom MCP plumbing reads this, and the skipped classroom constructor sets it. A
        # competition episode has no editable draft, so it always runs the plain catalog tools.
        self._interactive = False
        if grading_backend == "baseten":
            self._worker: FlightWorker | BasetenFlightPool = BasetenFlightPool(
                baseten_pool_size, timeout_s=flight_timeout_s
            )
        elif grading_backend == "local":
            app = Path(openrocket_app or os.environ.get("OPENROCKET_APP", DEFAULT_APP))
            self._worker = FlightWorker(app, flight_timeout_s)
        else:
            raise ValueError('grading_backend must be "local" or "baseten".')

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        """Start an episode from the brief in the row's private answer column.

        Args:
            prompt: The model-facing dataset prompt.
            context: The row context with the brief JSON.

        Returns:
            A trajectory with the rendered prompt and the brief for grading.

        Raises:
            TypeError: The row lacks a brief.
            ValueError: The brief is invalid or does not match the prompt.
        """
        raw = (context or {}).get(ANSWER_KEY)
        if not isinstance(raw, str):
            raise TypeError("The dataset answer column must contain a brief as JSON.")
        brief = json.loads(raw, object_pairs_hook=unique_fields)
        errors = validate_brief(brief)
        if errors:
            raise ValueError("; ".join(errors))
        expected = render_prompt(brief)
        if prompt != expected and prompt != [{"role": "user", "content": expected}]:
            raise ValueError("The dataset prompt and brief do not match.")
        trajectory = NativeMCPClientEnvironment._reset_single(self, expected, context)
        trajectory.info["competition_brief"] = brief
        return trajectory

    def observation_view(self, messages: Sequence[Message]) -> list[Message]:
        """Show the model every turn's reasoning since the last user message when reasoning is carried.

        Halo's carry_reasoning keeps only the latest turn's reasoning. The models' own chat templates (for
        example Qwen4 with its default preserve_thinking) keep every assistant turn's reasoning after the last
        user message, which in these episodes is every turn after the brief. Without carry_reasoning, every
        turn's reasoning is dropped, as Halo does.

        Args:
            messages: The episode so far.

        Returns:
            The messages the next request is built from.
        """
        if not self.carry_reasoning:
            return super().observation_view(messages)
        last_user = max((i for i, m in enumerate(messages) if m.role == "user"), default=-1)
        return [m if i > last_user or m.thinking is None else replace(m, thinking=None) for i, m in enumerate(messages)]

    async def _execute_tool_calls_async(self, calls: list[Any], trajectory: Trajectory) -> tuple[list[Any], float]:
        """Run tool calls; with the repeat guard on, answer an exact repeat of an earlier call with a pointer.

        Args:
            calls: This turn's tool calls.
            trajectory: The episode.

        Returns:
            The results, in Halo's order, and the step reward.
        """
        results, reward = await super()._execute_tool_calls_async(calls, trajectory)
        if not self.repeat_call_guard:
            return results, reward
        by_id = {call.id: call for call in calls}
        seen = set(trajectory.info.get(SEEN_CALLS_KEY, []))
        streak = int(trajectory.info.get(REPEAT_STREAK_KEY, 0))
        repeated = int(trajectory.info.get(REPEATED_CALLS_KEY, 0))
        for result in results:
            call = by_id.get(result.tool_call_id)
            if call is None:
                continue
            digest = _call_digest(call)
            if digest in seen:
                streak += 1
                repeated += 1
                result.content = (
                    f"Repeated call: you already made this exact {call.name} call in this conversation and its "
                    "reply is above, unchanged. Use that reply, or change the arguments."
                    + (f" (The reply was an error: {result.content[:300]})" if not result.success else "")
                )
            else:
                seen.add(digest)
                streak = 0
        trajectory.info[SEEN_CALLS_KEY] = sorted(seen)
        trajectory.info[REPEAT_STREAK_KEY] = streak
        trajectory.info[REPEATED_CALLS_KEY] = repeated
        if streak >= REPEAT_CALL_LIMIT:
            trajectory.info[STOPPED_KEY] = f"{streak} repeated tool calls in a row"
        return results, reward

    async def _step_single_async(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        """Run one turn, then end the episode if the model is stuck repeating calls.

        Args:
            trajectory: Current episode with the latest assistant message appended.
            action: The assistant's visible response.
            context: Halo's structured generation metadata.

        Returns:
            The step, made terminal and incomplete when the repeat limit was reached.
        """
        outcome = await self._turn(trajectory, action, context)
        if trajectory.info.get(STOPPED_KEY) and not outcome.done:
            return StepOutcome(trajectory, 0.0, True, True, {**outcome.info, COMPLETED_KEY: False})
        return outcome

    async def _turn(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        """End the episode when the model calls submit_design; otherwise run lookups as usual.

        The submit call still runs, so the transcript keeps a reply for every call, and its design
        argument becomes the graded answer. A design given as text that is not a JSON object is refused
        by the tool and the episode continues, and so does a turn in which any call's arguments are not
        JSON. A final text message with the JSON is still accepted when the model never calls submit_design.

        Args:
            trajectory: Current episode with the latest assistant message appended.
            action: The assistant's visible response.
            context: Halo's structured generation metadata.

        Returns:
            The terminal submission, or the next step from the classroom loop.
        """
        metadata = context or {}
        tool_calls = metadata.get("tool_calls") or []
        names = [(call.get("function") or {}).get("name") for call in tool_calls]
        if SUBMIT_TOOL not in names or metadata.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            return await super()._step_single_async(trajectory, action, context)
        assistant = trajectory.last_assistant_message()
        if self._argument_faults(assistant):
            # Arguments that are not JSON cannot be graded: the classroom loop refuses the turn and says why,
            # and the episode goes on so the model can resubmit.
            return await super()._step_single_async(trajectory, action, context)
        parsed = parse_tool_call_arguments([assistant.to_dict()])
        calls = self._coerce_tool_calls(parsed[0]["tool_calls"])
        design = next(call for call in calls if call.name == SUBMIT_TOOL).arguments.get("design")
        if unparseable_design(design) is not None:
            # The tool refuses it and says why; the episode goes on so the model can resubmit.
            return await super()._step_single_async(trajectory, action, context)
        results, _ = await self._execute_tool_calls_async(calls, trajectory)
        info = self._record_tool_interaction(results, trajectory)
        trajectory.info["final_response"] = design if isinstance(design, str) else json.dumps(design)
        return StepOutcome(trajectory, 0.0, True, False, {**info, COMPLETED_KEY: True})

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        """Fly the final design live and return the training reward.

        Args:
            trajectory: The finished episode.
            context: Inference metadata from Halo.

        Returns:
            The reward; zero for an incomplete episode; invalid when the worker fails.
        """
        if not trajectory.info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0)
        record = self._worker.evaluate(trajectory.info["competition_brief"], trajectory.info["final_response"])
        trajectory.info["competition_result"] = {
            k: record.get(k) for k in ("status", "quality", "solved", "reward", "issues")
        }
        if record.get("reward") is None:
            return self._invalid_grade(trajectory, "; ".join(record.get("issues", [])) or "The flight worker failed.")
        return EpisodeGrade(float(record["reward"]))

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        """Add the benchmark's own scores to Halo's per-episode metrics.

        Halo's mean reward is the training reward; the benchmark headline is Quality, and an episode is
        solved at Quality of at least 0.85. Reporting the verdict under outcome/solve_rate makes Halo's
        success@k count Solved designs.

        Args:
            trajectory: The finished, graded episode.

        Returns:
            Halo's metrics plus outcome/solve_rate, outcome/quality, and the status shares.
        """
        metrics = super().rollout_metrics(trajectory)
        result = trajectory.info.get("competition_result") or {}
        status = result.get("status")
        metrics[SOLVE_RATE_KEY] = 1.0 if result.get("solved") else 0.0
        metrics["outcome/quality"] = float(result.get("quality") or 0.0)
        for name in ("completed", "unsafe", "illegal", "invalid_design", "unparseable", "build_error"):
            metrics[f"outcome/status_{name}"] = 1.0 if status == name else 0.0
        return metrics


def _build_environment(config: dict[str, Any]) -> CompetitionEnvironment:
    """Build the competition environment with the Halo recipe's settings.

    Args:
        config: Per-environment options from the Halo recipe.

    Returns:
        The registered environment.
    """
    install_budgeted_driver()
    return CompetitionEnvironment(**config)


def register_competition() -> None:
    """Register the competition factory for Halo training and evaluation.

    Raises:
        ValueError: The Halo registry already has a factory with this name.
    """
    install_budgeted_driver()
    register_environment(COMPETITION_ENVIRONMENT_NAME, _build_environment)
