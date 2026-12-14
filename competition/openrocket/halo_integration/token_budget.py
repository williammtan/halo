"""Apply the classroom transcript budget to Halo's shared episode driver."""

from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any

import halo  # ty: ignore[import-not-found]
from halo.data.chat_render import render_chat_template  # ty: ignore[import-not-found]
from halo.environments.episodes.episode_keys import EPISODE_ERROR_KEY  # ty: ignore[import-not-found]
from halo.environments.rollouts import eval_runner, ray_actors  # ty: ignore[import-not-found]
from halo.environments.rollouts.episode_loop import TurnGeneration, play_episode  # ty: ignore[import-not-found]
from transformers import AutoTokenizer  # ty: ignore[import-not-found]

from openrocket_env.constants.halo import EPISODE_TOKEN_LIMIT


@cache
def load_tokenizer(name: str, revision: str | None, template: str | None) -> Any:
    """Load the tokenizer and template used by the served policy.

    Args:
        name: Tokenizer repository or local model directory.
        revision: Pinned model revision, if applicable.
        template: Trainer's chat template path, if it overrides the model.

    Returns:
        The tokenizer shared by episodes on this worker.
    """
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    if template is not None:
        source = Path(template)
        # Ray workers may start outside the Halo checkout used by the recipe.
        if not source.is_absolute() and not source.is_file():
            source = Path(halo.__file__).resolve().parents[1] / source
        tokenizer.chat_template = source.read_text(encoding="utf-8")
    return tokenizer


class TranscriptBudget:
    """Count the transcript, from the provider's prompt usage where the engine reports it.

    The first prompt is counted locally, since no request has run yet. After each response that reports its
    ``prompt_tokens``, the count resets to that exact figure plus the sampled output. Only the tool replies that
    follow are estimated locally, until the next response corrects them. Without that usage, the local count of
    the whole transcript stays the floor.
    """

    def __init__(self, tokenizer: Any, template_kwargs: dict[str, Any], limit: int = EPISODE_TOKEN_LIMIT) -> None:
        """Start an empty budget for one episode.

        Args:
            tokenizer: Tokenizer for the current model.
            template_kwargs: The rollout server's template variables.
            limit: Tokens allowed for the whole transcript.
        """
        self.limit = limit
        self.tokenizer = tokenizer
        self.template_kwargs = template_kwargs
        self.tools: list[dict[str, Any]] | None = None
        self.used = 0
        self.prompt_size = 0
        self.reported_prompt: int | None = None
        self.exact = False

    @property
    def remaining(self) -> int:
        """Return the space left in the transcript and model input window."""
        return self.limit - max(self.used, self.prompt_size)

    def _count(self, messages: list[dict[str, Any]], *, generate: bool) -> int:
        """Measure model tokens for a rendered message sequence.

        Args:
            messages: The model-facing history at the chosen boundary.
            generate: Include framing for a following assistant turn.

        Returns:
            The token count for this render.
        """
        rendered = render_chat_template(
            self.tokenizer,
            messages,
            tools=self.tools,
            add_generation_prompt=generate,
            **self.template_kwargs,
        )
        return len(self.tokenizer.encode(rendered, add_special_tokens=False))

    def start(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> None:
        """Charge the first model input, including the tool declarations.

        Args:
            messages: The initial prompt messages.
            tools: Native function schemas discovered from the MCP server.
        """
        self.tools = tools
        self.prompt_size = self._count(messages, generate=True)
        self.used = self.prompt_size

    def report_prompt(self, tokens: Any) -> None:
        """Record the provider's prompt token count for the request in progress.

        Args:
            tokens: The response's ``usage.prompt_tokens``; anything but a positive integer is ignored.
        """
        valid = isinstance(tokens, int) and not isinstance(tokens, bool) and tokens > 0
        self.reported_prompt = tokens if valid else None

    def receive(self, generation: TurnGeneration, limit: int) -> None:
        """Charge tokens sampled by the backend, including any hidden reasoning.

        A prompt count the provider reported for this request replaces the running estimate.

        Args:
            generation: The engine result with completion token usage.
            limit: The token limit sent with this request.

        Raises:
            RuntimeError: The engine reports missing or out-of-range usage.
        """
        tokens = generation.tokens or len(generation.token_ids or [])
        if not 0 <= tokens <= limit or (
            tokens == 0 and (generation.text or generation.reasoning or generation.tool_calls)
        ):
            raise RuntimeError("The rollout backend returned invalid completion token usage.")
        prompt, self.reported_prompt = self.reported_prompt, None
        self.exact = prompt is not None
        if prompt is None:
            self.used += tokens
            return
        self.prompt_size = prompt
        self.used = prompt + tokens

    def accept_observations(
        self, prefix: list[dict[str, Any]], tool_replies: list[dict[str, Any]], *, terminal: bool = False
    ) -> bool:
        """Charge tool replies and reserve generation framing for a continuing turn.

        Args:
            prefix: The history through the latest assistant message.
            tool_replies: The new MCP results.
            terminal: Whether the reply finishes the episode.

        Returns:
            Whether the replies and any next-turn framing fit.
        """
        full_prompt = self._count([*prefix, *tool_replies], generate=not terminal)
        # The latest assistant already paid as sampled output, even if the
        # serving template drops or re-renders its reasoning.
        added = max(0, full_prompt - self._count(prefix, generate=False))
        # With the provider's count, the local tokenizer prices only the new replies: it may not be the model's own.
        required = self.used + added if self.exact else max(self.used + added, full_prompt)
        if required > self.limit or (required == self.limit and not terminal):
            return False
        self.used += added
        self.prompt_size = required if self.exact else full_prompt
        return True


class _BudgetExhaustedError(Exception):
    """Stop an episode before sending a request that cannot fit."""


ACTIVE_BUDGET: ContextVar[TranscriptBudget | None] = ContextVar("openrocket_transcript_budget", default=None)


async def play_budgeted_episode(
    env: Any,
    prompt: str | list[dict[str, Any]],
    context: dict[str, Any] | None,
    effort: Any,
    request_turn: Callable[..., Awaitable[TurnGeneration]],
    rollout: Any,
    *,
    log_prefix: str,
    keep_lost: Callable[[Exception], bool],
) -> Any:
    """Use Halo's episode lifecycle with a private cap on each classroom request.

    Args:
        env: Resolved Halo environment.
        prompt: Model-facing dataset prompt.
        context: The row's private grading context.
        effort: Halo's per-episode generation settings.
        request_turn: The training or evaluation engine's request callback.
        rollout: Halo rollout settings.
        log_prefix: Halo's log prefix for this episode.
        keep_lost: Halo's policy for retaining failed requests.

    Returns:
        The finished trajectory and generation record.
    """
    tokenizer = getattr(env, "classroom_tokenizer", None)
    if tokenizer is None:
        return await play_episode(
            env, prompt, context, effort, request_turn, rollout, log_prefix=log_prefix, keep_lost=keep_lost
        )

    template_kwargs = dict(rollout.chat_template_kwargs)
    if effort.level is not None:
        template_kwargs["reasoning_effort"] = effort.level
    # An environment may set its own transcript budget; the classroom track keeps the default.
    budget = TranscriptBudget(tokenizer, template_kwargs, getattr(env, "episode_token_limit", EPISODE_TOKEN_LIMIT))
    started = False

    async def request(messages: list[dict[str, Any]], turn: Any, turn_effort: Any) -> TurnGeneration:
        """Request a generation that fits the episode's remaining space.

        Args:
            messages: Model-facing history including prior tool replies.
            turn: The ordinary Halo per-request settings.
            turn_effort: The effort settings for this episode.

        Returns:
            The generation received from the backend.

        Raises:
            _BudgetExhaustedError: There is no room for another generation.
        """
        nonlocal started
        if not started:
            budget.start(messages, env.get_tools_schema())
            started = True
        budget.reported_prompt = None
        limit = min(turn.max_tokens, budget.remaining)
        if limit <= 0:
            raise _BudgetExhaustedError
        thinking = turn.max_thinking_tokens
        if thinking is not None:
            thinking = min(thinking, limit)
        generated = await request_turn(
            messages, replace(turn, max_tokens=limit, max_thinking_tokens=thinking), turn_effort
        )
        budget.receive(generated, limit)
        return generated

    token = ACTIVE_BUDGET.set(budget)
    try:
        played = await play_episode(
            env,
            prompt,
            context,
            effort,
            request,
            rollout,
            log_prefix=log_prefix,
            keep_lost=lambda error: isinstance(error, _BudgetExhaustedError) or keep_lost(error),
        )
    finally:
        ACTIVE_BUDGET.reset(token)
    if isinstance(played.lost_turn, _BudgetExhaustedError):
        played.trajectory.info.pop(EPISODE_ERROR_KEY, None)
        played = replace(played, lost_turn=None)
    return played


_parse_chat_completion = eval_runner.turn_from_chat_completion


def _turn_with_reported_prompt(data: dict[str, Any], config: Any) -> TurnGeneration:
    """Parse an eval chat completion and pass its prompt usage to the episode's budget.

    Args:
        data: The chat completion as a dictionary.
        config: Halo rollout settings for the turn.

    Returns:
        Halo's parsed turn.
    """
    budget = ACTIVE_BUDGET.get()
    if budget is not None:
        budget.report_prompt((data.get("usage") or {}).get("prompt_tokens"))
    return _parse_chat_completion(data, config)


def install_budgeted_driver() -> None:
    """Bind the same classroom budget to both pinned Halo runner paths."""
    # Halo imports play_episode into each runner module. Ray workers build
    # the environment in a separate process and install this binding there.
    for runner in (eval_runner, ray_actors):
        runner.play_episode = play_budgeted_episode
    # TurnGeneration drops usage.prompt_tokens on the eval path, so read it where the response is parsed.
    eval_runner.turn_from_chat_completion = _turn_with_reported_prompt
