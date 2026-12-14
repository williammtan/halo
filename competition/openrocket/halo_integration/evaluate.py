"""Evaluate submissions through Halo's evaluation runner for either environment.

Adds two options to Halo's eval_env flags:

- --episode_timeout SECONDS: Halo's evaluation keeps its training default of 1,200 s per episode and has no
  flag for it, which cuts off long-budget runs.
- --reasoning_fields NAMES: with carry_reasoning on, Halo sends the previous turn's reasoning as "thinking" and
  "reasoning_content". Providers differ in what they read: OpenRouter's Inkling reads "reasoning_details" and
  Token Factory's Kimi reads "reasoning". Comma-separated names from: reasoning, reasoning_details.
- --save_reasoning: Halo's results file drops each turn's reasoning. This keeps it as "thinking" on the saved
  messages, for reading rollouts later; it does not change what the model is sent.
"""

import sys
from dataclasses import replace
from typing import Any

import halo.entrypoints.generic_env_eval as generic_env_eval  # ty: ignore[import-not-found]
import halo.environments.episodes.messages as halo_messages  # ty: ignore[import-not-found]
import halo.environments.rollouts.eval_runner as eval_runner  # ty: ignore[import-not-found]
from scripts.environments.inference.eval_env import main  # ty: ignore[import-not-found]

from halo_integration.competition_env import register_competition
from halo_integration.environment import register_classroom

REASONING_FIELDS = ("reasoning", "reasoning_details")


def _take_flag(argv: list[str], flag: str) -> str | None:
    """Remove a --flag and its value from the arguments Halo will parse.

    Args:
        argv: Command-line arguments, changed in place.
        flag: Flag name with its dashes.

    Returns:
        The value, or None when the flag is absent.

    Raises:
        SystemExit: The flag has no value after it.
    """
    for index, arg in enumerate(argv):
        if arg == flag or arg.startswith(f"{flag}="):
            value = arg.partition("=")[2] if "=" in arg else (argv[index + 1] if index + 1 < len(argv) else "")
            del argv[index : index + (1 if "=" in arg else 2)]
            if not value:
                raise SystemExit(f"{flag} needs a value")
            return value
    return None


def _take_episode_timeout(argv: list[str]) -> float | None:
    """Remove --episode_timeout and its value from the arguments Halo will parse.

    Args:
        argv: Command-line arguments, changed in place.

    Returns:
        The timeout in seconds, or None when the flag is absent.

    Raises:
        SystemExit: The value is not a positive number.
    """
    value = _take_flag(argv, "--episode_timeout")
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        seconds = 0.0
    if seconds <= 0:
        raise SystemExit("--episode_timeout needs a positive number of seconds")
    return seconds


def _with_reasoning_fields(fields: list[str]) -> None:
    """Also send carried reasoning under these message fields.

    Args:
        fields: Names from REASONING_FIELDS.

    Raises:
        SystemExit: A name is not supported.
    """
    unknown = sorted(set(fields) - set(REASONING_FIELDS))
    if unknown:
        raise SystemExit(f"--reasoning_fields supports {', '.join(REASONING_FIELDS)}, not {', '.join(unknown)}")
    to_dict = halo_messages.Message.to_dict

    def with_fields(message: Any, include_thinking: bool = False) -> dict[str, Any]:
        """Render a message as Halo does, adding the carried reasoning under the extra fields.

        Args:
            message: Halo message.
            include_thinking: Whether Halo includes this message's reasoning.

        Returns:
            The message as a request dict.
        """
        rendered = to_dict(message, include_thinking=include_thinking)
        if include_thinking and message.thinking:
            if "reasoning" in fields:
                rendered["reasoning"] = message.thinking
            if "reasoning_details" in fields:
                rendered["reasoning_details"] = [
                    {"type": "reasoning.text", "text": message.thinking, "format": "unknown", "index": 0}
                ]
        return rendered

    halo_messages.Message.to_dict = with_fields


def _take_switch(argv: list[str], flag: str) -> bool:
    """Remove a valueless --flag from the arguments Halo will parse.

    Args:
        argv: Command-line arguments, changed in place.
        flag: Flag name with its dashes.

    Returns:
        Whether the flag was present.
    """
    if flag not in argv:
        return False
    argv.remove(flag)
    return True


def _with_saved_reasoning() -> None:
    """Write each turn's reasoning into the saved trajectories, under "thinking"."""
    if "thinking" not in eval_runner._SERIALIZED_TURN_FIELDS:
        eval_runner._SERIALIZED_TURN_FIELDS = (*eval_runner._SERIALIZED_TURN_FIELDS, "thinking")


def _with_episode_timeout(seconds: float) -> None:
    """Make Halo's evaluation use this per-episode deadline.

    Args:
        seconds: Deadline for one whole episode (generation, tools, grading).
    """
    build = generic_env_eval.rollout_config_from_args

    def rollout_config(*args: Any, **kwargs: Any) -> Any:
        """Build Halo's rollout settings, then replace the episode deadline.

        Args:
            *args: Halo's positional arguments.
            **kwargs: Halo's keyword arguments.

        Returns:
            The rollout config with the requested episode timeout.
        """
        return replace(build(*args, **kwargs), episode_timeout=seconds)

    generic_env_eval.rollout_config_from_args = rollout_config


if __name__ == "__main__":
    timeout = _take_episode_timeout(sys.argv)
    if timeout is not None:
        _with_episode_timeout(timeout)
    fields = _take_flag(sys.argv, "--reasoning_fields")
    if fields is not None:
        _with_reasoning_fields([f.strip() for f in fields.split(",") if f.strip()])
    if _take_switch(sys.argv, "--save_reasoning"):
        _with_saved_reasoning()
    register_classroom()
    register_competition()
    main()
