"""Turn rollout transcripts from each harness into one message list the viewer can show.

Each message is a dict with a role (system, user, assistant or tool) and some of: text, reasoning, tool_calls
(each {id, name, arguments}), tool_name, tool_call_id and is_error. Reasoning is kept only where the harness saved
it: Halo results written with --save_reasoning, and Claude Code transcripts whose thinking text is not empty.
"""

import json
from contextlib import suppress
from pathlib import Path
from typing import Any

from openrocket_env.constants.agy import AGY_MCP_DISPATCHER
from openrocket_env.constants.viewer import MCP_TOOL_PREFIX, SUBMIT_TOOL


def _tool_name(name: str) -> str:
    """Drop the MCP server prefix Claude Code puts on tool names.

    Args:
        name: Tool name as recorded.

    Returns:
        The tool's own name.
    """
    return name.removeprefix(MCP_TOOL_PREFIX)


def _block_text(content: Any) -> str:
    """Join the text of a tool result's content, which may be a string or a list of blocks.

    Args:
        content: The tool_result content.

    Returns:
        The text.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(block.get("text", "")) for block in content if isinstance(block, dict))
    return json.dumps(content)


def _error_text(error: Any) -> str:
    """Turn a harness's tool error, an object with a message or a plain value, into display text.

    Args:
        error: The recorded error.

    Returns:
        The text.
    """
    return str(error.get("message", error)) if isinstance(error, dict) else str(error)


def claude_code_messages(path: Path, system_prompt: str | None = None) -> list[dict[str, Any]]:
    """Read a Claude Code subagent transcript.

    Args:
        path: The subagent's JSONL transcript.
        system_prompt: The subagent's instructions, shown first when given.

    Returns:
        The messages in order.
    """
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "text": system_prompt})
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        # Transcripts also log API request copies, attachments and meta prompts (system reminders); only the
        # conversation's own user and assistant entries are shown.
        if entry.get("type") not in ("user", "assistant") or entry.get("isMeta"):
            continue
        message = entry.get("message") or {}
        content = message.get("content")
        role = message.get("role")
        if role == "user" and isinstance(content, str):
            if content.startswith("<system-reminder>"):
                continue
            messages.append({"role": "user", "text": content})
            continue
        if not isinstance(content, list):
            continue
        if role == "assistant":
            # Claude Code writes one transcript line per content block, so consecutive blocks of a turn are merged.
            turn: dict[str, Any] = {"role": "assistant", "text": "", "tool_calls": []}
            for block in content:
                kind = block.get("type")
                if kind == "thinking" and block.get("thinking"):
                    turn["reasoning"] = (turn.get("reasoning", "") + "\n" + block["thinking"]).strip()
                elif kind == "text":
                    turn["text"] = (turn["text"] + "\n" + block.get("text", "")).strip()
                elif kind == "tool_use":
                    turn["tool_calls"].append(
                        {
                            "id": block.get("id"),
                            "name": _tool_name(block.get("name", "")),
                            "arguments": block.get("input"),
                        }
                    )
            previous = messages[-1] if messages else None
            if previous and previous["role"] == "assistant" and entry.get("requestId") == previous.get("_request"):
                previous["text"] = "\n".join(t for t in (previous["text"], turn["text"]) if t)
                previous["tool_calls"] += turn["tool_calls"]
                if "reasoning" in turn:
                    previous["reasoning"] = "\n".join(
                        t for t in (previous.get("reasoning", ""), turn["reasoning"]) if t
                    )
            else:
                turn["_request"] = entry.get("requestId")
                messages.append(turn)
        elif role == "user":
            for block in content:
                if block.get("type") == "tool_result":
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": block.get("tool_use_id"),
                            "text": _block_text(block.get("content")),
                            "is_error": bool(block.get("is_error")),
                        }
                    )
                elif block.get("type") == "text" and not block.get("text", "").startswith("<system-reminder>"):
                    messages.append({"role": "user", "text": block.get("text", "")})
    names = {call["id"]: call["name"] for m in messages for call in m.get("tool_calls", [])}
    for message in messages:
        message.pop("_request", None)
        if message["role"] == "tool":
            message["tool_name"] = names.get(message["tool_call_id"], "")
    return messages


def agy_messages(path: Path, system_prompt: str | None = None, prompt: str | None = None) -> list[dict[str, Any]]:
    """Read an Antigravity CLI (agy) `--output-format stream-json` transcript.

    Each agent_response step starts an assistant turn, and the tool steps after it are that turn's calls. agy records
    no text for a turn; the model's final reply comes only in the result event.

    Args:
        path: The JSONL event stream.
        system_prompt: The custom agent's instructions, shown first when given.
        prompt: The user prompt, which the stream does not record.

    Returns:
        The messages in order.
    """
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "text": system_prompt})
    if prompt:
        messages.append({"role": "user", "text": prompt})
    turn: dict[str, Any] | None = None
    reply = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        if entry.get("event") == "result":
            reply = (entry.get("result") or {}).get("response") or ""
            continue
        step = entry.get("step_update")
        # A tool call that fails ends in state ERROR, not DONE; earlier states repeat the same step unfinished.
        if not isinstance(step, dict) or step.get("state") not in ("DONE", "ERROR"):
            continue
        if step.get("step_type") == "agent_response":
            turn = {"role": "assistant", "text": "", "tool_calls": []}
            messages.append(turn)
        elif step.get("step_type") == "tool":
            info = step.get("tool_info") or {}
            parameters = info.get("parameters") or {}
            # agy sends every MCP tool through one dispatcher tool; its parameters name the real tool.
            if info.get("name") == AGY_MCP_DISPATCHER:
                name, arguments = parameters.get("ToolName", ""), parameters.get("Arguments")
            else:
                name, arguments = info.get("name", ""), parameters
            if turn is None:
                turn = {"role": "assistant", "text": "", "tool_calls": []}
                messages.append(turn)
            call_id = str(step.get("step_index"))
            turn["tool_calls"].append({"id": call_id, "name": name, "arguments": arguments})
            error = info.get("error")
            text = _error_text(error) if error else _block_text(info.get("output", ""))
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "tool_name": name,
                    "text": text,
                    "is_error": bool(error) or step.get("state") == "ERROR",
                }
            )
    last = messages[-1] if messages else None
    if reply and last and last["role"] == "assistant" and not last["tool_calls"] and not last["text"]:
        last["text"] = reply
    elif reply:
        messages.append({"role": "assistant", "text": reply, "tool_calls": []})
    return [m for m in messages if m["role"] != "assistant" or m["text"] or m["tool_calls"]]


def halo_messages(trajectory: dict[str, Any]) -> list[dict[str, Any]]:
    """Read a Halo trajectory's messages.

    Args:
        trajectory: One sample's trajectory from a Halo results file.

    Returns:
        The messages in order.
    """
    messages: list[dict[str, Any]] = []
    for raw in trajectory.get("messages", []):
        role = raw.get("role")
        message: dict[str, Any] = {"role": role, "text": raw.get("content") or ""}
        reasoning = raw.get("thinking") or raw.get("reasoning_content") or raw.get("reasoning")
        if reasoning:
            message["reasoning"] = reasoning
        if role == "assistant":
            calls = []
            for call in raw.get("tool_calls") or []:
                function = call.get("function", {})
                arguments: Any = function.get("arguments", "")
                with suppress(TypeError, ValueError):
                    arguments = json.loads(arguments)
                calls.append({"id": call.get("id"), "name": function.get("name", ""), "arguments": arguments})
            message["tool_calls"] = calls
        if role == "tool":
            message["tool_name"] = raw.get("name", "")
            message["tool_call_id"] = raw.get("tool_call_id")
        messages.append(message)
    return messages


def submitted_design(messages: list[dict[str, Any]]) -> tuple[str, str] | None:
    """Find the design and brief of the last submit_design call the tool accepted.

    Args:
        messages: Messages from either harness.

    Returns:
        (brief ID, design JSON text), or None when nothing was accepted.
    """
    calls = {call["id"]: call for m in messages for call in m.get("tool_calls", []) if call["name"] == SUBMIT_TOOL}
    found = None
    for message in messages:
        if message["role"] != "tool" or message.get("tool_call_id") not in calls or message.get("is_error"):
            continue
        try:
            reply = json.loads(message["text"])
        except ValueError:
            continue
        if isinstance(reply, dict) and reply.get("submitted"):
            arguments = calls[message["tool_call_id"]]["arguments"]
            if isinstance(arguments, dict):
                design = arguments.get("design")
                text = design if isinstance(design, str) else json.dumps(design)
                found = (str(arguments.get("brief_id", "")), text)
    return found
