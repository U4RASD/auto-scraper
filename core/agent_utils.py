"""Shared pure helpers for tool-calling agent loops (StrongAgent and Explorer)."""

import copy
import json


def strip_reasoning_fields(tools: list[dict]) -> list[dict]:
    """Return a deep copy of ``tools`` with reasoning-nudge fields removed.

    Used when ``--no-reasoning`` is active: strips ``reasoning`` and
    ``subagent_considered`` from each tool's parameter schema and required list.
    """
    stripped = copy.deepcopy(tools)
    for tool in stripped:
        params = tool["function"]["parameters"]
        props = params["properties"]
        required = params.get("required", [])
        params["required"] = required
        for field in ("reasoning", "subagent_considered"):
            props.pop(field, None)
            if field in required:
                required.remove(field)
    return stripped


def parse_tool_arguments(raw: str | None) -> tuple[dict | None, Exception | None]:
    """Parse a tool call's raw JSON arguments string into a dict.

    Returns ``(args, None)`` on success or ``(None, exc)`` when the payload is
    malformed JSON or does not decode to a JSON object.
    """
    text = raw or "{}"
    try:
        args = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, exc
    if not isinstance(args, dict):
        return None, ValueError(
            f"tool arguments must be a JSON object, got {type(args).__name__}"
        )
    return args, None


def extract_reasoning_fields(args: dict) -> tuple[str | None, str | None]:
    """Pop reasoning metadata from tool ``args`` in place before dispatch.

    Returns ``(reasoning, subagent_considered)``.

    ``reason`` is popped unconditionally (never inside an ``or`` short-circuit):
    ``_dispatch`` unpacks ``args`` as keyword arguments, so leaving a stray
    ``reason`` key behind would raise ``TypeError``. When a model sends
    ``reason`` in place of ``reasoning``, its text is preserved as ``reasoning``.
    """
    reasoning = args.pop("reasoning", None)
    subagent_considered = args.pop("subagent_considered", None)
    stray_reason = args.pop("reason", None)
    return reasoning or stray_reason, subagent_considered


def format_tool_call_summary(tool_calls: list | None) -> str:
    """Render a compact bullet list of tool calls for run markdown logs."""
    if not tool_calls:
        return "(none)"
    lines = []
    for tc in tool_calls:
        raw_args = tc.function.arguments
        suffix = "…" if len(raw_args) > 200 else ""
        lines.append(f"- {tc.function.name}({raw_args[:200]}{suffix})")
    return "\n".join(lines)
