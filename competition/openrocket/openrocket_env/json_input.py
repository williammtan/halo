"""Parse untrusted JSON strictly."""

import json


def unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate fields before JSON parsing can overwrite a choice.

    Args:
        pairs: Key and value pairs from one JSON object.

    Returns:
        The object with unique keys.

    Raises:
        ValueError: A field occurs more than once.
    """
    fields: dict[str, object] = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"Duplicate JSON field: {key}")
        fields[key] = value
    return fields


def json_object_fault(text: str) -> str | None:
    """Explain why text cannot be read as one JSON object.

    Blank text counts as an empty object, the way a tool call with no arguments arrives.

    Args:
        text: Text that should hold one JSON object.

    Returns:
        None for a JSON object or blank text; otherwise a short reason, with the text near a syntax error.
    """
    if not text.strip():
        return None
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        near = text[max(0, error.pos - 60) : error.pos + 20]
        return f"{error.msg} at character {error.pos} of {len(text)}, near {near!r}"
    except RecursionError:
        return "it nests too deeply to read"
    return None if isinstance(value, dict) else "it is valid JSON but not an object"
