"""Check the strict JSON helpers without an OpenRocket installation."""

import pytest

from openrocket_env.json_input import json_object_fault


@pytest.mark.parametrize("text", ["{}", '{"design": {"name": "x"}}', "", "  \n"])
def test_a_json_object_or_blank_text_has_no_fault(text: str) -> None:
    """Accept an object, and blank text as a call with no arguments."""
    assert json_object_fault(text) is None


def test_a_syntax_error_is_located_with_the_text_around_it() -> None:
    """Name the position of a bracket slip and quote the text near it."""
    text = '{"design": {"name": "x"]}'
    fault = json_object_fault(text)
    assert fault is not None
    assert f"at character {text.index(']')} of {len(text)}" in fault
    assert '"x"]}' in fault


@pytest.mark.parametrize("text", ["[1, 2]", '"design"', "3", "null"])
def test_json_that_is_not_an_object_is_a_fault(text: str) -> None:
    """Refuse valid JSON of any other type."""
    assert json_object_fault(text) == "it is valid JSON but not an object"


def test_text_nested_too_deeply_is_a_fault() -> None:
    """Report nesting the parser cannot follow instead of raising."""
    assert json_object_fault("[" * 100_000) == "it nests too deeply to read"
