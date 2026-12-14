"""Check the competition CLI commands that need no OpenRocket installation."""

import json
import subprocess
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def _cli(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    """Run the CLI in a fresh process.

    Args:
        *args: Command-line arguments.
        stdin: Text for standard input.

    Returns:
        The finished process.
    """
    return subprocess.run(
        [sys.executable, "-B", "-m", "openrocket_env", *args],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_briefs_lists_all_tier1_briefs() -> None:
    """List 25 briefs with their objectives."""
    result = _cli("briefs")
    assert result.returncode == 0, result.stderr
    assert len(json.loads(result.stdout)) == 25


def test_brief_prints_the_prompt_and_the_json() -> None:
    """Print the rendered prompt, or the brief itself with --json."""
    assert "brief_id: arc-2027" in _cli("brief", "arc-2027").stdout
    assert json.loads(_cli("brief", "arc-2027", "--json").stdout)["brief_id"] == "arc-2027"


def test_validate_reports_format_errors_without_flying() -> None:
    """Report an invalid design with its path and exit with code 1."""
    result = _cli("validate", "--brief", "arc-2027", stdin='{"rocket": {"type": "rocket", "children": []}}')
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["status"] == "invalid_design"
    assert report["issues"] == ["rocket.children: needs at least one stage"]


def test_validate_enforces_brief_permissions() -> None:
    """Refuse gated features (overrides, custom materials, manual drag) that the ARC brief does not allow."""
    result = _cli("validate", "--brief", "arc-2027", "--submission", str(DATA / "kitchen_sink.json"))
    report = json.loads(result.stdout)
    assert report["status"] == "invalid_design"
    assert any("permission" in issue for issue in report["issues"])
