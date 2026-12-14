"""Evaluate one design submission against a competition brief and write its result record."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from openrocket_env.briefs.schema import Brief
from openrocket_env.checks import check_design, static_checks
from openrocket_env.constants.simulation import ENGINE_VERSION
from openrocket_env.design.parse import SubmissionError, parse_submission, validate_design
from openrocket_env.flight.measure import SERIES
from openrocket_env.flight.simulate import fly_design
from openrocket_env.quality import score, training_reward


def precheck(brief: Brief, raw: str | bytes) -> dict[str, Any]:
    """Validate a submission and apply the brief rules that need no simulation.

    Args:
        brief: The brief.
        raw: Submitted JSON text.

    Returns:
        The status, every format problem, and the static check results. Nothing is flown.
    """
    try:
        design = parse_submission(raw)
    except SubmissionError as error:
        return {"status": "unparseable", "issues": [str(error)], "checks": []}
    issues, summary = validate_design(design, frozenset(brief["permissions"]))
    if issues:
        return {"status": "invalid_design", "issues": issues, "checks": []}
    checks = [c.record() for c in static_checks(brief, summary)]
    failed = [c["check_id"] for c in checks if not c["passed"]]
    result = {"status": "illegal" if failed else "valid", "issues": [], "checks": checks}
    if summary.warnings:
        result["warnings"] = summary.warnings
    return result


def _base_record(brief: Brief) -> dict[str, Any]:
    """Start a result record with the brief's identity and the pinned engine.

    Args:
        brief: The brief.

    Returns:
        The record fields every outcome shares.
    """
    return {
        "brief_id": brief["brief_id"],
        "engine_version": ENGINE_VERSION,
        "status": None,
        "issues": [],
        "checks": [],
        "facts": None,
        "flights": [],
        "score": None,
        "quality": 0.0,
        "solved": False,
        "reward": 0.0,
        "design": None,
    }


def evaluate(helper: Any, brief: Brief, raw: str | bytes, output: Path | None = None) -> dict[str, Any]:
    """Validate, build, fly, check, and score one submission.

    Args:
        helper: Interface from an active OpenRocket worker.
        brief: The brief.
        raw: Submitted JSON text.
        output: New directory for result.json, design.ork, and time-series CSVs, or None.

    Returns:
        The result record, also written to output/result.json when output is given.

    Raises:
        FileExistsError: The output directory already exists.
    """
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
    record = _base_record(brief)
    try:
        design = parse_submission(raw)
    except SubmissionError as error:
        record.update(status="unparseable", issues=[str(error)])
        return _finish(record, output)
    issues, summary = validate_design(design, frozenset(brief["permissions"]))
    if issues:
        record.update(status="invalid_design", issues=issues)
        return _finish(record, output)
    result = fly_design(helper, design, brief, summary.payload_paths, None if output is None else output / "design.ork")
    if result.build_issues:
        record.update(status="build_error", issues=result.build_issues)
        return _finish(record, output)
    if result.facts is None:
        raise RuntimeError("A successful build must produce design facts.")
    checks = check_design(brief, design, summary, result.facts, result.flights)
    scored = score(brief, checks, result.flights, summary.declared_target_m)
    legal_failed = any(not c.passed and c.category == "legal" for c in checks)
    record.update(
        status="illegal" if legal_failed else ("unsafe" if scored["failed_checks"] else "completed"),
        checks=[c.record() for c in checks],
        facts=result.facts.record(),
        flights=[f.record() for f in result.flights],
        score=scored,
        quality=scored["quality"],
        solved=scored["solved"],
        reward=training_reward(checks, scored["reward_closeness"]),
        design=None if result.design_file is None else result.design_file.name,
    )
    if output is not None:
        for flight in result.flights:
            _write_series(output / f"flight-{flight.condition_id}.csv", flight.series)
    return _finish(record, output)


def _write_series(path: Path, series: dict[str, list[float | None]]) -> None:
    """Write one flight's time series as CSV.

    Args:
        path: Output file.
        series: Series keyed by name.
    """
    names = [name for name in SERIES if series.get(name)]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(names)
        writer.writerows(zip(*(series[name] for name in names), strict=False))


def _finish(record: dict[str, Any], output: Path | None) -> dict[str, Any]:
    """Write the record atomically when an output directory is given.

    Args:
        record: The result record.
        output: Output directory, or None.

    Returns:
        The same record.
    """
    if output is not None:
        staged = output / ".pending-result.json"
        staged.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(output / "result.json")
    return record
