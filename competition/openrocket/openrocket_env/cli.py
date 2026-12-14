"""Expose the competition briefs, the design validator, the live flight runner, the viewer, and the archived kit tasks."""

import json
import os
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path

from openrocket_env.briefs.load import get_brief, list_briefs
from openrocket_env.briefs.render import render_prompt
from openrocket_env.competition import evaluate, precheck
from openrocket_env.constants.briefs import TIER1_BRIEFS_DIR
from openrocket_env.constants.design import MAX_DESIGN_CHARS
from openrocket_env.constants.kit import DEFAULT_TASK
from openrocket_env.constants.native_presets import OPENROCKET_PRESET_TYPES, OPENROCKET_PRESETS
from openrocket_env.constants.simulation import DEFAULT_APP, ENGINE_VERSION
from openrocket_env.constants.submission import MAX_SUBMISSION_BYTES
from openrocket_env.environment import run_attempt
from openrocket_env.simulator import open_worker
from openrocket_env.tasks import load_task, model_task_fields
from openrocket_env.viewer.export import build_site


def _parser() -> ArgumentParser:
    """Define every command and its arguments.

    Returns:
        The argument parser.
    """
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    default_app = Path(os.environ.get("OPENROCKET_APP", DEFAULT_APP))
    briefs_dir_help = "Brief folder, such as the generated training briefs. Default: tier 1."
    briefs_parser = commands.add_parser("briefs", help="List the competition briefs.")
    briefs_parser.add_argument("--briefs-dir", type=Path, default=TIER1_BRIEFS_DIR, help=briefs_dir_help)
    brief_parser = commands.add_parser("brief", help="Print one brief's prompt, or its JSON with --json.")
    brief_parser.add_argument("brief_id")
    brief_parser.add_argument("--json", action="store_true")
    brief_parser.add_argument("--briefs-dir", type=Path, default=TIER1_BRIEFS_DIR, help=briefs_dir_help)
    for name, text in (
        ("validate", "Check a design's format and static limits without flying."),
        ("fly", "Build, fly, check, and score a design live in OpenRocket."),
    ):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("--brief", required=True)
        sub.add_argument("--briefs-dir", type=Path, default=TIER1_BRIEFS_DIR, help=briefs_dir_help)
        sub.add_argument("--submission", type=Path, help="Read JSON from this file. Default: stdin.")
        if name == "fly":
            sub.add_argument("--out", type=Path, required=True, help="New directory for this attempt.")
            sub.add_argument("--openrocket-app", type=Path, default=default_app)
    site_parser = commands.add_parser("site", help="Build the static viewer: leaderboard and rollout reviews.")
    site_parser.add_argument("--sources", type=Path, required=True, help="JSON file listing the runs to show.")
    site_parser.add_argument("--out", type=Path, required=True, help="Output folder for the site.")
    site_parser.add_argument("--regrade", action="store_true", help="Fly designs graded by an earlier build again.")
    site_parser.add_argument("--no-models", action="store_true", help="Skip the 3D rocket models.")
    site_parser.add_argument("--openrocket-app", type=Path, default=default_app)
    parts_parser = commands.add_parser("parts", help="List the built-in OpenRocket Parts Library presets.")
    parts_parser.add_argument("--type", choices=OPENROCKET_PRESET_TYPES)
    task_parser = commands.add_parser("task", help="Archived kit track: print a model-facing task.")
    task_parser.add_argument("--task", type=Path, default=DEFAULT_TASK)
    run_parser = commands.add_parser("run", help="Archived kit track: run one submitted part selection.")
    run_parser.add_argument("--task", type=Path, default=DEFAULT_TASK)
    run_parser.add_argument("--submission", type=Path, help="Read JSON from this file. Default: stdin.")
    run_parser.add_argument("--out", type=Path, required=True, help="New directory for this attempt.")
    run_parser.add_argument("--score", action="store_true", help="Include a target-altitude reward in the run record.")
    run_parser.add_argument("--openrocket-app", type=Path, default=default_app)
    return parser


def _read(args: Namespace, limit: int) -> bytes:
    """Read a submission from a file or standard input.

    Args:
        args: Parsed arguments with an optional submission path.
        limit: Largest number of bytes to read before the parser rejects the input.

    Returns:
        The raw bytes.
    """
    if args.submission:
        with args.submission.open("rb") as submission:
            return submission.read(limit + 1)
    return sys.stdin.buffer.read(limit + 1)


def _competition(args: Namespace) -> int:
    """Run the brief, validate, and fly commands.

    Args:
        args: Parsed arguments.

    Returns:
        The process exit code.
    """
    if args.command == "briefs":
        rows = [
            {
                "brief_id": b["brief_id"],
                "title": b["title"],
                "family": b["family"],
                "objective": b["objective"]["shown"],
            }
            for b in list_briefs(args.briefs_dir)
        ]
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return 0
    brief = get_brief(args.brief_id if args.command == "brief" else args.brief, args.briefs_dir)
    if args.command == "brief":
        print(json.dumps(brief, indent=2, ensure_ascii=False) if args.json else render_prompt(brief))
        return 0
    raw = _read(args, 4 * MAX_DESIGN_CHARS)
    if args.command == "validate":
        result = precheck(brief, raw)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["status"] == "valid" else 1
    with open_worker(args.openrocket_app) as helper:
        result = evaluate(helper, brief, raw, args.out)
    print(
        json.dumps(
            {k: result[k] for k in ("brief_id", "status", "quality", "solved", "reward", "issues")}
            | {"failed_checks": (result["score"] or {}).get("failed_checks", [])},
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if result["status"] == "completed" else 1


def main() -> int:
    """Read CLI arguments and run the selected command.

    Returns:
        Zero on success and one for an invalid or failed attempt.
    """
    parser = _parser()
    args = parser.parse_args()
    try:
        if args.command in ("briefs", "brief", "validate", "fly"):
            return _competition(args)
        if args.command == "site":
            index = build_site(
                args.sources, args.out, args.openrocket_app, regrade=args.regrade, models=not args.no_models
            )
            print(f"Wrote {sum(m['covered'] for m in index['models'])} rollouts to {args.out}")
            return 0
        if args.command == "parts":
            presets = {
                part_id: preset
                for part_id, preset in OPENROCKET_PRESETS.items()
                if args.type is None or preset["type"] == args.type
            }
            print(json.dumps({"openrocket_version": ENGINE_VERSION, "presets": presets}, indent=2))
            return 0
        task = load_task(args.task)
        if args.command == "task":
            print(json.dumps(model_task_fields(task), indent=2, allow_nan=False))
            return 0
        result = run_attempt(task, _read(args, MAX_SUBMISSION_BYTES), args.out, args.openrocket_app, score=args.score)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "completed" else 1
