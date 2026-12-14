"""Build the static benchmark viewer: grade and draw every rollout, then write the data the pages read.

A sources file lists the runs to show. Each entry has an id, a label, a provider, and a harness:

- "claude-code": "designs" (a folder of <brief>.json submissions with optional <brief>.result/ grades),
  "transcripts" (a folder of <brief>.jsonl subagent transcripts), and optionally "instructions" (the subagent's
  instruction file) and "notes" (a JSON file mapping brief IDs to a note saved in the rollout's data).
- "agy": the same fields as "claude-code", with Antigravity CLI `--output-format stream-json` transcripts. The
  viewer adds the prompt that evals/agy/run.sh sends; "instructions" is the saved evals/agy/instructions.md.
- "halo": "results" (a Halo eval results file, whose first sample per brief is shown), and optionally "graded" (a
  folder of saved <brief>.result/ grades).

Relative paths are read from the sources file's folder. The output folder gets the viewer's static files (index.html,
app.js, style.css, the font files and their licence files) and data/: index.json for the leaderboard and
data/rollouts/<model>/<brief>.json, .svg and .glb for each rollout.

A saved grade holds result.json, design.ork, the flight CSVs and rocket.svg. The build starts one OpenRocket worker on
first need: to fly the designs without a complete grade into <out>/graded/, to draw the rockets without a saved drawing,
and to read the designs whose 3D model is not cached. When nothing is missing, the build never starts OpenRocket.

The 3D models (.glb) are built with the pinned Sculta tool through npx and cached in <out>/models/ by a hash of the
design's content and the model code, so a later build reuses them. To build a missing model, the build reads the design
in OpenRocket. Pass models=False (CLI: --no-models) to skip them. When npx or OpenRocket is missing, or Sculta does
not run, the build makes no new models and uses only the cached ones.
"""

import csv
import hashlib
import inspect
import json
import re
import shutil
import statistics
import zipfile
import zlib
from contextlib import ExitStack, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import Any

from openrocket_env.briefs.load import list_briefs
from openrocket_env.briefs.render import render_prompt
from openrocket_env.briefs.schema import Brief
from openrocket_env.competition import evaluate
from openrocket_env.constants import model3d as model3d_constants
from openrocket_env.constants.prompts import BRIEF_PROMPT
from openrocket_env.constants.viewer import (
    CG_COLUMN,
    COMPLETED_STATUS,
    CP_COLUMN,
    DESIGN_FILE,
    MAX_SERIES_POINTS,
    NO_SUBMISSION_STATUS,
    PLOTTED_COLUMNS,
    REQUIRED_SOURCE_PATHS,
    RESULT_FILE,
    RESULT_SUFFIX,
    ROCKET_DRAWING,
    SOURCE_DIRECTORY_SUFFIXES,
    SOURCE_FIELDS,
    SOURCE_ID_PATTERN,
    SOURCE_PATH_KINDS,
    STATIC_DIR,
    TRANSCRIPT_HARNESSES,
    WINDOWS_DEVICE_NAME,
)
from openrocket_env.json_input import unique_fields
from openrocket_env.simulator import open_worker, runtime_paths
from openrocket_env.viewer import model3d
from openrocket_env.viewer.model3d import (
    ScultaTimeoutError,
    ScultaUnavailableError,
    check_sculta,
    rocket_parts,
    sculta_command,
    sculta_script,
    write_model,
)
from openrocket_env.viewer.render import class_name, rocket_svg, side_view_paths
from openrocket_env.viewer.trajectories import (
    agy_messages,
    claude_code_messages,
    halo_messages,
    submitted_design,
)


class SourceManifestError(ValueError):
    """Report invalid contents in a sources manifest."""


class LazyWorker:
    """Start one OpenRocket worker the first time a build needs it, and stop it when the build ends."""

    def __init__(self, app: Path) -> None:
        """Remember the app without starting it.

        Args:
            app: OpenRocket 24.12 app bundle, install folder or JAR.
        """
        self._app = app
        self._stack = ExitStack()
        self._helper: Any = None

    def __enter__(self) -> "LazyWorker":
        """Enter the build.

        Returns:
            This worker.
        """
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        """Stop the worker if it was started.

        Args:
            kind: The exception type, if the build failed.
            error: The exception, if the build failed.
            trace: Its traceback.
        """
        self._stack.close()

    @property
    def started(self) -> bool:
        """Report whether OpenRocket has been started."""
        return self._helper is not None

    def helper(self) -> Any:
        """Return the OpenRocket interface, starting the worker on first use.

        Returns:
            Interface from the active OpenRocket worker.
        """
        if self._helper is None:
            self._helper = self._stack.enter_context(open_worker(self._app))
        return self._helper


def _inside_directory(path: Path, directory: Path) -> bool:
    """Check whether a resolved path lies within a resolved directory.

    Args:
        path: A resolved source path.
        directory: The resolved directory to replace.

    Returns:
        Whether the directory contains the source path or is the source path.
    """
    if path.is_relative_to(directory):
        return True
    # Filesystem identity also catches aliases on a case-insensitive volume.
    return directory.is_dir() and any(
        parent.is_dir() and parent.samefile(directory) for parent in (path, *path.parents)
    )


def _protect_source_path(
    path: Path, label: str, replaced_directory: Path | None, replaced_files: tuple[Path, ...]
) -> None:
    """Reject any source that an export would replace.

    Args:
        path: The resolved source path.
        label: The source field to show in an error.
        replaced_directory: The resolved data directory, if set.
        replaced_files: The resolved static output paths.

    Raises:
        SourceManifestError: A source overlaps an output path.
    """
    if replaced_directory is not None and _inside_directory(path, replaced_directory):
        raise SourceManifestError(f"{label} must be outside the output data directory.")
    for destination in replaced_files:
        if path == destination or (path.is_file() and destination.is_file() and path.samefile(destination)):
            raise SourceManifestError(f"{label} overlaps a static output file.")


def _static_file_copies(out: Path) -> tuple[tuple[Path, Path], ...]:
    """Plan static file copies and protect the packaged assets.

    Args:
        out: The output folder.

    Returns:
        The packaged files and their output destinations.

    Raises:
        SourceManifestError: An output path overlaps a packaged file.
    """
    copies = tuple((asset, out / asset.name) for asset in STATIC_DIR.iterdir() if asset.is_file())
    replaced_directory = (out / "data").resolve()
    replaced_files = tuple(destination.resolve() for _, destination in copies)
    for asset, _ in copies:
        _protect_source_path(asset.resolve(), f"Packaged static file {asset.name}", replaced_directory, replaced_files)
    return copies


def _write_static_files(out: Path, copies: tuple[tuple[Path, Path], ...]) -> None:
    """Stage static assets, then replace the output names without following links.

    Args:
        out: The output folder.
        copies: The packaged files and their output destinations.
    """
    with TemporaryDirectory(prefix=".viewer-assets-", dir=out) as temp_dir:
        staging = Path(temp_dir)
        for asset, destination in copies:
            shutil.copyfile(asset, staging / destination.name)
        for _, destination in copies:
            (staging / destination.name).replace(destination)


def _read_source_json(path: Path) -> Any:
    """Read a viewer configuration file with unique JSON fields.

    Args:
        path: The configuration file.

    Returns:
        The decoded JSON value.

    Raises:
        SourceManifestError: The file is unreadable or contains invalid JSON.
    """
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    except (OSError, ValueError, RecursionError) as error:
        raise SourceManifestError(f"Invalid JSON file {path}. {error}") from error


def load_sources(
    path: Path, *, replaced_directory: Path | None = None, replaced_files: tuple[Path, ...] = ()
) -> list[dict[str, Any]]:
    """Read and check the sources file, resolving its paths.

    Args:
        path: The sources JSON file.
        replaced_directory: An output directory the exporter will replace.
        replaced_files: Static output files the exporter will replace.

    Returns:
        The source entries with absolute paths.

    Raises:
        ValueError: The manifest has an invalid entry, a repeated ID, or a path that overlaps an output.
    """
    path = path.resolve()
    if replaced_directory is not None:
        replaced_directory = replaced_directory.resolve()
    for destination in replaced_files:
        if destination.is_symlink() or (destination.exists() and not destination.is_file()):
            raise SourceManifestError(f"Static output destination must be a regular file: {destination}.")
    replaced_files = tuple(destination.resolve() for destination in replaced_files)
    _protect_source_path(path, "The sources manifest", replaced_directory, replaced_files)

    entries = _read_source_json(path)
    if not isinstance(entries, list):
        raise SourceManifestError("The sources file must contain a JSON list.")
    base = path.parent
    seen_ids: set[str] = set()
    for position, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise SourceManifestError(f"Source {position} must be a JSON object.")
        unknown_fields = entry.keys() - SOURCE_FIELDS
        if unknown_fields:
            fields = ", ".join(repr(key) for key in sorted(unknown_fields))
            raise SourceManifestError(f"Source {position}: unknown fields {fields}.")
        for key in ("id", "label", "harness"):
            if not isinstance(entry.get(key), str):
                raise SourceManifestError(f"Source {position}: {key} must be text.")
        if "provider" in entry and not isinstance(entry["provider"], str):
            raise SourceManifestError(f"Source {position}: provider must be text.")

        source_id = entry["id"]
        if not SOURCE_ID_PATTERN.fullmatch(source_id):
            raise SourceManifestError(
                f"Source {position}: id must start with an ASCII letter or digit. "
                "Use ASCII letters, digits, underscores, hyphens, and interior dots."
            )
        if WINDOWS_DEVICE_NAME.match(source_id):
            raise SourceManifestError(f"Source {position}: id uses a Windows device name.")
        id_key = source_id.casefold()
        if id_key in seen_ids:
            raise SourceManifestError(f"Duplicate source id: {source_id}.")
        seen_ids.add(id_key)

        harness = entry["harness"]
        if harness not in REQUIRED_SOURCE_PATHS:
            raise SourceManifestError(f"Source {source_id}: harness must be one of {', '.join(REQUIRED_SOURCE_PATHS)}.")
        for key in REQUIRED_SOURCE_PATHS[harness]:
            if key not in entry:
                raise SourceManifestError(f"Source {source_id}: {key} is required.")
        for key, kind in SOURCE_PATH_KINDS.items():
            if key not in entry:
                continue
            value = entry[key]
            if not isinstance(value, str) or not value:
                raise SourceManifestError(f"Source {source_id}: {key} must be a nonempty path.")
            resolved = (base / value).resolve()
            _protect_source_path(resolved, f"Source {source_id}: {key}", replaced_directory, replaced_files)
            required_file = key in ("instructions", "notes") or (key == "results" and harness == "halo")
            matches_kind = resolved.is_file() if kind == "file" else resolved.is_dir()
            if not matches_kind and (required_file or resolved.exists()):
                raise SourceManifestError(f"Source {source_id}: {key} must point to a {kind}.")
            if kind == "directory" and matches_kind and (replaced_directory is not None or replaced_files):
                for item in resolved.iterdir():
                    if item.suffix.casefold() == SOURCE_DIRECTORY_SUFFIXES[key]:
                        _protect_source_path(
                            item.resolve(),
                            f"Source {source_id}: {key}/{item.name}",
                            replaced_directory,
                            replaced_files,
                        )
            entry[key] = resolved
    return entries


def _instructions(path: Path | None) -> str | None:
    """Read a subagent instruction file without its front matter.

    Args:
        path: The agent's Markdown file, or None.

    Returns:
        The instructions, or None.

    Raises:
        SourceManifestError: The instructions file cannot be read as UTF-8.
    """
    if path is None:
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise SourceManifestError(f"Cannot read instructions file {path} as UTF-8. {error}") from error
    lines = text.splitlines(keepends=True)
    if lines and lines[0].rstrip() == "---":
        for index, line in enumerate(lines[1:], start=1):
            if line.rstrip() == "---":
                return "".join(lines[index + 1 :]).strip()
    return text.strip()


def _load_notes(path: Path | None, brief_ids: set[str]) -> dict[str, str]:
    """Read the optional text notes before replacing viewer output.

    Args:
        path: A JSON file that maps brief IDs to note text.
        brief_ids: The brief IDs that the viewer includes.

    Returns:
        The notes by brief ID, or an empty mapping for an omitted file.

    Raises:
        SourceManifestError: The file contains invalid JSON or notes with invalid keys or values.
    """
    if path is None:
        return {}
    notes = _read_source_json(path)
    if not isinstance(notes, dict) or not all(isinstance(value, str) for value in notes.values()):
        raise SourceManifestError(f"Notes file {path} must map brief IDs to text.")
    unknown_ids = notes.keys() - brief_ids
    if unknown_ids:
        names = ", ".join(repr(brief_id) for brief_id in sorted(unknown_ids))
        raise SourceManifestError(f"Notes file {path} contains unknown brief IDs {names}.")
    return notes


def downsample(times: list[float], keep: list[float], limit: int = MAX_SERIES_POINTS) -> list[int]:
    """Choose which samples of a flight to keep: evenly spaced ones plus the sample at each event.

    Args:
        times: Sample times in order.
        keep: Event times whose nearest sample must be kept.
        limit: Target number of evenly spaced samples.

    Returns:
        Sorted sample indices.
    """
    if len(times) <= limit:
        return list(range(len(times)))
    step = (len(times) - 1) / (limit - 1)
    chosen = {round(i * step) for i in range(limit)}
    for moment in keep:
        chosen.add(min(range(len(times)), key=lambda i: abs(times[i] - moment)))
    return sorted(chosen)


def read_series(path: Path, events: list[float]) -> tuple[dict[str, list[float | None]], tuple[float | None, ...]]:
    """Read one flight's CSV, keep the plotted columns, and find the first centre of gravity and pressure.

    Args:
        path: The flight CSV.
        events: Event times to keep when downsampling.

    Returns:
        (series by column, (centre of gravity, centre of pressure) in metres from the nose, or None each).
    """
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    def number(text: str | None) -> float | None:
        """Read a CSV cell as a number.

        Args:
            text: The cell.

        Returns:
            The value, or None when empty.
        """
        return float(text) if text not in (None, "") else None

    times = [number(r["time_s"]) or 0.0 for r in rows]
    kept = downsample(times, events)
    series = {
        column: [number(rows[i].get(column)) for i in kept] for column in PLOTTED_COLUMNS if rows and column in rows[0]
    }
    marks = next(
        ((number(r.get(CG_COLUMN)), number(r.get(CP_COLUMN))) for r in rows if r.get(CG_COLUMN) and r.get(CP_COLUMN)),
        (None, None),
    )
    return series, marks


def _brief_meta(brief: Brief) -> dict[str, Any]:
    """Pick the brief details the pages show.

    Args:
        brief: The brief.

    Returns:
        Title, contest, target and links.
    """
    source = brief["source"]
    return {
        "id": brief["brief_id"],
        "title": brief["title"],
        "family": brief["family"],
        "contest": source["contest"],
        "edition": source.get("edition"),
        "url": source.get("url"),
        "objective": brief["objective"],
        "units": brief.get("units_shown"),
    }


def complete_grade(folder: Path) -> bool:
    """Check that a saved grade has its result and a flight CSV for every flight it records.

    Args:
        folder: A <brief>.result/ folder.

    Returns:
        Whether the viewer can show the rollout from this folder without flying it.
    """
    result_path = folder / RESULT_FILE
    if not result_path.is_file():
        return False
    result = json.loads(result_path.read_text(encoding="utf-8"))
    return all((folder / f"flight-{f['condition_id']}.csv").is_file() for f in result.get("flights") or [])


def grade_marks(folder: Path) -> tuple[float | None, ...]:
    """Find the centre of gravity and pressure to mark on a saved grade's drawing, from its first flight that has them.

    Args:
        folder: A <brief>.result/ folder.

    Returns:
        (centre of gravity, centre of pressure) in metres from the nose, or None each.
    """
    result = json.loads((folder / RESULT_FILE).read_text(encoding="utf-8"))
    for flight in result.get("flights") or []:
        csv_path = folder / f"flight-{flight['condition_id']}.csv"
        if csv_path.is_file():
            marks = read_series(csv_path, [])[1]
            if marks != (None, None):
                return marks
    return (None, None)


def _grade(worker: LazyWorker, brief: Brief, text: str, cached: Path, regrade: bool) -> tuple[dict[str, Any], Path]:
    """Return the graded result for a submission, flying it when no complete saved grade exists.

    Args:
        worker: Starts OpenRocket when a flight is needed.
        brief: The brief.
        text: Submitted design JSON.
        cached: Folder holding (or to hold) result.json, design.ork and the flight CSVs.
        regrade: Fly again even when a saved grade exists.

    Returns:
        (result record, its folder).
    """
    if cached.exists() and regrade:
        shutil.rmtree(cached)
    if not complete_grade(cached):
        if cached.exists():
            shutil.rmtree(cached)
        cached.parent.mkdir(parents=True, exist_ok=True)
        evaluate(worker.helper(), brief, text, cached)
    return json.loads((cached / RESULT_FILE).read_text(encoding="utf-8")), cached


def _collect(
    source: dict[str, Any], brief: Brief, graded: Path, instructions: str | None
) -> tuple[list[dict[str, Any]], str | None, Path]:
    """Find a rollout's messages, its submitted design, and where its grade lives.

    Args:
        source: The source entry.
        brief: The brief.
        graded: Output folder for grades this build makes.
        instructions: The prepared transcript instructions, if set.

    Returns:
        (messages, design text or None, grade folder). Messages are empty when the source has no rollout for the
        brief.

    Raises:
        ValueError: If a transcript harness has no transcript reader.
    """
    brief_id = brief["brief_id"]
    target = graded / source["id"] / f"{brief_id}{RESULT_SUFFIX}"
    if source["harness"] in TRANSCRIPT_HARNESSES:
        transcript = source["transcripts"] / f"{brief_id}.jsonl"
        design_file = source["designs"] / f"{brief_id}.json"
        messages = []
        if transcript.exists():
            if instructions is None:
                instructions = _instructions(source.get("instructions"))
            if source["harness"] == "claude-code":
                messages = claude_code_messages(transcript, instructions)
            elif source["harness"] == "agy":
                messages = agy_messages(transcript, instructions, BRIEF_PROMPT.format(brief_id=brief_id))
            else:
                raise ValueError(f"no transcript reader for harness {source['harness']!r}")
        if not messages and not design_file.exists():
            return [], None, target
        saved = design_file.with_suffix(RESULT_SUFFIX)
        design = design_file.read_text(encoding="utf-8") if design_file.exists() else None
        return messages, design, saved if complete_grade(saved) else target
    results = source.setdefault("_results", json.loads(source["results"].read_text(encoding="utf-8")))
    row = next((r for r in results if r.get("id") == brief_id and r.get("samples")), None)
    if row is None:
        return [], None, target
    sample = row["samples"][0]
    messages = halo_messages(sample.get("trajectory") or {})
    found = submitted_design(messages)
    saved = source["graded"] / f"{brief_id}{RESULT_SUFFIX}" if source.get("graded") else None
    folder = saved if saved is not None and complete_grade(saved) else target
    return messages, found[1] if found else None, folder


def _drawing(worker: LazyWorker, folder: Path, graded: Path, marks: tuple[float | None, ...]) -> str | None:
    """Return a rollout's rocket drawing, reusing a saved one and drawing it only when missing.

    Args:
        worker: Starts OpenRocket when a drawing is needed.
        folder: The rollout's grade folder.
        graded: Output folder for grades this build makes; drawings made for them are saved beside them.
        marks: Centre of gravity and pressure in metres from the nose, or None each.

    Returns:
        The SVG, or None when no rocket was built.
    """
    saved = folder / ROCKET_DRAWING
    if saved.is_file():
        return saved.read_text(encoding="utf-8")
    ork = folder / DESIGN_FILE
    if not ork.exists():
        return None
    svg = rocket_svg(side_view_paths(worker.helper(), ork), *marks)
    # Saved grades given as sources are inputs: only grades this build made get the drawing written beside them.
    if folder.resolve().is_relative_to(graded.resolve()):
        saved.write_text(svg, encoding="utf-8")
    return svg


def _model_key() -> bytes:
    """Hash the code and settings that shape a 3D model, so a cached model is rebuilt when they change.

    Returns:
        The digest of the model builder, its constants (which pin the Sculta package) and the part-kind
        names it shares with the side view.
    """
    digest = hashlib.sha256()
    for source in (Path(model3d.__file__), Path(model3d_constants.__file__)):
        digest.update(source.read_bytes())
    # Only this function of render.py shapes a model, so changes to the side view keep the cache.
    digest.update(inspect.getsource(class_name).encode())
    return digest.digest()


def _can_model(app: Path) -> bool:
    """Check that npx and OpenRocket are both present, since a new model needs Sculta and the read design.

    Args:
        app: OpenRocket 24.12 app bundle, install folder or JAR.

    Returns:
        True when the build can make new 3D models.
    """
    if sculta_command() is None:
        print("npx was not found; rollouts without a cached 3D model get none.")
        return False
    try:
        runtime_paths(app)
    except FileNotFoundError:
        # Viewing the saved results needs only Python, so a missing app skips new models, not the build.
        print("OpenRocket was not found; rollouts without a cached 3D model get none.")
        return False
    return True


def _design_digest(ork: Path) -> bytes:
    """Hash a design file's content, not its zip timestamps.

    OpenRocket saves a design as a zip with the save time in it, so the raw bytes change each time the same design is
    saved again.

    Args:
        ork: The .ork file.

    Returns:
        The SHA-256 digest of each member's name and content, or of the raw bytes when the file is not a zip.
    """
    digest = hashlib.sha256()
    if not zipfile.is_zipfile(ork):
        digest.update(ork.read_bytes())
        return digest.digest()
    with zipfile.ZipFile(ork) as archive:
        for name in sorted(archive.namelist()):
            content = archive.read(name)
            digest.update(f"{name}\0{len(content)}\0".encode())
            digest.update(content)
    return digest.digest()


# The cache's own names: a folder for each model code, and a model, note or partial copy for each design.
_MODEL_FOLDER = re.compile(r"[0-9a-f]{16}")
_MODEL_FILE = re.compile(r"(?P<name>[0-9a-f]{64})\.(?:glb(?P<partial>\.partial)?|failed)")


class ModelCache:
    """Give each rollout its 3D model from the cache, and build only the missing ones.

    A model is keyed by the design's content and the model code, so a design saved again with the same content keeps
    its model. The models of one model code share a folder, so a change of the model code starts a new folder.
    `prune` removes the old folders and the models that this build did not use. Before the first new model, a check
    shows that Sculta runs. A design that Sculta rejects gets a `.failed` note beside the models, and later builds do
    not try it again until the model code changes. Other faults, a time-out included, write no note, so a later build
    tries the design again.
    """

    def __init__(self, folder: Path, app: Path) -> None:
        """Set up the cache.

        Args:
            folder: Folder that holds one folder of models for each model code.
            app: OpenRocket 24.12 app bundle, install folder or JAR, checked only when a model is missing.
        """
        self._root = folder
        self._app = app
        self._key = _model_key()
        self._folder = folder / self._key.hex()[:16]
        self._can_build: bool | None = None
        self._used: set[str] = set()

    def model(self, worker: LazyWorker, rollout: Path) -> Path | None:
        """Return a rollout's 3D model, building it with Sculta only when it is not cached.

        Args:
            worker: Starts OpenRocket when a model is built.
            rollout: The rollout's grade folder.

        Returns:
            The .glb file, or None when no rocket was built or the model could not be made.
        """
        ork = rollout / DESIGN_FILE
        if not ork.exists():
            return None
        try:
            name = hashlib.sha256(self._key + _design_digest(ork)).hexdigest()
        except (zipfile.BadZipFile, zlib.error, OSError, RuntimeError, EOFError) as error:
            # A damaged design file cannot be keyed, so it gets no model and the build goes on.
            # An encrypted member raises RuntimeError, and an unknown compression method raises its subclass
            # NotImplementedError. Python 3.11 releases before the overlapped-entries check raise EOFError for a
            # member that ends early.
            print(f"No 3D model for {rollout}: the design file could not be read: {error}")
            return None
        self._used.add(name)
        model = self._folder / f"{name}.glb"
        failed = self._folder / f"{name}.failed"
        if model.is_file():
            return model
        if failed.is_file():
            return None
        if self._can_build is None:
            self._can_build = self._check_build()
        if not self._can_build:
            return None
        try:
            helper = worker.helper()
        except Exception as error:
            # OpenRocket did not start, which is not the design's fault, so no `.failed` note is written.
            print(f"No new 3D models in this build: OpenRocket did not start: {error}")
            self._can_build = False
            return None
        try:
            parts = rocket_parts(helper, ork)
        except Exception as error:
            # OpenRocket could not read a design that it already flew, so the fault is in the run, not the design.
            print(f"No 3D model for {rollout}: OpenRocket could not read the design: {error}")
            return None
        try:
            script = sculta_script(parts)
        except Exception as error:
            # The script writer failed on these parts, which is a fault in the model code, not in the design.
            print(f"No 3D model for {rollout}: the Sculta script could not be written: {error}")
            return None
        try:
            write_model(script, model)
        except ScultaTimeoutError as error:
            # A busy machine can also cause a time-out, so no `.failed` note is written and a later build tries again.
            print(f"No 3D model for {rollout}: {error}")
            return None
        except ScultaUnavailableError as error:
            # Sculta itself cannot run, so the other rollouts would fail the same way; they use the cache only.
            print(f"No new 3D models in this build: {error}")
            self._can_build = False
            return None
        except RuntimeError as error:
            # Sculta ran and rejected the rocket, so the design itself cannot be modelled.
            self._mark_failed(rollout, failed, error)
            return None
        except Exception as error:
            # Any other fault is not known to come from the design, so a later build tries it again.
            print(f"No 3D model for {rollout}: {error}")
            return None
        return model

    def prune(self) -> None:
        """Remove the models of older model code, and the models and notes of designs that this build did not use.

        Only entries with the cache's own names are removed, so other files in the folder, such as the build's inputs,
        stay. A models folder that is a symlink is not pruned, because it points at a folder that the cache did not
        make.
        """
        if self._root.is_symlink() or not self._root.is_dir():
            return
        old = [
            entry
            for entry in self._root.iterdir()
            if entry != self._folder
            and entry.is_dir()
            and not entry.is_symlink()
            and _MODEL_FOLDER.fullmatch(entry.name)
        ]
        current = [] if self._folder.is_symlink() or not self._folder.is_dir() else list(self._folder.iterdir())
        # A stopped copy can leave a partial file beside a used model, so partial files always go.
        unused = [
            entry
            for entry in current
            if entry.is_file()
            and not entry.is_symlink()
            and (match := _MODEL_FILE.fullmatch(entry.name))
            and (match["partial"] or match["name"] not in self._used)
        ]
        for entry in old + unused:
            # Old models only take space, so an error that keeps one must not stop the build.
            with suppress(OSError):
                if entry.is_dir():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()

    def _check_build(self) -> bool:
        """Check that the build can make new models: npx and OpenRocket are present, and Sculta runs.

        Returns:
            True when the build can make new 3D models.
        """
        if not _can_model(self._app):
            return False
        try:
            check_sculta()
        except (RuntimeError, OSError) as error:
            # Sculta did not mesh a known-good part, or its temporary folder failed, so no design is at fault.
            print(f"No new 3D models in this build: {error}")
            return False
        return True

    def _mark_failed(self, rollout: Path, failed: Path, error: Exception) -> None:
        """Note that Sculta cannot model a design, so later builds skip it.

        A failed model leaves the rollout without a 3D view; the grade and drawing still stand.

        Args:
            rollout: The rollout's grade folder.
            failed: The `.failed` note for the design.
            error: Why Sculta could not model the design.
        """
        print(f"No 3D model for {rollout}: {error}")
        # The note only saves time in later builds, so a write error must not stop this build.
        with suppress(OSError):
            self._folder.mkdir(parents=True, exist_ok=True)
            failed.write_text(f"{error}\n", encoding="utf-8")


def build_rollout(
    worker: LazyWorker,
    source: dict[str, Any],
    brief: Brief,
    graded: Path,
    regrade: bool,
    notes: dict[str, str],
    *,
    instructions: str | None = None,
    models: ModelCache | None = None,
) -> tuple[dict[str, Any], str | None, Path | None] | None:
    """Grade, draw, model and describe one model's rollout on one brief.

    Args:
        worker: Starts OpenRocket when a flight, drawing or 3D model is needed.
        source: The source entry.
        brief: The brief.
        graded: Output folder for grades this build makes.
        regrade: Fly every design again.
        notes: Notes for this source by brief ID.
        instructions: The prepared transcript instructions, if set.
        models: The 3D model cache, or None to skip 3D models.

    Returns:
        (rollout record, rocket SVG or None, 3D model file or None), or None when the source has no rollout for the
        brief.
    """
    messages, design, folder = _collect(source, brief, graded, instructions)
    if not messages and design is None:
        return None
    rollout: dict[str, Any] = {
        "model": {"id": source["id"], "label": source["label"], "provider": source.get("provider")},
        "brief": _brief_meta(brief),
        "prompt": render_prompt(brief),
        "messages": messages,
        "note": notes.get(brief["brief_id"]),
        "design": design,
        "series": {},
        "model3d": False,
    }
    if design is None:
        rollout.update(status=NO_SUBMISSION_STATUS, quality=0.0, reward=0.0, solved=False, checks=[], flights=[])
        return rollout, None, None
    result, folder = _grade(worker, brief, design, folder, regrade and folder.is_relative_to(graded))
    for key in ("status", "issues", "checks", "facts", "flights", "score", "quality", "solved", "reward"):
        rollout[key] = result.get(key)
    marks: tuple[float | None, ...] = (None, None)
    for flight in result.get("flights") or []:
        csv_path = folder / f"flight-{flight['condition_id']}.csv"
        if csv_path.exists():
            times = [e["time_s"] for e in flight.get("events") or [] if e.get("time_s") is not None]
            series, found = read_series(csv_path, times)
            rollout["series"][flight["condition_id"]] = series
            if marks == (None, None):
                marks = found
    model = models.model(worker, folder) if models is not None else None
    rollout["model3d"] = model is not None
    return rollout, _drawing(worker, folder, graded, marks), model


def leaderboard(rollouts: dict[str, dict[str, dict[str, Any]]], sources: list[dict], briefs: list[Brief]) -> dict:
    """Summarise every model's rollouts and the model-by-brief grid.

    Args:
        rollouts: Rollout summaries by source ID, then brief ID.
        sources: The source entries, in the order given.
        briefs: Every brief.

    Returns:
        The index the leaderboard page reads.
    """
    models: list[dict[str, Any]] = []
    for source in sources:
        runs = list(rollouts.get(source["id"], {}).values())
        statuses: dict[str, int] = {}
        for run in runs:
            statuses[run["status"]] = statuses.get(run["status"], 0) + 1
        models.append(
            {
                "id": source["id"],
                "label": source["label"],
                "provider": source.get("provider"),
                "harness": source["harness"],
                "covered": len(runs),
                "mean_reward": statistics.fmean(r["reward"] or 0.0 for r in runs) if runs else None,
                "mean_quality": statistics.fmean(r["quality"] or 0.0 for r in runs) if runs else None,
                "solved": sum(1 for r in runs if r["solved"]),
                "legal_safe": statuses.get(COMPLETED_STATUS, 0),
                "statuses": statuses,
            }
        )
    total = len(briefs)
    models.sort(key=lambda m: (int(m["covered"]) < total, -float(m["mean_reward"] or 0.0)))
    return {
        "briefs": [_brief_meta(b) for b in briefs],
        "models": models,
        "total_briefs": total,
        "grid": rollouts,
    }


def build_site(sources_path: Path, out: Path, app: Path, regrade: bool = False, models: bool = True) -> dict[str, Any]:
    """Write the viewer for every rollout the sources list.

    Args:
        sources_path: The sources JSON file.
        out: Output folder (created; its data/ is replaced).
        app: OpenRocket 24.12 app bundle, install folder or JAR, started only when a flight, drawing or uncached 3D
            model is missing.
        regrade: Fly designs graded by an earlier build again (grades saved with the sources are always reused).
        models: Build a 3D model of each rocket. When npx or OpenRocket is missing, or Sculta does not run, only
            cached models are used.

    Returns:
        The leaderboard index.
    """
    data = out / "data"
    static_copies = _static_file_copies(out)
    static_destinations = tuple(destination for _, destination in static_copies)
    sources = load_sources(sources_path, replaced_directory=data, replaced_files=static_destinations)
    briefs = list_briefs()
    brief_ids = {brief["brief_id"] for brief in briefs}
    sources_with_metadata = [
        (source, _load_notes(source.get("notes"), brief_ids), _instructions(source.get("instructions")))
        for source in sources
    ]
    if data.exists():
        shutil.rmtree(data)
    (data / "rollouts").mkdir(parents=True)
    graded = out / "graded"
    model_cache = ModelCache(out / "models", app) if models else None
    summaries: dict[str, dict[str, dict[str, Any]]] = {}
    with LazyWorker(app) as worker:
        for source, notes, instructions in sources_with_metadata:
            folder = data / "rollouts" / source["id"]
            folder.mkdir(parents=True, exist_ok=True)
            for brief in briefs:
                built = build_rollout(
                    worker, source, brief, graded, regrade, notes, instructions=instructions, models=model_cache
                )
                if built is None:
                    continue
                rollout, svg, model = built
                brief_id = brief["brief_id"]
                if model is not None:
                    try:
                        shutil.copyfile(model, folder / f"{brief_id}.glb")
                    except OSError as error:
                        # A model that cannot be copied leaves the page without its 3D view; the rest still shows.
                        print(f"The 3D model for {source['id']} {brief_id} could not be copied: {error}")
                        model = None
                        rollout["model3d"] = False
                (folder / f"{brief_id}.json").write_text(json.dumps(rollout, allow_nan=False), encoding="utf-8")
                if svg is not None:
                    (folder / f"{brief_id}.svg").write_text(svg, encoding="utf-8")
                summaries.setdefault(source["id"], {})[brief_id] = {
                    key: rollout.get(key) for key in ("status", "quality", "reward", "solved")
                } | {"svg": svg is not None, "model3d": model is not None}
                print(f"{source['id']:24s} {brief_id:40s} {rollout['status']}")
        if not worker.started:
            print("Every rollout had a saved grade and drawing; OpenRocket was not started.")
    if model_cache is not None:
        model_cache.prune()
    index = leaderboard(summaries, sources, briefs)
    (data / "index.json").write_text(json.dumps(index, allow_nan=False), encoding="utf-8")
    _write_static_files(out, static_copies)
    return index
