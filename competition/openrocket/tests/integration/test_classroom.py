"""Run the CLI against the real macOS OpenRocket app bundle."""

import json
import math
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile, is_zipfile

import pytest

from openrocket_env.constants.egg_payload import (
    EGG_LIFTOFF_LIMIT_KG,
    EGG_PAYLOAD_KIT,
    EGG_PAYLOAD_POSITION,
    EGG_PAYLOAD_POSITIONS_M,
    FIXED_EGG_PAYLOAD_CONFIGURATIONS,
    FIXED_EGG_PAYLOAD_KIT,
)
from openrocket_env.constants.kit import FIXTURE, NATIVE_PRESET_TASK, STARTER_TASK
from openrocket_env.constants.native_presets import (
    NATIVE_PRESET_CATALOG,
    NATIVE_PRESET_COMPONENTS,
    NATIVE_PRESET_CONFIGURATIONS,
    NATIVE_PRESET_FIXTURES,
    NATIVE_PRESET_KIT,
)
from openrocket_env.constants.simulation import DEFAULT_APP
from openrocket_env.flight_table import load_flight_table

ROOT = Path(__file__).resolve().parents[2]
APP = Path(os.environ.get("OPENROCKET_APP", DEFAULT_APP)).resolve()
STANDARD = {"recovery_canopy": "nylon-canopy", "shock_cord": "round-cord"}
FILM = {"recovery_canopy": "film-canopy", "shock_cord": "round-cord"}
FLAT = {"recovery_canopy": "nylon-canopy", "shock_cord": "flat-cord"}


def _design_xml(path: Path) -> ET.Element:
    """Read the XML from either OpenRocket's zip archive or its XML form.

    Args:
        path: OpenRocket artifact to inspect.

    Returns:
        The native design's XML root element.
    """
    if is_zipfile(path):
        with ZipFile(path) as archive:
            return ET.fromstring(archive.read("rocket.ork"))
    return ET.parse(path).getroot()


def _attempt(
    parts: dict[str, str],
    out: Path,
    status: str = "completed",
    project: Path = ROOT,
    *,
    score: bool = False,
    task: Path | None = STARTER_TASK,
) -> dict:
    """Run a new CLI process so each attempt gets a new JVM.

    Args:
        parts: Kit choices to send through standard input.
        out: New output path for the attempt.
        status: Expected status in the result.
        project: Checkout to run, or an isolated copy for failure tests.
        score: Include the altitude reward in the run record.
        task: Override the default CLI task.

    Returns:
        The result parsed from stdout and matched against the saved record.
    """
    command = [sys.executable, "-B", "-m", "openrocket_env", "run", "--out", str(out), "--openrocket-app", str(APP)]
    if score:
        command.append("--score")
    if task is not None:
        command.extend(["--task", str(task)])
    outcome = subprocess.run(
        command,
        cwd=project,
        input=json.dumps({"parts": parts}),
        capture_output=True,
        timeout=30,
        text=True,
        check=False,
    )
    assert outcome.returncode == (0 if status == "completed" else 1), outcome.stdout + outcome.stderr
    result = json.loads(outcome.stdout)
    assert result == json.loads((out / "result.json").read_text())
    assert result["status"] == status, result
    return result


@pytest.fixture
def fixture_project(tmp_path: Path) -> Path:
    """Isolate failure tests from the shipped classroom fixture."""
    project = tmp_path / "fixture-copy"
    shutil.copytree(FIXTURE.parent.parent, project / "openrocket_env", ignore=shutil.ignore_patterns("__pycache__"))
    return project


def test_simulate_all_approved_designs_reopen_and_replay(tmp_path: Path, openrocket: Any) -> None:
    """Simulate each configuration, reopen the artifacts, and replay the baseline."""
    targets = [
        ("standard", STANDARD, "Ripstop nylon", "Elastic cord (round 2mm, 1/16 in)"),
        ("film", FILM, "Polyethylene film, HDPE, 1.0 mil, bare", "Elastic cord (round 2mm, 1/16 in)"),
        ("flat", FLAT, "Ripstop nylon", "Elastic, flat, 1/8 in. width"),
        ("replay", STANDARD, "Ripstop nylon", "Elastic cord (round 2mm, 1/16 in)"),
    ]
    altitudes = {}
    flight_table = load_flight_table()
    for label, parts, _, _ in targets:
        result = _attempt(parts, tmp_path / label)
        altitude = result["peak_altitude_m"]
        assert result["parts"] == parts
        assert math.isfinite(altitude)
        assert altitude > 0
        assert altitude == pytest.approx(flight_table[tuple(sorted(parts.items()))], abs=1e-6, rel=0)
        assert result["warnings"] == []
        altitudes[label] = altitude
    assert altitudes["standard"] == pytest.approx(altitudes["replay"], abs=1e-6, rel=0)
    assert altitudes["standard"] != altitudes["film"]
    assert altitudes["standard"] != altitudes["flat"]

    reader = openrocket
    for label, _, canopy, cord in targets:
        design = tmp_path / label / "design.ork"
        doc = reader.load_doc(design)
        rocket = doc.getRocket()
        assert str(rocket.getName()) == "OpenRocket classroom starter"
        assert doc.getSimulationCount() == 1
        stored = doc.getSimulation(0).getSimulatedData()
        assert float(stored.getMaxAltitude()) == pytest.approx(altitudes[label], abs=0.001, rel=0)
        for name, material in [("Parachute", canopy), ("Shock cord", cord)]:
            component = reader.get_component_named(rocket, name)
            assert str(component.getMaterial().getName()) == material
        xml = _design_xml(design)
        motors = xml.findall("./rocket//motor")
        assert len(motors) == 1
        assert motors[0].findtext("manufacturer") == "Estes"
        assert motors[0].findtext("designation") == "A8"
        assert float(motors[0].findtext("delay", "")) == 3.0
        assert [component.findtext("name") for component in xml.findall("./rocket//masscomponent")] == ["Wadding"]


def test_native_fixtures_replay_the_cached_flights(tmp_path: Path) -> None:
    """Replay the fixed native assemblies and score a submitted design through the CLI."""
    export = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "halo_integration.export_flights",
            "--openrocket-app",
            str(APP),
            "--kit",
            NATIVE_PRESET_KIT,
        ],
        cwd=ROOT,
        capture_output=True,
        timeout=180,
        text=True,
        check=False,
    )
    assert export.returncode == 0, export.stderr
    flights = json.loads(export.stdout)["flights"]
    cached = load_flight_table(kit=NATIVE_PRESET_KIT)
    catalog = json.loads(NATIVE_PRESET_CATALOG.read_text())
    names = set()
    with ZipFile(NATIVE_PRESET_FIXTURES) as fixtures:
        for flight in flights:
            parts = flight["parts"]
            altitude = cached[tuple(sorted(parts.items()))]
            assert flight["peak_altitude_m"] == pytest.approx(altitude, abs=1e-6, rel=0)
            member = "/".join(parts[slot] for slot in NATIVE_PRESET_COMPONENTS) + ".ork"
            names.add(member)
            with ZipFile(BytesIO(fixtures.read(member))) as design_file:
                design = ET.fromstring(design_file.read("rocket.ork"))
            presets = {preset.attrib["type"]: preset.attrib for preset in design.findall("./rocket//preset")}
            expected = {"BODY_TUBE": catalog["reference_body"]}
            expected.update({slot.upper(): catalog["slots"][slot][part] for slot, part in parts.items()})
            assert set(presets) == set(expected)
            for component_type, option in expected.items():
                assert presets[component_type]["manufacturer"] == option["manufacturer"]
                assert presets[component_type]["partno"] == option["part_number"]
                assert presets[component_type]["digest"] == option["digest"]
            motors = design.findall("./rocket//motor")
            assert len(motors) == 1
            assert motors[0].findtext("manufacturer") == "Estes"
            assert motors[0].findtext("designation") == "A8"
            assert float(motors[0].findtext("delay", "")) == 3.0
            assert [component.findtext("name") for component in design.findall("./rocket//masscomponent")] == [
                "Wadding"
            ]
        assert len(names) == 132
        assert names == set(fixtures.namelist())

    parts = NATIVE_PRESET_CONFIGURATIONS[-1]
    out = tmp_path / "native-presets"
    result = _attempt(parts, out, score=True, task=NATIVE_PRESET_TASK)
    assert result["kit"] == NATIVE_PRESET_KIT
    assert result["preset_catalog_sha256"]
    assert result["peak_altitude_m"] == pytest.approx(cached[tuple(sorted(parts.items()))], abs=1e-6, rel=0)
    assert result["reward"] == pytest.approx(1 / (1 + abs(90 - result["peak_altitude_m"])))
    with ZipFile(out / "design.ork") as saved:
        assert any(member.startswith("decals/") for member in saved.namelist())


def test_fixed_egg_payload_uses_the_middle_flights(tmp_path: Path) -> None:
    """Match the complete middle flight table and inspect the default CLI artifact."""
    archived = load_flight_table(kit=EGG_PAYLOAD_KIT)
    cached = load_flight_table(kit=FIXED_EGG_PAYLOAD_KIT)
    assert cached == {
        tuple(choice for choice in key if choice[0] != EGG_PAYLOAD_POSITION): altitude
        for key, altitude in archived.items()
        if (EGG_PAYLOAD_POSITION, "middle") in key
    }
    parts = FIXED_EGG_PAYLOAD_CONFIGURATIONS[0]
    out = tmp_path / "fixed-payload"
    result = _attempt(parts, out, score=True, task=None)
    assert result["kit"] == FIXED_EGG_PAYLOAD_KIT
    assert result["fixed_payload_position"] == "middle"
    assert 0.12 < result["liftoff_mass_kg"] <= EGG_LIFTOFF_LIMIT_KG
    assert result["peak_altitude_m"] == pytest.approx(cached[tuple(sorted(parts.items()))], abs=1e-6, rel=0)
    design = _design_xml(out / "design.ork")
    assert len(design.findall("./rocket/subcomponents/stage")) == 1
    (motor,) = design.findall("./rocket//motor")
    assert motor.findtext("manufacturer") == "Estes"
    assert motor.findtext("designation") == "D12"
    assert float(motor.findtext("delay", "")) == 3.0
    (tube,) = design.findall("./rocket//bodytube")
    (payload,) = [
        component
        for component in tube.findall("subcomponents/masscomponent")
        if component.findtext("name") == "Two eggs"
    ]
    assert float(payload.findtext("mass", "")) == 0.12
    (placement,) = payload.findall("axialoffset")
    offset = EGG_PAYLOAD_POSITIONS_M["middle"]
    assert placement.attrib["method"] == "top"
    assert float(placement.text or "") == pytest.approx(offset)
    assert 0 <= offset <= float(tube.findtext("length", "")) - float(payload.findtext("packedlength", ""))
    inner_radius = float(tube.findtext("radius", "")) - float(tube.findtext("thickness", ""))
    assert float(payload.findtext("packedradius", "")) <= inner_radius


def test_simulation_failure_keeps_the_built_artifact(tmp_path: Path, fixture_project: Path) -> None:
    """Retain a design and report a simulator failure from an isolated fixture."""
    document = _design_xml(FIXTURE)
    for parent in document.iter():
        for motor in parent.findall("motor"):
            parent.remove(motor)
    fixture = fixture_project / "openrocket_env" / "data" / FIXTURE.name
    with ZipFile(FIXTURE) as source, ZipFile(fixture, "w") as copy:
        copy.writestr("rocket.ork", ET.tostring(document, encoding="utf-8"))
        for member in source.namelist():
            if member.startswith("decals/"):
                copy.writestr(member, source.read(member))

    out = tmp_path / "attempt"
    result = _attempt(STANDARD, out, "simulation_failed", project=fixture_project, score=True)
    assert result["peak_altitude_m"] is None
    assert result["reward"] is None
    assert result["error"]
    assert (out / result["design"]).is_file()


def test_scored_attempt_uses_the_openrocket_result(tmp_path: Path) -> None:
    """Record the reward from a real one-shot simulation in the CLI result."""
    result = _attempt(STANDARD, tmp_path / "scored", score=True)
    assert result["target_peak_altitude_m"] == 50.0
    assert result["altitude_error_m"] == pytest.approx(1.05382008139654, abs=1e-6)
    assert result["reward"] == pytest.approx(0.48689757, abs=1e-6)


def test_java_worker_error_keeps_the_attempt_record(tmp_path: Path, fixture_project: Path) -> None:
    """Record a Java load error after OpenRocket closes the JVM."""
    fixture = fixture_project / "openrocket_env" / "data" / FIXTURE.name
    fixture.write_bytes(b"Damaged fixture for worker error test.\n")

    result = _attempt(STANDARD, tmp_path / "attempt", "worker_error", project=fixture_project)
    assert "RocketLoadException" in result["error"]
    assert result["design"] is None
    assert result["peak_altitude_m"] is None
