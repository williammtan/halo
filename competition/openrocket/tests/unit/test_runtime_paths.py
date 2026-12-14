"""Check how the worker finds OpenRocket and Java in a macOS bundle, an install folder, or a bare JAR."""

from pathlib import Path

import pytest

from openrocket_env.constants.simulation import ENGINE_VERSION
from openrocket_env.simulator import runtime_paths

JAR = f"OpenRocket-{ENGINE_VERSION}.jar"


def _touch(path: Path) -> Path:
    """Create an empty file and its folders.

    Args:
        path: File to create.

    Returns:
        The same path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def test_macos_bundle_prefers_its_own_jre(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the bundle's JAR and JRE even when a machine-wide JAVA_HOME is set."""
    bundle = tmp_path / "OpenRocket.app"
    jar = _touch(bundle / "Contents/Resources/app/jar" / JAR)
    jvm = _touch(bundle / "Contents/Resources/jre.bundle/Contents/Home/lib/server/libjvm.dylib")
    other = _touch(tmp_path / "java/lib/server/libjvm.dylib").parents[2]
    monkeypatch.setenv("JAVA_HOME", str(other))
    assert runtime_paths(bundle) == (jar.resolve(), jvm.resolve())


def test_bare_jar_uses_java_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use JAVA_HOME's JVM for a bare JAR, as in the Linux image."""
    jar = _touch(tmp_path / "opt/openrocket" / JAR)
    jvm = _touch(tmp_path / "java/lib/server/libjvm.so")
    monkeypatch.setenv("JAVA_HOME", str(tmp_path / "java"))
    assert runtime_paths(jar) == (jar.resolve(), jvm)


def test_install_folder_falls_back_to_its_jre(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Find the JAR anywhere in an install folder and use its own JRE when JAVA_HOME is unset."""
    monkeypatch.delenv("JAVA_HOME", raising=False)
    folder = tmp_path / "OpenRocket"
    jar = _touch(folder / "jar" / JAR)
    jvm = _touch(folder / "jre/lib/server/libjvm.so")
    assert runtime_paths(folder) == (jar.resolve(), jvm.resolve())


def test_missing_pieces_are_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Explain a missing JAR or JVM instead of failing inside JPype."""
    monkeypatch.delenv("JAVA_HOME", raising=False)
    with pytest.raises(FileNotFoundError, match="JAR not found"):
        runtime_paths(tmp_path)
    jar = _touch(tmp_path / JAR)
    with pytest.raises(FileNotFoundError, match="JAVA_HOME"):
        runtime_paths(jar)
