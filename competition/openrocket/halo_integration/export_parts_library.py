"""Export the pinned OpenRocket Parts Library identities and visible fields."""

import json
import os
import re
from argparse import ArgumentParser
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from openrocket_env.constants.catalog import CATALOG_FIELDS_MEMBER
from openrocket_env.constants.native_presets import OPENROCKET_PARTS_LIBRARY_SHA256, OPENROCKET_PRESETS
from openrocket_env.constants.simulation import DEFAULT_APP, ENGINE_VERSION
from openrocket_env.simulator import open_worker


def _field_definition(key: Any) -> dict[str, str]:
    """Return the Parts Library label and base unit for a column.

    Args:
        key: OpenRocket preset property key.

    Returns:
        The property key, displayed label, and base unit if applicable.
    """
    name = str(key.getName())
    label = "Part Number" if name == "PartNo" else re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
    field = {"key": name, "label": label}
    unit_group = key.getUnitGroup()
    if unit_group is not None:
        unit = str(unit_group.getSIUnit().getUnit())
        if unit.strip():
            field["unit"] = unit
    return field


def _field_value(preset: Any, key: Any) -> bool | float | int | str:
    """Convert a displayed preset value to a JSON scalar in its base unit.

    Args:
        preset: OpenRocket preset containing the field.
        key: The field to read.

    Returns:
        The visible scalar value.
    """
    value = preset.get(key)
    kind = str(key.getType().getSimpleName())
    if kind == "Boolean":
        return bool(value)
    if kind == "Double":
        return float(value)
    if kind == "Integer":
        return int(value)
    return str(value)


def _export_details(core: Any, presets: dict[str, Any], output: Path) -> None:
    """Write the visible catalog columns alongside the existing preset IDs.

    Args:
        core: OpenRocket Java package.
        presets: The indexed Java preset records.
        output: New ZIP file to write.
    """
    columns = {str(kind.name()): list(kind.getDisplayedColumns()) for kind in core.preset.ComponentPreset.Type.values()}
    fields = {name: [_field_definition(key) for key in keys] for name, keys in columns.items()}
    rows = {
        preset_id: {
            str(key.getName()): _field_value(preset, key)
            for key in columns[str(preset.getType().name())]
            if preset.has(key)
        }
        for preset_id, preset in presets.items()
    }
    payload = {
        "openrocket_version": ENGINE_VERSION,
        "parts_library_sha256": OPENROCKET_PARTS_LIBRARY_SHA256,
        "fields": fields,
        "presets": rows,
    }
    content = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    with ZipFile(output, "x") as archive:
        archive.writestr(ZipInfo(CATALOG_FIELDS_MEMBER), content, compress_type=ZIP_DEFLATED, compresslevel=9)


def main() -> None:
    """Write preset identities or displayed fields to a new catalog archive.

    Raises:
        FileExistsError: The requested output already exists.
        RuntimeError: The OpenRocket worker lacks an active runtime.
        ValueError: The read-only fields do not match the pinned identities.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--details", action="store_true", help="Export the displayed fields for the pinned identities.")
    parser.add_argument("--openrocket-app", type=Path, default=Path(os.environ.get("OPENROCKET_APP", DEFAULT_APP)))
    args = parser.parse_args()
    with open_worker(args.openrocket_app) as helper:
        core = helper.openrocket_core
        if core is None:
            raise RuntimeError("Start the OpenRocket worker before exporting the Parts Library.")
        legacy = core.preset.ComponentPreset.LEGACY
        rows = [
            (
                {
                    "type": str(preset.getType().name()),
                    "manufacturer": str(preset.getManufacturer().getSimpleName()),
                    "part_number": str(preset.getPartNo()),
                    "digest": str(preset.getDigest()),
                    "legacy": bool(preset.has(legacy) and preset.get(legacy)),
                },
                preset,
            )
            for preset in core.startup.Application.getComponentPresetDao().listAll()
        ]
        rows.sort(key=lambda row: tuple(row[0].values()))
        parts = {f"preset-{index:04d}": row[0] for index, row in enumerate(rows, 1)}
        if args.details:
            if parts != OPENROCKET_PRESETS:
                raise ValueError("The application Parts Library differs from the pinned preset identities.")
            _export_details(core, {part_id: row[1] for part_id, row in zip(parts, rows, strict=True)}, args.out)
            return
    payload = {"openrocket_version": ENGINE_VERSION, "presets": parts}
    with ZipFile(args.out, "x", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr("presets.json", json.dumps(payload, separators=(",", ":")))


if __name__ == "__main__":
    main()
