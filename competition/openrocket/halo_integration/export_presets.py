"""Rebuild the classroom fixtures from their exact OpenRocket Parts Library presets."""

import json
import os
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from openrocket_env.constants.kit import FIXTURE
from openrocket_env.constants.native_presets import (
    NATIVE_PRESET_CATALOG,
    NATIVE_PRESET_COMPONENTS,
    NATIVE_PRESET_CONFIGURATIONS,
)
from openrocket_env.constants.simulation import DEFAULT_APP
from openrocket_env.simulator import open_worker


def main() -> None:
    """Save each preset combination as a fresh OpenRocket fixture.

    Raises:
        FileExistsError: The requested output already exists.
        KeyError: The app cannot find an exact recorded preset.
        RuntimeError: The worker is inactive or a preset has the wrong type.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--openrocket-app", type=Path, default=Path(os.environ.get("OPENROCKET_APP", DEFAULT_APP)))
    args = parser.parse_args()
    catalog = json.loads(NATIVE_PRESET_CATALOG.read_text(encoding="utf-8"))
    with (
        open_worker(args.openrocket_app) as helper,
        TemporaryDirectory() as directory,
        ZipFile(args.out, "x", compression=ZIP_DEFLATED) as archive,
    ):
        core = helper.openrocket_core
        if core is None:
            raise RuntimeError("Start the OpenRocket worker before exporting the fixtures.")
        dao = core.startup.Application.getComponentPresetDao()
        native = {
            (str(preset.getManufacturer().getSimpleName()), str(preset.getPartNo()), str(preset.getDigest())): preset
            for preset in dao.listAll()
        }
        reference = catalog["reference_body"]
        body_preset = native[reference["manufacturer"], reference["part_number"], reference["digest"]]
        base = helper.load_doc(FIXTURE)
        body = helper.get_component_named(base.getRocket(), "Body tube")
        if body.getPresetType() != body_preset.getType():
            raise RuntimeError("The native reference body preset has an unexpected type.")
        body.loadPreset(body_preset)
        body.setName("Body tube")
        base_path = Path(directory) / "base.ork"
        helper.save_doc(base_path, base)

        for parts in NATIVE_PRESET_CONFIGURATIONS:
            document = helper.load_doc(base_path)
            for slot, component_name in NATIVE_PRESET_COMPONENTS.items():
                option = catalog["slots"][slot][parts[slot]]
                preset = native[option["manufacturer"], option["part_number"], option["digest"]]
                component = helper.get_component_named(document.getRocket(), component_name)
                if component.getPresetType() != preset.getType():
                    raise RuntimeError(f"The native preset for {slot} has an unexpected type.")
                component.loadPreset(preset)
            design = Path(directory) / "variant.ork"
            helper.save_doc(design, document)
            name = "/".join(parts[slot] for slot in NATIVE_PRESET_COMPONENTS) + ".ork"
            archive.writestr(name, design.read_bytes())


if __name__ == "__main__":
    main()
