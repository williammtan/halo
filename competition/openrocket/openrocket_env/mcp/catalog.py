"""Read component definitions and stock records from the pinned catalog."""

import json
from functools import cache
from typing import Any
from zipfile import ZipFile

from openrocket_env.constants.catalog import (
    CATALOG_FIELDS_ARCHIVE,
    CATALOG_FIELDS_MEMBER,
    CATALOG_PAGE_SIZE,
    EDITOR_CATALOG,
    EDITOR_CONTROL_DESCRIPTIONS,
    EDITOR_ROOT_ID,
    EDITOR_SELECTION_ID,
    PRESET_IDENTITY_FIELD_KEYS,
)
from openrocket_env.constants.editor_controls import EDITOR_CONTROL_PRESET_TYPES
from openrocket_env.constants.native_presets import (
    OPENROCKET_PARTS_LIBRARY_SHA256,
    OPENROCKET_PRESET_IDS_BY_TYPE,
    OPENROCKET_PRESETS,
)
from openrocket_env.constants.simulation import ENGINE_VERSION


@cache
def _details() -> dict[str, Any]:
    """Load the field snapshot after checking its release and preset IDs.

    Returns:
        The versioned catalog field definitions and values.

    Raises:
        ValueError: The snapshot does not match the pinned catalog.
    """
    with ZipFile(CATALOG_FIELDS_ARCHIVE) as archive:
        snapshot = json.loads(archive.read(CATALOG_FIELDS_MEMBER))
    if (
        snapshot["openrocket_version"] != ENGINE_VERSION
        or snapshot["parts_library_sha256"] != OPENROCKET_PARTS_LIBRARY_SHA256
        or snapshot["presets"].keys() != OPENROCKET_PRESETS.keys()
    ):
        raise ValueError("The Parts Library field snapshot does not match the pinned catalog.")
    return snapshot


def _identity(preset_id: str) -> dict[str, str]:
    """Return the public identity of one preset.

    Args:
        preset_id: Stable ID from the pinned Parts Library.

    Returns:
        The ID, part type, and displayed name.
    """
    record = OPENROCKET_PRESETS[preset_id]
    return {
        "id": preset_id,
        "type": record["type"],
        "name": f"{record['manufacturer']} {record['part_number']}",
    }


def lookup_presets(preset_ids: list[str]) -> dict[str, Any]:
    """Look up the names of stock presets by ID.

    Args:
        preset_ids: Stable preset IDs.

    Returns:
        Matching parts and unknown IDs in request order.
    """
    unique_ids = dict.fromkeys(preset_ids)
    return {
        "presets": [_identity(preset_id) for preset_id in unique_ids if preset_id in OPENROCKET_PRESETS],
        "unknown_ids": [preset_id for preset_id in unique_ids if preset_id not in OPENROCKET_PRESETS],
    }


@cache
def _editor_catalog() -> dict[str, Any]:
    """Load the component menu, parent rules, and field labels for the pinned release.

    Returns:
        The editor snapshot keyed by its catalog sections.

    Raises:
        ValueError: The snapshot does not match the release or editor controls.
    """
    snapshot = json.loads(EDITOR_CATALOG.read_text(encoding="utf-8"))
    components = snapshot["components"]
    types = {key: entry["preset_type"] for key, entry in components.items()}
    direct_children = snapshot["direct_children"]
    if (
        snapshot["openrocket_version"] != ENGINE_VERSION
        or types != EDITOR_CONTROL_PRESET_TYPES
        or components.keys() != EDITOR_CONTROL_DESCRIPTIONS.keys()
        or direct_children.keys() != components.keys() | {EDITOR_ROOT_ID}
        or any(set(children) - components.keys() for children in direct_children.values())
    ):
        raise ValueError("The editor snapshot does not match the pinned component controls.")
    return snapshot


def _allowed_children(parent: str) -> list[str]:
    """Read the types that can attach directly to the selected parent.

    Args:
        parent: The root or an editor component ID.

    Returns:
        Allowed child component IDs in editor order.

    Raises:
        ValueError: The parent component is unknown.
    """
    direct_children = _editor_catalog()["direct_children"]
    if parent not in direct_children:
        raise ValueError("Unknown parent component. Choose an editor component ID or rocket.")
    return direct_children[parent]


def list_components(parent: str | None = None) -> dict[str, Any]:
    """List editor component families, optionally under a direct parent.

    Args:
        parent: The root or an editor component ID. Omit to browse all families.

    Returns:
        The pinned release and the available component definitions.

    Raises:
        ValueError: The parent component is unknown.
    """
    components = _editor_catalog()["components"]
    available = EDITOR_CONTROL_PRESET_TYPES if parent is None else _allowed_children(parent)
    return {
        "version": ENGINE_VERSION,
        "components": [
            {
                "id": component,
                "name": components[component]["name"],
                "description": EDITOR_CONTROL_DESCRIPTIONS[component],
            }
            for component in available
        ],
    }


def _preset_type(component: str) -> str | None:
    """Find the Parts Library group used by a component.

    Args:
        component: Editor component key.

    Returns:
        The Parts Library type, or None for an editor-only component.

    Raises:
        ValueError: The editor does not have this component.
    """
    if component not in EDITOR_CONTROL_PRESET_TYPES:
        raise ValueError("Unknown editor component.")
    return EDITOR_CONTROL_PRESET_TYPES[component]


def check_placement(component: str, parent: str) -> None:
    """Check whether one component type can attach directly to another.

    Args:
        component: Child editor component key.
        parent: Parent editor component key or root ID.

    Raises:
        ValueError: The parent is unknown or cannot accept the child.
    """
    if component not in _allowed_children(parent):
        raise ValueError(f"Cannot add {component} directly under {parent}.")


def _editor_selection(component: str, preset_type: str | None) -> dict[str, str]:
    """Describe the built-in selection that does not use a stock preset.

    Args:
        component: Editor component key.
        preset_type: The component's Parts Library type, if present.

    Returns:
        An editor selection with its display name and stable ID.
    """
    name = "Custom" if preset_type is not None else _editor_catalog()["components"][component]["editor_name"]
    return {"id": EDITOR_SELECTION_ID, "name": name, "kind": "editor"}


def list_variants(component: str, offset: int = 0, parent: str | None = None) -> dict[str, Any]:
    """List the built-in selection and one page of stock presets for a component.

    Args:
        component: Editor component key.
        offset: Stock preset offset returned by the previous call.
        parent: The proposed direct parent, when browsing a specific placement.

    Returns:
        The component's selections and the next page offset.

    Raises:
        ValueError: The component, placement, or offset is invalid.
    """
    preset_type = _preset_type(component)
    if parent is not None:
        check_placement(component, parent)
    ids = OPENROCKET_PRESET_IDS_BY_TYPE[preset_type] if preset_type is not None else []
    if not 0 <= offset <= len(ids):
        raise ValueError("The page offset is outside this component's Parts Library.")
    choices = [_editor_selection(component, preset_type)] if offset == 0 else []
    end = offset + CATALOG_PAGE_SIZE - len(choices)
    choices.extend({**_identity(preset_id), "kind": "preset"} for preset_id in ids[offset:end])
    return {
        "component": component,
        "variants": choices,
        "next_offset": end if end < len(ids) else None,
    }


def get_properties(component: str, variant_id: str) -> dict[str, Any]:
    """Read the property metadata for one selected editor variant or stock preset.

    Args:
        component: Editor component key.
        variant_id: A variant ID from that component.

    Returns:
        The selection and either editor panel labels or public Parts Library fields.

    Raises:
        ValueError: The component does not offer the variant.
    """
    preset_type = _preset_type(component)
    editor = _editor_catalog()["components"][component]
    if variant_id == EDITOR_SELECTION_ID:
        fields = {label: {"label": label} for label in editor["fields"]}
        if preset_type is not None:
            for field in _details()["fields"][preset_type]:
                if field["key"] not in PRESET_IDENTITY_FIELD_KEYS:
                    fields[field["label"]] = dict(field)
        return {
            "component": component,
            "variant": _editor_selection(component, preset_type),
            "fields": list(fields.values()),
            "editor_panels": list(editor["panels"]),
        }

    record = OPENROCKET_PRESETS.get(variant_id)
    if preset_type is None or record is None or record["type"] != preset_type:
        raise ValueError("This component does not offer that preset.")
    snapshot = _details()
    values = snapshot["presets"][variant_id]
    fields = [
        {**field, "value": values[field["key"]]} for field in snapshot["fields"][preset_type] if field["key"] in values
    ]
    return {
        "component": component,
        "variant": {**_identity(variant_id), "kind": "preset"},
        "fields": fields,
        "editor_panels": list(editor["panels"]),
        "editor_fields": list(editor["fields"]),
    }
