"""Edit an isolated structural draft and commit an existing classroom selection."""

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from typing import Any

from openrocket_env.constants.catalog import EDITOR_ROOT_ID
from openrocket_env.constants.egg_payload import (
    EGG_PAYLOAD_BODY_PRESET_ID,
    EGG_PAYLOAD_MASS_KG,
    FIXED_EGG_PAYLOAD_KIT,
    FIXED_EGG_SLOT_PARENTS,
)
from openrocket_env.constants.interactive import CLASSROOM_MOTOR_MARKER, DRAFT_PARENT_TYPES
from openrocket_env.mcp.catalog import check_placement, get_properties
from openrocket_env.tasks import Task, validate_submission


@dataclass(frozen=True)
class _Component:
    """Identify a staged component choice and its direct parent."""

    id: str
    component: str
    variant_id: str
    parent_id: str


class ClassroomDraft:
    """Keep component selections for one editing session in memory."""

    def __init__(self, task: Task) -> None:
        """Start an empty draft for the fixed-payload classroom task.

        Args:
            task: Trusted task with its existing classroom inventory.

        Raises:
            ValueError: The task is outside the supported classroom family.
        """
        if task["kit"] != FIXED_EGG_PAYLOAD_KIT:
            raise ValueError("Interactive drafts require a fixed two-egg classroom task.")
        self._task = task
        self._components: dict[str, _Component] = {}
        self._next_id = 1
        self._motor: str | None = None
        self._finished = False

    def get_draft(self) -> dict[str, Any]:
        """Read the current draft and its readiness.

        Returns:
            The current selections, fixed payload, and validation status.
        """
        return {
            "root_id": EDITOR_ROOT_ID,
            "payload": {"mass_kg": EGG_PAYLOAD_MASS_KG, "fixed": True},
            "motor": self._motor,
            "components": [asdict(node) for node in self._components.values()],
            "finished": self._finished,
            **self._feedback(),
        }

    def add_component(self, parent_id: str, component: str, variant_id: str) -> dict[str, Any]:
        """Attach a catalog selection to a draft parent.

        Args:
            parent_id: Root ID or an existing draft component ID.
            component: Catalog component type.
            variant_id: Selection offered by this component type.

        Returns:
            The new component and the draft's readiness.

        Raises:
            ValueError: The session, parent, type, or selection is invalid.
        """
        self._require_open()
        check_placement(component, self._parent_type(parent_id))
        get_properties(component, variant_id)
        node = _Component(f"component-{self._next_id}", component, variant_id, parent_id)
        self._components[node.id] = node
        self._next_id += 1
        return {"component": asdict(node), **self._feedback()}

    def replace_component(self, component_id: str, variant_id: str) -> dict[str, Any]:
        """Change an existing component's catalog selection.

        Args:
            component_id: ID of the component to update.
            variant_id: New selection for the same component type.

        Returns:
            The updated component and the draft's readiness.

        Raises:
            ValueError: The session, component, or selection is invalid.
        """
        self._require_open()
        node = self._component(component_id)
        get_properties(node.component, variant_id)
        updated = replace(node, variant_id=variant_id)
        self._components[component_id] = updated
        return {"component": asdict(updated), **self._feedback()}

    def remove_component(self, component_id: str) -> dict[str, Any]:
        """Remove a selected component and its descendants.

        Args:
            component_id: ID of the component to remove.

        Returns:
            Removed component IDs and the draft's readiness.

        Raises:
            ValueError: The draft is finished or the component ID is unknown.
        """
        self._require_open()
        self._component(component_id)
        children: dict[str, list[str]] = defaultdict(list)
        for node in self._components.values():
            children[node.parent_id].append(node.id)
        removed = [component_id]
        for node_id in removed:
            removed.extend(children[node_id])
            del self._components[node_id]
        return {"removed_ids": removed, **self._feedback()}

    def set_motor(self, selected: bool) -> dict[str, Any]:
        """Set or clear the existing classroom motor marker.

        Args:
            selected: Whether to select the classroom marker.

        Returns:
            The draft motor marker and readiness.

        Raises:
            ValueError: The draft is already finished.
        """
        self._require_open()
        self._motor = CLASSROOM_MOTOR_MARKER if selected else None
        return {"motor": self._motor, **self._feedback()}

    def finish(self) -> dict[str, Any]:
        """Lock a ready draft and return its canonical classroom submission.

        Returns:
            The committed preset IDs in the existing submission format.

        Raises:
            ValueError: The draft is unfinished or already committed.
        """
        self._require_open()
        parts, issues = self._check()
        if issues:
            raise ValueError("Draft is not ready. " + " ".join(issues))
        self._finished = True
        return {"parts": parts}

    def _require_open(self) -> None:
        """Reject operations on a finished draft.

        Raises:
            ValueError: The draft is already finished.
        """
        if self._finished:
            raise ValueError("The draft is already finished.")

    def _component(self, component_id: str) -> _Component:
        """Resolve a component ID from the current draft.

        Args:
            component_id: ID returned from a previous draft edit.

        Returns:
            The current component selection.

        Raises:
            ValueError: The ID does not name a draft component.
        """
        if component_id not in self._components:
            raise ValueError(f"Unknown draft component ID: {component_id}.")
        return self._components[component_id]

    def _parent_type(self, parent_id: str) -> str:
        """Resolve a selected parent's catalog type.

        Args:
            parent_id: Root ID or an existing draft component ID.

        Returns:
            Root ID or the selected component's type.
        """
        return EDITOR_ROOT_ID if parent_id == EDITOR_ROOT_ID else self._component(parent_id).component

    def _feedback(self) -> dict[str, Any]:
        """Summarize whether the current draft can finish.

        Returns:
            A readiness flag and any issues the caller can address.
        """
        _, issues = self._check()
        return {"ready": not issues, "issues": issues}

    def _check(self) -> tuple[dict[str, str], list[str]]:
        """Validate the draft against the existing classroom submission contract.

        Returns:
            Canonical parts for a ready draft, or the issues blocking completion.
        """
        issues = []
        nodes = {node.component: node for node in self._components.values()}
        if self._motor is None:
            issues.append("Select the classroom motor marker.")
        missing = [name for name in DRAFT_PARENT_TYPES if name not in nodes]
        if missing:
            issues.append(f"Add the missing components: {', '.join(missing)}.")
        extra = nodes.keys() - DRAFT_PARENT_TYPES.keys()
        if extra:
            issues.append(f"Remove component types outside the classroom layout: {', '.join(sorted(extra))}.")
        if len(nodes) != len(self._components):
            issues.append("Keep one instance of each required component type.")
        for component, parent_type in DRAFT_PARENT_TYPES.items():
            if component in nodes and self._parent_type(nodes[component].parent_id) != parent_type:
                issues.append(f"Place {component} directly under {parent_type}.")
        body = nodes.get("body_tube")
        if body is not None and body.variant_id != EGG_PAYLOAD_BODY_PRESET_ID:
            issues.append(f"Select the classroom body tube {EGG_PAYLOAD_BODY_PRESET_ID}.")
        if issues:
            return {}, issues
        parts = {slot: nodes[slot].variant_id for slot in FIXED_EGG_SLOT_PARENTS}
        try:
            return validate_submission(self._task, json.dumps({"parts": parts})), []
        except ValueError as error:
            return {}, [str(error)]
