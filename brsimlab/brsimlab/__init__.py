"""BR-SimLab: Federated multi-scale Brazil simulation ecosystem and Agentic ML Lab."""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.2.2"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ArtifactBundle": ("brsimlab.lab.ladder", "ArtifactBundle"),
    "LabEnvironment": ("brsimlab.lab.env", "LabEnvironment"),
    "RG01_SPEC": ("brsimlab.lab.goals", "RG01_SPEC"),
    "RG02_SPEC": ("brsimlab.lab.nexus", "RG02_SPEC"),
    "TaskProposalContract": ("brsimlab.lab.tasks", "TaskProposalContract"),
}

__all__ = [*_LAZY_EXPORTS.keys(), "__version__"]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value
