"""Loop 1 vocabulary: library operators for the VRP HIR diversification slot.

The genome's ``diversification.kind`` menu is a fixed set of names in
``agents/vrp_hir.py``.  This package lets that menu grow: every module under
``ops/`` is one *library operator*, a code-written perturbation behind the
fixed interface below, and ``registry.json`` records each operator's state,
provenance, documentation and quality-control history.

An operator appears in the genome as ``kind = "lib:<operator_id>"``.  The
scaffold imports the module on demand; the dialect's validators and the
evolution backend read the *active* set from here, so the search can only
propose operators that are active.

Interface every operator module must satisfy::

    CONTRACT = {
        "id": "<operator_id>",              # equals the module name
        "summary": "<one line, shown to the proposing model>",
        "claims": ["changes_solution", ...],  # checkable claims, see library_qc
        "reference": "<reference_operator_id>" | None,  # optional differential reference
    }

    def perturb(model, routes, rng, *, params) -> list[list[int]] | None:
        # model: algofinder.solvers.vrp.model.RouteModel (distances, demands,
        #        capacity, vehicles, vehicle_fixed_cost, route_load, feasible...)
        # routes: list of routes, each a list of customer ids (1..n-1), depot
        #         (0) omitted; every customer appears exactly once.
        # rng: numpy.random.Generator -- the only source of randomness.
        # params: the genome's diversification mapping (iterations,
        #         removal_fraction, radial_probability) for tuning.
        # Returns a complete routing (every customer once, every route within
        # capacity, fleet limit respected) or None when no move was possible.
        # Must not mutate ``routes``.

Activation.  ``ALGOFINDER_VRP_LIBRARY_ACTIVE`` overrides the registry: a
comma-separated list of operator ids (the empty string means *no* library
operator).  This is what lets an admission test run a with-arm and a
without-arm from the same commit.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from types import ModuleType
from typing import Any

KIND_PREFIX = "lib:"
ACTIVE_ENV = "ALGOFINDER_VRP_LIBRARY_ACTIVE"
REGISTRY_PATH = Path(__file__).with_name("registry.json")
STATES = ("proposed", "rejected", "queued", "active", "shelved")


class LibraryError(RuntimeError):
    """A library operator or the registry is malformed."""


def load_registry(path: Path | None = None) -> dict[str, Any]:
    target = path or REGISTRY_PATH
    if not target.exists():
        return {"schema_id": "algofinder.vrp-library", "schema_version": "1", "items": {}}
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("items"), dict):
        raise LibraryError(f"{target} is not a library registry")
    return data


def save_registry(data: dict[str, Any], path: Path | None = None) -> None:
    target = path or REGISTRY_PATH
    target.write_text(json.dumps(data, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def registered_ids(*, state: str | None = None) -> tuple[str, ...]:
    items = load_registry()["items"]
    return tuple(sorted(op for op, item in items.items() if state is None or item.get("state") == state))


def active_ids() -> tuple[str, ...]:
    """Operators the search may propose: env override first, registry second."""
    override = os.environ.get(ACTIVE_ENV)
    if override is not None:
        return tuple(sorted({item.strip() for item in override.split(",") if item.strip()}))
    return registered_ids(state="active")


def kind_for(operator_id: str) -> str:
    return KIND_PREFIX + operator_id


def is_library_kind(kind: str) -> bool:
    return kind.startswith(KIND_PREFIX)


def id_for(kind: str) -> str:
    if not is_library_kind(kind):
        raise LibraryError(f"{kind!r} is not a library kind")
    return kind[len(KIND_PREFIX):]


def active_kinds() -> frozenset[str]:
    return frozenset(kind_for(op) for op in active_ids())


def operator_path(operator_id: str) -> Path:
    return Path(__file__).with_name("ops") / f"{operator_id}.py"


def load_operator(operator_id: str) -> ModuleType:
    """Import one operator module and check it exposes the interface."""
    if not operator_id.isidentifier():
        raise LibraryError(f"operator id {operator_id!r} is not a Python identifier")
    module = importlib.import_module(f"algofinder.solvers.vrp.library.ops.{operator_id}")
    contract = getattr(module, "CONTRACT", None)
    if not isinstance(contract, dict) or contract.get("id") != operator_id:
        raise LibraryError(f"operator {operator_id!r} lacks a CONTRACT with its own id")
    if not callable(getattr(module, "perturb", None)):
        raise LibraryError(f"operator {operator_id!r} lacks perturb()")
    return module


def operator_docs(ids: tuple[str, ...] | None = None) -> dict[str, str]:
    """One-line documentation per operator, from the registry (LILO's finding:
    a model uses a library item only when it is documented in plain words)."""
    items = load_registry()["items"]
    chosen = ids if ids is not None else active_ids()
    docs: dict[str, str] = {}
    for op in chosen:
        item = items.get(op)
        docs[op] = str(item.get("doc") or item.get("summary") or "") if item else ""
    return docs


__all__ = [
    "ACTIVE_ENV", "KIND_PREFIX", "REGISTRY_PATH", "STATES", "LibraryError", "active_ids",
    "active_kinds", "id_for", "is_library_kind", "kind_for", "load_operator", "load_registry",
    "operator_docs", "operator_path", "registered_ids", "save_registry",
]
