"""Resolve the declared Python runtime from packages installed by the evaluator."""

from __future__ import annotations

import site
import sys
from importlib import metadata
from pathlib import Path

_FORBIDDEN_PACKAGES = frozenset({
    "brsimlab",
    "br-simlab",
    "algofinder",
    "agroeconsim",
    "pip",
    "setuptools",
    "wheel",
    "uv",
    "hatchling",
    "flit-core",
    "poetry-core",
})


def resolve_dependencies(declared: list[str]) -> dict:
    """Return import roots, readable distribution paths and the resolved versions."""
    runtime = {"site_roots": [], "read_paths": [], "versions": {}}
    if not declared:
        return runtime

    try:
        from packaging.requirements import InvalidRequirement, Requirement
        from packaging.utils import canonicalize_name
    except ImportError as exc:
        raise ValueError("The evaluator needs the packaging library to resolve policy dependencies") from exc

    installed_roots = {Path(p).resolve() for p in (*site.getsitepackages(), site.getusersitepackages())}
    roots = [str(Path(p).resolve()) for p in sys.path if p and Path(p).resolve() in installed_roots]
    available = {}
    for dist in metadata.distributions(path=roots):
        if dist.name:
            available.setdefault(canonicalize_name(dist.name), dist)

    read_paths = set()
    selected_roots = set()
    expanded = set()
    pending = [(raw, frozenset()) for raw in declared]
    while pending:
        raw, inherited_extras = pending.pop()
        try:
            req = Requirement(raw)
        except InvalidRequirement as exc:
            raise ValueError(f"Invalid Python dependency: {raw!r}") from exc
        if req.url:
            raise ValueError(f"Use an installed package name and version for {req.name}")
        if req.marker and not any(req.marker.evaluate({"extra": e}) for e in ("", *inherited_extras)):
            continue
        name = canonicalize_name(req.name)
        if name in _FORBIDDEN_PACKAGES:
            raise ValueError(f"Python dependency {req.name!r} is not permitted inside the policy sandbox")
        dist = available.get(name)
        if dist is None:
            raise ValueError(f"Python dependency {req} is unavailable in the evaluator")
        if req.specifier and not req.specifier.contains(dist.version, prereleases=True):
            raise ValueError(f"Python dependency {req} has incompatible installed version {dist.version}")
        key = name, frozenset(req.extras)
        if key in expanded:
            continue
        expanded.add(key)
        pending.extend((requirement, key[1]) for requirement in dist.requires or ())

        root = Path(dist.locate_file("")).resolve()
        if str(root) not in roots or not dist.files:
            raise ValueError(f"Python dependency {req.name} has no readable file manifest")
        selected_roots.add(str(root))
        runtime["versions"][name] = dist.version
        for file in dist.files:
            if not file.parts or file.parts[0] in {"..", "__pycache__"} or file.is_absolute():
                continue
            top = root / file.parts[0]
            if top.exists() and top.resolve().is_relative_to(root):
                read_paths.add(str(top))

    runtime["site_roots"] = [p for p in roots if p in selected_roots]
    runtime["read_paths"] = sorted(read_paths)
    return runtime
