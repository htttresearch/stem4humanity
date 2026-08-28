"""Canonical store, registry, and DuckDB query layer (Design A).

Three-tier discipline:

1. ``canonical`` — the immutable system of record: instance manifests,
   benchmark run records, reference registries (files under ``public/``
   and ``private/sessions/``). Nothing derived is ever written back.
2. ``registry`` — an append-only inventory (JSONL) of what exists:
   instances, solvers, runs, environments, with content digests.
3. ``indexer``/``queries`` — the query layer: a gitignored DuckDB file
   holding *views* over the canonical files plus regenerable Parquet
   caches. The DB never owns data; it references canonical bytes.

``traces`` and ``trajectory`` extend tier 3 to the event streams under
``private/sessions`` and the campaign ledgers under ``private/campaigns``:
``traces`` projects them into a queryable ``trace`` schema, and
``trajectory`` exports episodes as a versioned, digest-verified dataset.
``parquet`` materializes either as columnar files for distribution. All
three are derived caches; the JSONL and the ledger remain the record.
"""

from algofinder.store.canonical import (
    PROJECT_ROOT,
    SCHEMA_VERSION,
    find_instances_manifests,
    find_results_files,
    references_paths,
    run_digest,
    sha256_file,
)
from algofinder.store.registry import (
    Registry,
    read_kind,
    write_kind,
)
from algofinder.store.indexer import build_db, build_registry
from algofinder.store.queries import (
    leaderboard_rows,
    parity_compare,
    parity_check,
)
from algofinder.store.warehouse import (
    discovery_report,
    ingest as ingest_warehouse,
    overview as warehouse_overview,
    reproject as reproject_warehouse,
    verify as verify_warehouse,
)

__all__ = [
    "PROJECT_ROOT",
    "Registry",
    "SCHEMA_VERSION",
    "build_db",
    "build_registry",
    "find_instances_manifests",
    "find_results_files",
    "leaderboard_rows",
    "parity_check",
    "parity_compare",
    "read_kind",
    "references_paths",
    "run_digest",
    "sha256_file",
    "write_kind",
    "discovery_report",
    "export_trajectories",
    "ingest_traces",
    "trace_overview",
    "trace_query",
    "verify_trajectories",
    "materialize_parquet",
    "verify_parquet",
    "ingest_warehouse",
    "warehouse_overview",
    "reproject_warehouse",
    "verify_warehouse",
]


# The trace index and the trajectory export are resolved lazily. Both are
# runnable as ``python -m algofinder.store.traces`` / ``...trajectory``,
# and importing them here eagerly would leave the module in
# ``sys.modules`` before ``runpy`` executes it, which emits a
# RuntimeWarning about unpredictable behaviour on every CLI invocation.
_LAZY = {
    "ingest_traces": ("algofinder.store.traces", "ingest"),
    "trace_overview": ("algofinder.store.traces", "overview"),
    "trace_query": ("algofinder.store.traces", "query"),
    "export_trajectories": ("algofinder.store.trajectory", "export"),
    "verify_trajectories": ("algofinder.store.trajectory", "verify"),
    "materialize_parquet": ("algofinder.store.parquet", "materialize"),
    "verify_parquet": ("algofinder.store.parquet", "verify_dataset"),
}


def __getattr__(name: str):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = __import__(target[0], fromlist=[target[1]])
    value = getattr(module, target[1])
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
