"""Query layer helpers: SQL leaderboard and parity checks (tier 3).

``leaderboard_rows`` reproduces ``harness.leaderboard.summarize`` in SQL
over the ``v_runs`` view, so the existing report and the DB can be
cross-checked: the parity gate for the storage layer.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import duckdb

from algofinder.harness.leaderboard import BEST_ON_TOLERANCE_PERCENT

_RUNS_CTE = """
WITH runs AS (
  SELECT r.*
  FROM (SELECT unnest(runs) AS r FROM read_json_auto({})) x
)
""".strip()

# Run-record fields the aggregates read, with the SQL type each one is used
# at.  Two things make a bare column reference unsafe here:
#
#   * A results file written before a field existed does not have the column
#     at all, and DuckDB binds by name -- one pre-bounds ``benchmark.json``
#     in the results directory would fail the whole gate with a binder error.
#   * ``read_json_auto`` types an all-null column as JSON, not as the value
#     type.  A results file holding only VRP runs has ``gap_percent`` null on
#     every row (the class has certified bounds and no exact best-known), so
#     ``AVG(gap_percent)`` becomes ``avg(JSON)`` and the gate dies.
#
# ``_bindings`` therefore resolves each name against the columns the files
# actually carry: the bare column when the type already matches, a cast out
# of JSON when it does not, and a typed NULL when the column is absent.
_LEADERBOARD_COLUMNS = {
    "gap_percent": "DOUBLE",
    "certified_gap_percent": "DOUBLE",
    "wall_seconds": "DOUBLE",
    "exact": "BOOLEAN",
    "status": "VARCHAR",
}

_LEADERBOARD_TEMPLATE = """
SELECT
  problem,
  subproblem,
  solver,
  COUNT(*) FILTER (WHERE {status} = 'ok')                       AS ok,
  COUNT(*) FILTER (WHERE {status} = 'skipped')                  AS skipped,
  COUNT(*) FILTER (WHERE {status} = 'unsupported')              AS unsupported,
  COUNT(*) FILTER (WHERE {status} = 'error')                    AS error,
  COUNT(*) FILTER (WHERE {status} = 'invalid')                  AS invalid,
  COUNT(*) FILTER (WHERE {status} = 'timeout')                  AS timeout,
  COUNT(*) FILTER (WHERE {status} = 'memory_limit')             AS memory_limit,
  AVG({gap_percent}) FILTER (WHERE {status} = 'ok'
                           AND {gap_percent} IS NOT NULL)       AS mean_gap_percent,
  AVG({certified_gap_percent}) FILTER (
        WHERE {status} = 'ok'
        AND {certified_gap_percent} IS NOT NULL)                AS mean_certified_gap_percent,
  COUNT(*) FILTER (WHERE {status} = 'ok'
                   AND {certified_gap_percent} IS NOT NULL)     AS certified,
  AVG({wall_seconds}) FILTER (WHERE {status} = 'ok'
                            AND {wall_seconds} > 0)             AS mean_wall_seconds,
  COUNT(DISTINCT instance) FILTER (
        WHERE {status} = 'ok' AND {gap_percent} IS NOT NULL
        AND {gap_percent} <= {best_on_tolerance})               AS best_on,
  COALESCE(BOOL_OR({exact}) FILTER (WHERE {status} = 'ok'), false) AS exact
FROM runs
GROUP BY problem, subproblem, solver
ORDER BY problem, subproblem, solver
"""

# ``best_on`` counts *instances*, not rows: the Python renderer collects a set
# of instance names, and a results file that carries a run more than once (two
# seeds of one cell, or one cell present in two files) made a row count double
# while the set did not, so the parity gate failed on every solver.  The
# tolerance is shared with the renderer for the same reason.
_SQL_CONSTANTS = {"best_on_tolerance": repr(BEST_ON_TOLERANCE_PERCENT)}

LEADERBOARD_SQL = _RUNS_CTE + _LEADERBOARD_TEMPLATE.format(
    **{name: name for name in _LEADERBOARD_COLUMNS}, **_SQL_CONSTANTS
)


def _list_literal(paths: Iterable[str]) -> str:
    """SQL array literal of quoted paths."""
    inner = ", ".join(
        f"'{str(path).replace(chr(39), chr(39) * 2)}'" for path in paths
    )
    return f"[{inner}]"


def runs_sql(paths: Iterable[str]) -> str:
    """SQL source that flattens run records out of results files."""
    return _RUNS_CTE.format(_list_literal(paths))


def _run_columns(
    con: duckdb.DuckDBPyConnection, paths: Iterable[str]
) -> dict[str, str]:
    """Column name -> DuckDB type for the flattened run records."""
    con.execute(runs_sql(paths) + " SELECT * FROM runs LIMIT 0")
    return {column[0]: str(column[1]) for column in con.description}


def _bindings(observed: dict[str, str]) -> dict[str, str]:
    """SQL expression to use for each leaderboard column."""
    expressions: dict[str, str] = {}
    for name, kind in _LEADERBOARD_COLUMNS.items():
        actual = observed.get(name)
        if actual is None:
            expressions[name] = f"CAST(NULL AS {kind})"
        elif actual.upper().startswith(kind[:4]):
            expressions[name] = name
        elif kind == "VARCHAR":
            # A JSON string renders as '"ok"' under a plain cast; ``->> '$'``
            # unwraps it to ok.
            expressions[name] = f"({name} ->> '$')"
        else:
            expressions[name] = f"TRY_CAST({name} AS {kind})"
    return expressions


def leaderboard_sql(con: duckdb.DuckDBPyConnection, paths: Iterable[str]) -> str:
    """Leaderboard SQL bound to the columns these results files carry."""
    return runs_sql(paths) + _LEADERBOARD_TEMPLATE.format(
        **_bindings(_run_columns(con, paths)), **_SQL_CONSTANTS
    )


def leaderboard_rows(con: duckdb.DuckDBPyConnection, paths: Iterable[str]) -> list[dict[str, Any]]:
    """Leaderboard rows computed in SQL over the canonical results files."""
    paths = list(paths)
    return con.execute(leaderboard_sql(con, paths)).fetchall()


LEADERBOARD_FIELDS = (
    "problem",
    "subproblem",
    "solver",
    "ok",
    "skipped",
    "unsupported",
    "error",
    "invalid",
    "timeout",
    "memory_limit",
    "mean_gap_percent",
    "mean_certified_gap_percent",
    "certified",
    "mean_wall_seconds",
    "best_on",
    "exact",
)

_FLOAT_FIELDS = (
    "mean_gap_percent",
    "mean_certified_gap_percent",
    "mean_wall_seconds",
)


def parity_compare(
    py_rows: list[dict[str, Any]],
    sql_rows: list[dict[str, Any]],
) -> list[str]:
    """Diff Python-summarized leaderboard rows against SQL rows.

    Counts must match exactly; float means must match within 1e-9.
    Returns a list of human-readable differences (empty = parity).
    """
    by_key = {
        (row["problem"], row["subproblem"], row["solver"]): row for row in py_rows
    }
    sql_by_key = {
        (row["problem"], row["subproblem"], row["solver"]): row for row in sql_rows
    }
    diffs: list[str] = []
    for key in sorted(set(by_key) | set(sql_by_key)):
        py = by_key.get(key)
        sql = sql_by_key.get(key)
        if py is None or sql is None:
            diffs.append(f"{key}: row only on {'python' if py else 'sql'} side")
            continue
        for field in LEADERBOARD_FIELDS[3:]:
            left = py.get(field)
            right = sql.get(field)
            if field in _FLOAT_FIELDS:
                if left is None or right is None:
                    if left != right:
                        diffs.append(f"{key}.{field}: {left!r} vs {right!r}")
                elif not math.isclose(
                    float(left), float(right), rel_tol=1e-9, abs_tol=1e-9
                ):
                    diffs.append(f"{key}.{field}: {left!r} vs {right!r}")
            elif int(left) != int(right):
                diffs.append(f"{key}.{field}: {left!r} vs {right!r}")
    return diffs


def parity_check(
    py_rows: list[dict[str, Any]],
    con: duckdb.DuckDBPyConnection,
    paths: Iterable[str],
) -> list[str]:
    """SQL rows from canonical files, diffed against Python rows."""
    raw = leaderboard_rows(con, paths)
    columns = LEADERBOARD_FIELDS
    sql_rows = [dict(zip(columns, row)) for row in raw]
    return parity_compare(py_rows, sql_rows)


__all__ = [
    "LEADERBOARD_FIELDS",
    "LEADERBOARD_SQL",
    "leaderboard_rows",
    "leaderboard_sql",
    "parity_check",
    "parity_compare",
    "runs_sql",
]
