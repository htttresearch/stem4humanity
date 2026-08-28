"""Disjunctive scheduling: job shop, permutation flow shop, and DAG on machines.

The class
---------
``docs/problem-class-lineup.md`` §3.4.3 accepts disjunctive scheduling as class
4 and makes ``job-shop`` primary, with ``flow-shop`` secondary (permutation flow
shop is close to saturated: 92 of Taillard's 120 instances have known optima and
the rest sit 0.94% from their bounds) and ``parallel-dag`` folded in from the
old ``parallel-scheduling`` problem.  One state family, one objective, one
verifier -- which is the consolidation §7 asks for.

Every subproblem here is the same object seen three ways: a set of operations
with **conjunctive** arcs (a fixed precedence order that the instance gives) and
**disjunctive** arcs (pairs of operations that share a machine and must be
sequenced somehow, in an order the *solution* chooses).  Fixing every
disjunction orients the graph; the schedule is feasible exactly when the
oriented graph is acyclic, and the makespan is then the longest weighted path.
That is the whole class in three sentences, and it is why one verifier covers
all three subproblems.

Why the objective is exact
--------------------------
Processing times are required to be **integers** (Taillard's recipe is
``U[1, 99]``; Demirkol's and Watson's generators are integer too).  The makespan
is then a sum of integers along a path, so it is an exact integer computed with
no floating point anywhere -- comparable bit-for-bit across machines, and
ungameable.  ``objective_value`` returns a ``float`` only because that is the
harness's transport type; ``makespan`` returns the ``int``.

What the verifier checks, and why it names things
--------------------------------------------------
Criterion C7 in the lineup asks for a verifier that explains *why* an action was
rejected rather than returning a bare ``False``, because this class is meant to
be usable as an RL environment.  :meth:`DisjunctiveState.check` therefore
returns a :class:`ScheduleReport` naming every violated rule, in a stable order:

* the solution is not a sequence of machine sequences;
* an operation id is unknown, or is assigned to a machine it does not run on;
* an operation is scheduled more than once, or never;
* **the oriented disjunctive graph has a cycle** -- the deadlock case, where a
  machine order and the job precedence order contradict each other.  The report
  names the operations left in the cycle, because "infeasible" alone is useless
  to anything trying to repair the schedule.

Solution formats
----------------
The canonical solution is ``machine_sequences``: one list per machine, in
machine order, of the operations that machine processes, in processing order.
An operation may be written either as a flat integer id (``operation_index``
below, which is what an RL policy naturally emits) or as a ``(job, step)`` pair
(which is what ``problems/scheduling.py`` used, so old solutions still load).  A
``dict`` keyed by machine is accepted as well.  ``FlowShopState`` additionally
accepts a bare job permutation, which is the permutation-flow-shop convention
and the representation Iterated Greedy searches over.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ScheduleReport:
    """The result of a strict disjunctive-feasibility check.

    ``ok`` is the verdict; ``violations`` names every rule broken, in a stable
    order.  Solvers only need ``ok``; the reasons exist because this class is
    also meant to be an RL environment, where a rejected action must carry a
    diagnosis (lineup criterion C7).
    """

    ok: bool
    violations: tuple[str, ...] = ()
    makespan: int | None = None
    starts: tuple[int, ...] = ()
    machine_loads: tuple[int, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.ok

    def to_mapping(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "violations": list(self.violations),
            "makespan": self.makespan,
            "starts": list(self.starts),
            "machine_loads": list(self.machine_loads),
            "metrics": dict(self.metrics),
        }


def _as_int_durations(values: Iterable[Any], what: str) -> NDArray[np.int64]:
    array = np.asarray(list(values), dtype=float)
    if array.size and not np.all(np.isfinite(array)):
        raise ValueError(f"{what} must be finite")
    if array.size and not np.all(array == np.rint(array)):
        raise ValueError(
            f"{what} must be integers: the makespan objective is an exact "
            "integer and float durations would silently make it inexact"
        )
    if array.size and np.any(array <= 0):
        raise ValueError(f"{what} must be positive")
    return np.rint(array).astype(np.int64)


def longest_path_makespan(
    durations: NDArray[np.int64],
    successors: Sequence[Sequence[int]],
    predecessor_counts: NDArray[np.int64],
) -> tuple[int | None, list[int], list[int]]:
    """Longest weighted path over a node-weighted DAG, by Kahn topological order.

    Returns ``(makespan, starts, stuck)``.  ``makespan`` is ``None`` when the
    graph has a cycle, and ``stuck`` then lists the operations that were never
    released -- exactly the operations participating in (or downstream of) the
    deadlock, which is what the report needs to say something useful.

    Pure integer arithmetic; no floating point touches the objective.
    """
    count = int(durations.shape[0])
    indegree = predecessor_counts.copy()
    start = [0] * count
    ready = [node for node in range(count) if indegree[node] == 0]
    processed = 0
    makespan = 0
    while ready:
        node = ready.pop()
        processed += 1
        finish = start[node] + int(durations[node])
        if finish > makespan:
            makespan = finish
        for nxt in successors[node]:
            if finish > start[nxt]:
                start[nxt] = finish
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                ready.append(nxt)
    if processed < count:
        stuck = [node for node in range(count) if indegree[node] > 0]
        return None, start, stuck
    return int(makespan), start, []


class DisjunctiveState:
    """A job-shop instance: makespan over per-machine processing orders.

    ``operations`` has one entry per job: a list of ``(machine, duration)``
    steps in the job's required order.  Operations are also addressable by a
    flat index, ``operation_index(job, step)``, assigned job-major so that the
    ids of one job are contiguous.
    """

    subproblem = "job-shop"

    def __init__(
        self,
        name: str,
        n_jobs: int,
        n_machines: int,
        operations: Any,
    ) -> None:
        n_jobs = int(n_jobs)
        n_machines = int(n_machines)
        if n_jobs < 1 or n_machines < 1:
            raise ValueError("at least one job and one machine are required")

        job_machines: list[list[int]] = []
        job_durations: list[list[int]] = []
        for job_operations in operations:
            machines: list[int] = []
            times: list[Any] = []
            for machine, duration in job_operations:
                machine = int(machine)
                if not 0 <= machine < n_machines:
                    raise ValueError(
                        f"operation machine {machine} is out of range "
                        f"[0, {n_machines})"
                    )
                machines.append(machine)
                times.append(duration)
            if not machines:
                raise ValueError("every job needs at least one operation")
            job_machines.append(machines)
            job_durations.append(
                [int(value) for value in _as_int_durations(times, "processing times")]
            )
        if len(job_machines) != n_jobs:
            raise ValueError("operations must have one entry per job")

        offsets: list[int] = []
        running = 0
        for machines in job_machines:
            offsets.append(running)
            running += len(machines)

        flat_machine = np.empty(running, dtype=np.int64)
        flat_duration = np.empty(running, dtype=np.int64)
        flat_job = np.empty(running, dtype=np.int64)
        flat_step = np.empty(running, dtype=np.int64)
        for job, (machines, times) in enumerate(zip(job_machines, job_durations)):
            base = offsets[job]
            for step, (machine, duration) in enumerate(zip(machines, times)):
                flat_machine[base + step] = machine
                flat_duration[base + step] = duration
                flat_job[base + step] = job
                flat_step[base + step] = step
        for array in (flat_machine, flat_duration, flat_job, flat_step):
            array.setflags(write=False)

        self.name = name
        self._n_jobs = n_jobs
        self._n_machines = n_machines
        self._offsets = tuple(offsets)
        self._job_length = tuple(len(machines) for machines in job_machines)
        self._machine_of = flat_machine
        self._duration_of = flat_duration
        self._job_of = flat_job
        self._step_of = flat_step
        self._operations = tuple(
            tuple(zip(machines, times))
            for machines, times in zip(job_machines, job_durations)
        )
        self.jobs = tuple(range(n_jobs))
        self.machines = tuple(range(n_machines))
        self._machine_members = tuple(
            tuple(int(op) for op in np.flatnonzero(flat_machine == machine))
            for machine in range(n_machines)
        )

    # ------------------------------------------------------------------
    # read-only accessors
    # ------------------------------------------------------------------

    @property
    def n_jobs(self) -> int:
        return self._n_jobs

    @property
    def n_machines(self) -> int:
        return self._n_machines

    @property
    def operation_count(self) -> int:
        return int(self._duration_of.shape[0])

    @property
    def operations(self) -> tuple[tuple[tuple[int, int], ...], ...]:
        """Per-job operation lists as ``(machine, duration)`` steps."""
        return self._operations

    @property
    def machine_of(self) -> NDArray[np.int64]:
        """Read-only machine index per flat operation id."""
        return self._machine_of

    @property
    def duration_of(self) -> NDArray[np.int64]:
        """Read-only processing time per flat operation id (exact integers)."""
        return self._duration_of

    @property
    def job_of(self) -> NDArray[np.int64]:
        return self._job_of

    @property
    def step_of(self) -> NDArray[np.int64]:
        return self._step_of

    @property
    def machine_members(self) -> tuple[tuple[int, ...], ...]:
        """The flat operation ids that each machine must process."""
        return self._machine_members

    @property
    def total_work(self) -> int:
        return int(self._duration_of.sum())

    def operation_index(self, job: int, step: int) -> int:
        """Flat id of step ``step`` of job ``job``."""
        job = int(job)
        step = int(step)
        if not 0 <= job < self._n_jobs:
            raise IndexError(f"job {job} out of range")
        if not 0 <= step < self._job_length[job]:
            raise IndexError(f"step {step} out of range for job {job}")
        return self._offsets[job] + step

    def job_length(self, job: int) -> int:
        return self._job_length[int(job)]

    # ------------------------------------------------------------------
    # lower bounds (used to scale results, never as a claim of optimality)
    # ------------------------------------------------------------------

    def trivial_lower_bound(self) -> int:
        """``max(max machine load, max job length)`` -- the classical bound.

        Certified: every machine must process all of its operations without
        overlap, and every job must run its operations in sequence, so the
        makespan is at least both.  Exact integer.
        """
        machine_load = 0
        for members in self._machine_members:
            load = sum(int(self._duration_of[op]) for op in members)
            machine_load = max(machine_load, load)
        job_length = 0
        for job in range(self._n_jobs):
            base = self._offsets[job]
            job_length = max(
                job_length,
                int(self._duration_of[base : base + self._job_length[job]].sum()),
            )
        return int(max(machine_load, job_length))

    # ------------------------------------------------------------------
    # solution normalization
    # ------------------------------------------------------------------

    def normalize(self, solution: Any) -> tuple[list[list[int]] | None, str | None]:
        """Coerce a candidate solution to per-machine lists of flat operation ids.

        Returns ``(sequences, error)``; exactly one is ``None``.  Returning an
        error string rather than raising keeps ``verify`` total: any object at
        all can be handed to it and gets a verdict.
        """
        if isinstance(solution, (str, bytes)) or solution is None:
            return None, "solution is not a list of machine sequences"
        if isinstance(solution, dict):
            try:
                items = [solution[machine] for machine in self.machines]
            except KeyError as exc:
                return None, f"solution has no entry for machine {exc.args[0]}"
        elif isinstance(solution, Iterable):
            items = list(solution)
        else:
            return None, "solution is not a list of machine sequences"

        if len(items) != self._n_machines:
            return None, (
                f"solution has {len(items)} machine sequences, "
                f"expected {self._n_machines}"
            )

        sequences: list[list[int]] = []
        for entry in items:
            if isinstance(entry, (str, bytes)) or not isinstance(entry, Iterable):
                return None, "solution is not a list of machine sequences"
            row: list[int] = []
            for element in entry:
                index = self._decode_operation(element)
                if index is None:
                    return None, (
                        f"operation {element!r} is neither a flat operation id "
                        "nor a (job, step) pair"
                    )
                row.append(index)
            sequences.append(row)
        return sequences, None

    def _decode_operation(self, element: Any) -> int | None:
        if isinstance(element, (bool, np.bool_)):
            return None
        if isinstance(element, (int, np.integer)):
            return int(element)
        if isinstance(element, (str, bytes)):
            return None
        if isinstance(element, Iterable):
            pair = list(element)
            if len(pair) != 2:
                return None
            try:
                job, step = int(pair[0]), int(pair[1])
            except (TypeError, ValueError):
                return None
            if not 0 <= job < self._n_jobs:
                return None
            if not 0 <= step < self._job_length[job]:
                return None
            return self._offsets[job] + step
        try:
            return int(element)
        except (TypeError, ValueError):
            return None

    # ------------------------------------------------------------------
    # verification
    # ------------------------------------------------------------------

    def check(self, solution: Any) -> ScheduleReport:
        """Strictly check every rule and report each violation by name."""
        sequences, error = self.normalize(solution)
        if sequences is None:
            return ScheduleReport(False, (error or "malformed solution",))

        violations: list[str] = []
        count = self.operation_count
        seen: dict[int, int] = {}
        for machine, row in enumerate(sequences):
            for op in row:
                if op < 0 or op >= count:
                    violations.append(
                        f"machine {machine} schedules unknown operation id {op}"
                    )
                    continue
                if int(self._machine_of[op]) != machine:
                    violations.append(
                        f"machine {machine} schedules operation {op} "
                        f"(job {int(self._job_of[op])} step {int(self._step_of[op])}), "
                        f"which runs on machine {int(self._machine_of[op])}"
                    )
                    continue
                seen[op] = seen.get(op, 0) + 1

        duplicated = sorted(op for op, times in seen.items() if times > 1)
        if duplicated:
            violations.append(f"operations scheduled more than once: {duplicated}")
        missing = sorted(set(range(count)) - set(seen))
        if missing:
            violations.append(f"operations never scheduled: {missing}")

        if violations:
            return ScheduleReport(
                ok=False,
                violations=tuple(violations),
                machine_loads=self._machine_loads(sequences),
            )

        successors, indegree = self._build_graph(sequences)
        makespan, starts, stuck = longest_path_makespan(
            self._duration_of, successors, indegree
        )
        if makespan is None:
            violations.append(
                "the oriented disjunctive graph has a cycle: machine order and "
                f"job precedence deadlock on operations {sorted(stuck)}"
            )
            return ScheduleReport(
                ok=False,
                violations=tuple(violations),
                machine_loads=self._machine_loads(sequences),
            )

        return ScheduleReport(
            ok=True,
            violations=(),
            makespan=makespan,
            starts=tuple(int(value) for value in starts),
            machine_loads=self._machine_loads(sequences),
            metrics={
                "trivial_lower_bound": self.trivial_lower_bound(),
                "total_work": self.total_work,
                "operation_count": count,
            },
        )

    def _machine_loads(self, sequences: Sequence[Sequence[int]]) -> tuple[int, ...]:
        count = self.operation_count
        loads: list[int] = []
        for row in sequences:
            loads.append(
                sum(int(self._duration_of[op]) for op in row if 0 <= op < count)
            )
        return tuple(loads)

    def _build_graph(
        self, sequences: Sequence[Sequence[int]]
    ) -> tuple[list[list[int]], NDArray[np.int64]]:
        """Conjunctive (job) arcs plus the disjunctive arcs the solution orients."""
        count = self.operation_count
        successors: list[list[int]] = [[] for _ in range(count)]
        indegree = np.zeros(count, dtype=np.int64)
        for job in range(self._n_jobs):
            base = self._offsets[job]
            for step in range(self._job_length[job] - 1):
                successors[base + step].append(base + step + 1)
                indegree[base + step + 1] += 1
        for row in sequences:
            for index in range(len(row) - 1):
                successors[row[index]].append(row[index + 1])
                indegree[row[index + 1]] += 1
        return successors, indegree

    def makespan(self, solution: Any) -> int:
        """Exact integer makespan; raises naming every violation if infeasible."""
        report = self.check(solution)
        if not report.ok:
            raise ValueError(
                "infeasible schedule: " + "; ".join(report.violations)
            )
        assert report.makespan is not None
        return int(report.makespan)

    def verify(self, solution: Any) -> bool:
        return self.check(solution).ok

    def objective_value(self, solution: Any) -> float:
        """The makespan.  Exact as an integer; ``float`` is the harness's type."""
        return float(self.makespan(solution))


class PermutationFlowShopState(DisjunctiveState):
    """An ``m``-machine permutation flow shop: every job visits 0, 1, ..., m-1.

    The permutation flow shop is the job shop restricted so that every job has
    the same machine order *and* every machine uses the same job order.  Both
    representations are accepted: a bare job permutation (the convention the
    literature and Iterated Greedy use) is expanded into identical machine
    sequences, and explicit machine sequences are checked as usual *plus* the
    shared-order rule.

    The extra rule matters for comparability.  A schedule that reorders jobs
    between machines is feasible for the general flow shop and usually has a
    shorter makespan, but every published Taillard and VRF value is a
    *permutation* makespan.  Silently accepting a non-permutation schedule would
    make this repository's numbers look better than the literature's while
    measuring a different problem, so the verifier rejects it by name instead.
    """

    subproblem = "flow-shop"

    def __init__(self, name: str, processing_times: Any) -> None:
        matrix = np.asarray(processing_times, dtype=float)
        if matrix.ndim != 2:
            raise ValueError("processing_times must have shape (job_count, machines)")
        n_jobs, n_machines = matrix.shape
        if n_jobs < 1 or n_machines < 1:
            raise ValueError("a flow shop needs at least one job and one machine")
        durations = _as_int_durations(matrix.ravel(), "processing times").reshape(
            matrix.shape
        )
        operations = [
            [(machine, int(durations[job, machine])) for machine in range(n_machines)]
            for job in range(n_jobs)
        ]
        super().__init__(name, n_jobs, n_machines, operations)
        times = durations.copy()
        times.setflags(write=False)
        self._times = times

    @property
    def times(self) -> NDArray[np.int64]:
        """Read-only ``(job_count, machine_count)`` processing-time matrix."""
        return self._times

    def sequences_from_permutation(self, order: Sequence[int]) -> list[list[int]]:
        """Expand a job permutation into the identical per-machine sequences."""
        return [
            [self.operation_index(int(job), machine) for job in order]
            for machine in range(self.n_machines)
        ]

    def normalize(self, solution: Any) -> tuple[list[list[int]] | None, str | None]:
        permutation = self._as_permutation(solution)
        if permutation is not None:
            return self.sequences_from_permutation(permutation), None
        return super().normalize(solution)

    def check(self, solution: Any) -> ScheduleReport:
        report = super().check(solution)
        if not report.ok:
            return report
        sequences, _ = self.normalize(solution)
        assert sequences is not None
        orders = [[int(self._job_of[op]) for op in row] for row in sequences]
        offenders = [
            machine
            for machine, order in enumerate(orders)
            if order != orders[0]
        ]
        if offenders:
            return ScheduleReport(
                ok=False,
                violations=(
                    "this is a permutation flow shop: machines "
                    f"{offenders} process jobs in a different order from "
                    "machine 0, and published Taillard/VRF values are "
                    "permutation makespans",
                ),
                machine_loads=report.machine_loads,
            )
        return report

    def _as_permutation(self, solution: Any) -> list[int] | None:
        """Recognize a bare job permutation; ``None`` means "not one"."""
        if isinstance(solution, (str, bytes, dict)) or solution is None:
            return None
        if not isinstance(solution, Iterable):
            return None
        items = list(solution)
        if len(items) != self.n_jobs:
            return None
        order: list[int] = []
        for item in items:
            if isinstance(item, (bool, np.bool_)) or not isinstance(
                item, (int, np.integer)
            ):
                return None
            order.append(int(item))
        if sorted(order) != list(range(self.n_jobs)):
            return None
        return order

    def permutation_makespan(self, order: Sequence[int]) -> int:
        """Classical ``O(n m)`` flow-shop recursion; exact integer."""
        machines = self.n_machines
        completion = [0] * machines
        for job in order:
            previous = 0
            for machine in range(machines):
                start = previous if previous > completion[machine] else completion[machine]
                previous = start + int(self._times[int(job), machine])
                completion[machine] = previous
        return int(completion[-1])


class ParallelDagState:
    """Makespan of a precedence DAG on ``m`` identical parallel machines.

    Folded in from ``problems/parallel_scheduling.py`` (lineup §6): same
    makespan objective, same verifier shape, same disjunctive structure -- the
    machines are interchangeable, so the "machine" a node is assigned to is part
    of the decision rather than given.  A solution is one ordered node list per
    machine.
    """

    subproblem = "parallel-dag"

    def __init__(
        self,
        name: str,
        node_count: int,
        machines: int,
        times: Any,
        predecessors: Any,
    ) -> None:
        node_count = int(node_count)
        machines = int(machines)
        if node_count < 1:
            raise ValueError("at least one node is required")
        if machines < 1:
            raise ValueError("at least one machine is required")
        durations = _as_int_durations(times, "node durations")
        if durations.shape != (node_count,):
            raise ValueError("times must have one entry per node")

        edges: list[list[int]] = [[] for _ in range(node_count)]
        indegree = np.zeros(node_count, dtype=np.int64)
        for node, parents in enumerate(predecessors):
            for parent in parents:
                parent = int(parent)
                if not 0 <= parent < node_count:
                    raise ValueError(f"predecessor {parent} is out of range")
                if parent == node:
                    raise ValueError(f"node {node} cannot precede itself")
                edges[parent].append(node)
                indegree[node] += 1
        if longest_path_makespan(durations, edges, indegree)[0] is None:
            raise ValueError("the precedence graph must be acyclic")

        durations.setflags(write=False)
        self.name = name
        self._node_count = node_count
        self._machines = machines
        self._durations = durations
        self._successors = tuple(tuple(row) for row in edges)
        self._indegree = indegree
        self._indegree.setflags(write=False)
        self.nodes = tuple(range(node_count))

    @property
    def node_count(self) -> int:
        return self._node_count

    @property
    def machines(self) -> int:
        return self._machines

    @property
    def durations(self) -> NDArray[np.int64]:
        return self._durations

    @property
    def successors(self) -> tuple[tuple[int, ...], ...]:
        return self._successors

    def critical_path_lower_bound(self) -> int:
        """``max(longest chain, ceil(total work / machines))`` -- certified."""
        chain = longest_path_makespan(
            self._durations, [list(row) for row in self._successors],
            self._indegree.copy(),
        )[0]
        assert chain is not None
        total = int(self._durations.sum())
        return int(max(chain, -(-total // self._machines)))

    def check(self, solution: Any) -> ScheduleReport:
        if isinstance(solution, dict):
            try:
                items = [solution[machine] for machine in range(self._machines)]
            except KeyError as exc:
                return ScheduleReport(
                    False, (f"solution has no entry for machine {exc.args[0]}",)
                )
        elif isinstance(solution, (str, bytes)) or not isinstance(solution, Iterable):
            return ScheduleReport(False, ("solution is not a list of machine queues",))
        else:
            items = list(solution)
        if len(items) != self._machines:
            return ScheduleReport(
                False,
                (
                    f"solution has {len(items)} machine queues, "
                    f"expected {self._machines}",
                ),
            )

        violations: list[str] = []
        sequences: list[list[int]] = []
        seen: dict[int, int] = {}
        for machine, entry in enumerate(items):
            if isinstance(entry, (str, bytes)) or not isinstance(entry, Iterable):
                return ScheduleReport(
                    False, ("solution is not a list of machine queues",)
                )
            row: list[int] = []
            for element in entry:
                try:
                    node = int(element)
                except (TypeError, ValueError):
                    return ScheduleReport(
                        False, (f"node {element!r} is not an integer id",)
                    )
                if not 0 <= node < self._node_count:
                    violations.append(
                        f"machine {machine} schedules unknown node {node}"
                    )
                    continue
                seen[node] = seen.get(node, 0) + 1
                row.append(node)
            sequences.append(row)

        duplicated = sorted(node for node, times in seen.items() if times > 1)
        if duplicated:
            violations.append(f"nodes scheduled more than once: {duplicated}")
        missing = sorted(set(self.nodes) - set(seen))
        if missing:
            violations.append(f"nodes never scheduled: {missing}")
        if violations:
            return ScheduleReport(False, tuple(violations))

        successors = [list(row) for row in self._successors]
        indegree = self._indegree.copy()
        for row in sequences:
            for index in range(len(row) - 1):
                successors[row[index]].append(row[index + 1])
                indegree[row[index + 1]] += 1
        makespan, starts, stuck = longest_path_makespan(
            self._durations, successors, indegree
        )
        if makespan is None:
            return ScheduleReport(
                False,
                (
                    "the oriented graph has a cycle: machine order and node "
                    f"precedence deadlock on nodes {sorted(stuck)}",
                ),
            )
        return ScheduleReport(
            ok=True,
            makespan=makespan,
            starts=tuple(int(value) for value in starts),
            machine_loads=tuple(
                sum(int(self._durations[node]) for node in row) for row in sequences
            ),
            metrics={
                "critical_path_lower_bound": self.critical_path_lower_bound(),
                "total_work": int(self._durations.sum()),
            },
        )

    def makespan(self, solution: Any) -> int:
        report = self.check(solution)
        if not report.ok:
            raise ValueError("infeasible schedule: " + "; ".join(report.violations))
        assert report.makespan is not None
        return int(report.makespan)

    def verify(self, solution: Any) -> bool:
        return self.check(solution).ok

    def objective_value(self, solution: Any) -> float:
        return float(self.makespan(solution))


__all__ = [
    "DisjunctiveState",
    "ParallelDagState",
    "PermutationFlowShopState",
    "ScheduleReport",
    "longest_path_makespan",
]
