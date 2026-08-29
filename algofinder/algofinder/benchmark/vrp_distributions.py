"""The VRP deployment-distribution roster and its seed-zone protocol.

Thesis section 7 asks for distributions "with known exploitable structure",
declared *before* any measurement, so a specialization can be scored against
ground truth rather than inferred after the fact.  This module is the machine
readable half of that pre-registration; ``docs/vrp-headroom-roster.md`` is the
prose half and carries the "known exploit" card for every entry here.

Two things live here and nothing else:

**The roster.**  Twelve CVRP/VRPTW deployment distributions, each one a fixed
point in the generator's existing parameter space (:mod:`algofinder.instances.vrp`),
each with a planted, human-describable exploit and a named intended
specialization.  No new generator axis was added: every distribution is a
setting of ``family`` / ``depot_position`` / ``demand_shape`` /
``avg_route_size`` / ``n_customers`` / ``bridges`` that already existed.

**The seed zones.**  Three disjoint zones per distribution, following the
existing split vocabulary in :mod:`algofinder.benchmark.compiler`
(``FIT_ROLES`` = train/validation, ``EVAL_SPLITS`` = the ``test_*`` family):

``train`` (agent-visible)
    Where a specialist -- human or found -- is written and tuned.  Fully
    visible, unmetered.
``validation`` (metered, aggregate-only)
    Where **headroom is measured**.  Nothing is tuned here, and only
    aggregates leave it: a headroom table is exactly an aggregate.
``challenge`` (held out, evaluator-only)
    Reserved for the confirmatory evaluation of whatever a campaign
    eventually finds.  **This module never generates it.**  The seed is not
    a committed constant: it is derived from a key that lives outside the
    repository (``ALGOFINDER_CHALLENGE_KEY``), so a document or manifest
    produced here cannot leak challenge instances to an agent, which is the
    property ``agents/contracts.py`` enforces at the contract level.

The zones are disjoint by seed, and because every generator here is a pure
function of its seed, disjoint seeds mean disjoint instances -- the same
guarantee ``compiler._check_lineage_leakage`` checks structurally for the TSP
suites.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

from algofinder.instances.vrp import (
    generate_cvrp_instances,
    generate_vrptw_instances,
)
from algofinder.problems.base import Instance
from algofinder.problems.vrp import CVRPState, VRPTWState

#: Seed offsets that separate the three zones.  Every distribution's own
#: ``base_seed`` is added to these, and the roster keeps base seeds far
#: enough apart that no two distributions can collide inside a zone.
TRAIN_OFFSET = 0
VALIDATION_OFFSET = 300_000

#: The split label each zone is recorded under, so the existing
#: ``FIT_ROLES`` / ``EVAL_SPLITS`` vocabulary keeps working unchanged.
ZONE_SPLITS = {
    "train": "train",
    "validation": "validation",
    "challenge": "test_iid",
}

CHALLENGE_KEY_ENV = "ALGOFINDER_CHALLENGE_KEY"


@dataclass(frozen=True)
class Distribution:
    """One declared deployment distribution and its planted exploit."""

    id: str
    subproblem: str
    base_seed: int
    params: Mapping[str, Any]
    exploit: str
    """What structure is planted, in one sentence a human can check."""

    intended_specialization: str
    """What a specialist is supposed to *do* about that structure."""

    cost_of_not_knowing: str
    """What it should cost a general solver not to know -- the mechanism the
    headroom is expected to come from, stated before it is measured."""

    specialist_solver: str | None = None
    """The hand-specialist built for this distribution, when one exists."""

    tranche: int = 0
    """1 for the first tranche (specialist built and headroom measured here),
    0 for a declared-but-not-yet-built entry."""

    notes: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------

    def seed_for(self, zone: str) -> int:
        """The generator seed of one zone, or raise for ``challenge``.

        ``challenge`` deliberately has no committed seed.  Call
        :func:`challenge_seed` with the evaluator's key to obtain it; a
        process without the key cannot construct the zone at all, which is
        what keeps it out of agent-visible artifacts.
        """
        if zone == "train":
            return self.base_seed + TRAIN_OFFSET
        if zone == "validation":
            return self.base_seed + VALIDATION_OFFSET
        if zone == "challenge":
            raise ValueError(
                "the challenge zone has no committed seed; derive it with "
                "challenge_seed() and the evaluator's key"
            )
        raise ValueError(f"unknown zone: {zone!r}")

    def build(self, zone: str, *, count: int, seed: int | None = None) -> list[Instance]:
        """Generate ``count`` instances of this distribution in one zone."""
        split = ZONE_SPLITS[zone]
        resolved = self.seed_for(zone) if seed is None else int(seed)
        generator = (
            generate_vrptw_instances
            if self.subproblem == "vrptw"
            else generate_cvrp_instances
        )
        params = dict(self.params)
        n_customers = params.pop("n_customers")
        instances = generator(
            n_customers, count=count, seed=resolved, split=split, **params
        )
        # Names carry the distribution and the zone: two distributions can
        # share a family and a size band, and a headroom table that cannot
        # tell their instances apart is not a headroom table.
        return [
            replace(
                instance,
                name=f"{self.id}/{zone}/{index:03d}",
                family=self.id,
                data={**instance.data, "distribution": self.id, "zone": zone},
            )
            for index, instance in enumerate(instances)
        ]

    def to_mapping(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "subproblem": self.subproblem,
            "base_seed": self.base_seed,
            "params": dict(self.params),
            "exploit": self.exploit,
            "intended_specialization": self.intended_specialization,
            "cost_of_not_knowing": self.cost_of_not_knowing,
            "specialist_solver": self.specialist_solver,
            "tranche": self.tranche,
            "notes": self.notes,
            "metadata": dict(self.metadata),
            "seeds": {
                "train": self.seed_for("train"),
                "validation": self.seed_for("validation"),
                "challenge": "derived from ALGOFINDER_CHALLENGE_KEY; never committed",
            },
        }


def challenge_seed(distribution: Distribution | str, key: str | None = None) -> int:
    """Derive the evaluator-only challenge seed for one distribution.

    ``key`` defaults to ``ALGOFINDER_CHALLENGE_KEY``.  Without a key this
    raises rather than falling back to a default, because a guessable
    challenge zone is not a challenge zone.
    """
    name = distribution.id if isinstance(distribution, Distribution) else str(distribution)
    key = key if key is not None else os.environ.get(CHALLENGE_KEY_ENV)
    if not key:
        raise RuntimeError(
            f"the challenge zone needs {CHALLENGE_KEY_ENV}; it is held by the "
            "evaluator and must never be committed or handed to an agent"
        )
    digest = hashlib.sha256(f"{key}:{name}".encode("utf-8")).hexdigest()
    return 600_000 + int(digest[:12], 16) % 100_000_000


# ----------------------------------------------------------------------
# the roster
# ----------------------------------------------------------------------
#
# Read the "known exploit" cards in docs/vrp-headroom-roster.md alongside
# this table; the prose there is the pre-registration and these are the
# parameters that realize it.

ROSTER: tuple[Distribution, ...] = (
    Distribution(
        id="d01-uniform-control",
        subproblem="cvrp",
        base_seed=41_000,
        params={
            "n_customers": (60, 80),
            "family": "uniform",
            "depot_position": "central",
            "demand_shape": "uniform",
            "avg_route_size": 8.0,
        },
        exploit="none -- this is the negative control",
        intended_specialization=(
            "there is nothing to specialize to; a specialist should not beat "
            "the general baseline here"
        ),
        cost_of_not_knowing=(
            "nothing.  If this distribution shows headroom, the apparatus is "
            "measuring machine noise rather than structure, and every other "
            "row in the table is suspect."
        ),
        tranche=1,
        specialist_solver="vrp-spec-clusters",
        notes=(
            "measured with a specialist built for a *different* distribution "
            "(the cluster one), which is the cheapest available falsification "
            "test: it should lose here."
        ),
    ),
    Distribution(
        id="d02-short-routes",
        subproblem="cvrp",
        base_seed=42_000,
        params={
            "n_customers": (60, 80),
            "family": "uniform",
            "depot_position": "central",
            "demand_shape": "uniform",
            "avg_route_size": 3.0,
        },
        exploit=(
            "every route holds about three customers, so the instance is far "
            "more a capacitated clustering problem than a routing one: the "
            "depot arcs dominate the cost and the *partition* decides almost "
            "everything."
        ),
        intended_specialization=(
            "re-optimize pairs of nearby routes to proven optimality.  A "
            "union of two routes is six or seven customers, which Held-Karp "
            "settles exactly over every capacity-feasible two-way split, so "
            "the specialist replaces heuristic inter-route moves with an "
            "exact one on a subproblem small enough to afford it."
        ),
        cost_of_not_knowing=(
            "the general ILS reaches this partition only through sequences of "
            "or-opt / swap / 2-opt* moves that each have to be individually "
            "improving; the exact pair re-optimization crosses cost barriers "
            "no single one of those moves can."
        ),
        tranche=1,
        specialist_solver="vrp-spec-short-routes",
    ),
    Distribution(
        id="d03-long-radial",
        subproblem="cvrp",
        base_seed=43_000,
        params={
            "n_customers": (90, 110),
            "family": "uniform",
            "depot_position": "eccentric",
            "demand_shape": "uniform",
            "avg_route_size": 25.0,
        },
        exploit=(
            "the depot sits in a corner and routes are long, so an optimal "
            "plan is a fan of angular sectors: each vehicle drives out along "
            "one bearing, serves a wedge, and comes back."
        ),
        intended_specialization=(
            "construct by sweep (sort by polar angle around the depot, cut at "
            "capacity) instead of by savings merges, and perturb by *sector* "
            "-- remove an angular wedge, which is the removal whose repair can "
            "move a whole bearing from one vehicle to the next."
        ),
        cost_of_not_knowing=(
            "radial ruin removes a compact disc of customers, which on a "
            "25-stop route usually lands inside a single route and repairs "
            "back to where it came from; the sector is the move that changes "
            "the partition."
        ),
        tranche=1,
        specialist_solver="vrp-spec-long-radial",
    ),
    Distribution(
        id="d04-suburbs",
        subproblem="cvrp",
        base_seed=44_000,
        params={
            "n_customers": (70, 90),
            "family": "clustered",
            "depot_position": "central",
            "demand_shape": "uniform",
            "avg_route_size": 10.0,
        },
        exploit=(
            "customers sit in four tight suburbs (sigma = 6% of the grid) "
            "around an empty core with the depot in it, so inter-suburb arcs "
            "cost an order of magnitude more than intra-suburb ones."
        ),
        intended_specialization=(
            "cluster first, route second: recover the four suburbs, split "
            "each by capacity, and perturb by emptying one suburb entirely so "
            "its internal partition is rebuilt from scratch."
        ),
        cost_of_not_knowing=(
            "a general solver has to discover the cluster boundary through "
            "candidate lists that are already mostly intra-cluster, so the "
            "expected gain is small -- this row exists to find out how small."
        ),
        tranche=1,
        specialist_solver="vrp-spec-clusters",
    ),
    Distribution(
        id="d05-quadrant-demand",
        subproblem="cvrp",
        base_seed=45_000,
        params={
            "n_customers": (70, 90),
            "family": "clustered",
            "depot_position": "central",
            "demand_shape": "quadrant",
            "avg_route_size": 8.0,
        },
        exploit=(
            "demand is a deterministic function of geometry: customers in the "
            "north-east and south-west quadrants draw 51-100, the other two "
            "draw 1-50.  Load is predictable from coordinates alone."
        ),
        intended_specialization=(
            "read the quadrant, and pair a heavy-quadrant chunk with a light-"
            "quadrant chunk so every vehicle leaves nearly full without the "
            "packing search ever running."
        ),
        cost_of_not_knowing=(
            "the general solver sees demand only as a per-customer number and "
            "has to rediscover the geometric coupling one insertion at a time."
        ),
        tranche=2,
        specialist_solver="vrp-spec-quadrant",
        notes=(
            "the coupling is stronger than the card first stated: the family "
            "is 'clustered' with sigma = 6% of the grid, so a suburb almost "
            "never straddles a quadrant boundary and each suburb is "
            "essentially all-heavy or all-light.  The assignment question is "
            "therefore where the vehicles that straddle a heavy and a light "
            "region go, not which customers are heavy."
        ),
    ),
    Distribution(
        id="d06-heavy-tail-demand",
        subproblem="cvrp",
        base_seed=46_000,
        params={
            "n_customers": (60, 80),
            "family": "uniform",
            "depot_position": "central",
            "demand_shape": "small-large",
            "avg_route_size": 8.0,
        },
        exploit=(
            "15% of customers draw 30-50 units against a background of 1-5, so "
            "a handful of heavy customers decide the packing and everyone else "
            "is filler."
        ),
        intended_specialization=(
            "seed one heavy customer per route and fill around it, and bias "
            "removal towards demand: relocating a heavy customer changes the "
            "packing, relocating a light one almost never does."
        ),
        cost_of_not_knowing=(
            "uniform-probability radial ruin spends roughly 85% of its removals "
            "on customers whose placement is nearly free to change, so most "
            "perturbation effort buys nothing."
        ),
        tranche=1,
        specialist_solver="vrp-spec-heavy-tail",
    ),
    Distribution(
        id="d07-large-demand-tight",
        subproblem="cvrp",
        base_seed=47_000,
        params={
            "n_customers": (60, 80),
            "family": "uniform",
            "depot_position": "central",
            "demand_shape": "large",
            "avg_route_size": 4.0,
        },
        exploit=(
            "demands span 1-100 with only four customers per route, so the "
            "instance is a bin-packing problem with a routing tie-break."
        ),
        intended_specialization=(
            "pack first (first-fit-decreasing to the certified minimum fleet), "
            "route second, and reject any move that raises the route count."
        ),
        cost_of_not_knowing=(
            "distance-driven savings merges stall early against capacity and "
            "leave a fleet above the bin-packing bound."
        ),
        tranche=2,
        specialist_solver="vrp-spec-large-demand",
        notes=(
            "the 'pack first to the certified minimum fleet' half of the "
            "intended specialization was measured and is WRONG.  vrp-ils does "
            "sit exactly one route above the Martello-Toth L2 bound on every "
            "train instance and a packing into the bound is reachable, but "
            "routing it costs 20-90% more, and an ejection-chain elimination "
            "of one route from vrp-ils's own solution, fully descended, still "
            "costs 32% more.  vehicle_fixed_cost is 0.0 and the fleet is "
            "unlimited, so a route costs its two depot legs and nothing else "
            "while a 98%-full packing leaves no freedom in which customers "
            "share a vehicle.  The built specialist keeps the other half -- "
            "at 93% mean fill nearly every inter-route move is capacity "
            "blocked, so it adds the exact two-route re-partition, which "
            "scores every capacity-feasible two-way split of a union of six "
            "to ten customers."
        ),
    ),
    Distribution(
        id="d08-random-clustered",
        subproblem="cvrp",
        base_seed=48_000,
        params={
            "n_customers": (80, 100),
            "family": "random-clustered",
            "depot_position": "random",
            "demand_shape": "uniform",
            "avg_route_size": 12.0,
        },
        exploit=(
            "exactly half the customers are drawn around four centres and half "
            "uniformly, so the instance contains two regimes at once."
        ),
        intended_specialization=(
            "detect which regime each customer is in (local density) and use a "
            "different candidate width and removal operator for each."
        ),
        cost_of_not_knowing=(
            "one global candidate width is wrong for both halves: too narrow "
            "for the sparse half, wastefully wide for the dense one."
        ),
    ),
    Distribution(
        id="d09-barrier-one-bridge",
        subproblem="cvrp",
        base_seed=49_000,
        params={
            "n_customers": (60, 80),
            "family": "barrier",
            "depot_position": "eccentric",
            "demand_shape": "uniform",
            "avg_route_size": 8.0,
            "bridges": 1,
        },
        exploit=(
            "a river splits the city and there is exactly one bridge, so the "
            "metric is non-Euclidean and every cross-river arc is routed "
            "through one gate.  The depot is on one bank, so the far bank is "
            "reachable only through that gate."
        ),
        intended_specialization=(
            "*soft* bank awareness: construct per bank, then let the search "
            "cross freely, and aim the perturbation at the gate -- remove the "
            "customers nearest the bridge on both banks, which is where the "
            "only decisions that involve the barrier live."
        ),
        cost_of_not_knowing=(
            "the general solver spends removals uniformly over the map while "
            "every barrier-related decision is concentrated at one gate."
        ),
        tranche=1,
        specialist_solver="vrp-spec-barrier",
        notes=(
            "docs/problem-class-lineup.md section 5.1 records a *negative* "
            "barrier probe: a hard side-split specialist lost to vrp-ils by "
            "3.23% at three bridges and tied at one.  That document's own "
            "diagnosis is that the specialist was wrong, not the family -- "
            "'route within a side, and when you must cross, cross at the "
            "nearest bridge' is the specialization it names as untried.  This "
            "row builds that one: nothing is forbidden, only the construction "
            "and the ruin are bank-aware, and the bridge count is one so the "
            "gate is unambiguous."
        ),
    ),
    Distribution(
        id="d10-unitary-balanced",
        subproblem="cvrp",
        base_seed=50_000,
        params={
            "n_customers": (70, 90),
            "family": "uniform",
            "depot_position": "central",
            "demand_shape": "unitary",
            "avg_route_size": 9.0,
        },
        exploit=(
            "every demand is 1, so capacity is a pure cardinality constraint: "
            "each route holds exactly nine customers and no packing search is "
            "needed at all."
        ),
        intended_specialization=(
            "balanced k-medoid partition into equal-cardinality routes, then "
            "TSP within each; every capacity check in the inner loop becomes a "
            "length check that can be maintained in O(1)."
        ),
        cost_of_not_knowing=(
            "the general solver re-derives a load sum on every candidate move "
            "for a constraint that is a constant."
        ),
        tranche=2,
        specialist_solver="vrp-spec-unitary",
        notes=(
            "the packing half of this card is already solved by the baseline: "
            "vrp-ils reaches ceil(n/9) routes with every route at exactly "
            "nine on every train instance.  What the exact cardinality really "
            "buys is (a) an O(1) capacity predicate in place of a demand-"
            "vector sum, and (b) the observation that relocation is dead when "
            "every route is full, so the surviving inter-route move is the "
            "cardinality-preserving three-route cyclic transfer."
        ),
    ),
    Distribution(
        id="d11-vrptw-rush-hour",
        subproblem="vrptw",
        base_seed=51_000,
        params={
            "n_customers": (40, 55),
            "family": "uniform",
            "depot_position": "central",
            "demand_shape": "uniform",
            "avg_route_size": 8.0,
            "window_width": (120.0, 300.0),
            "windowed_fraction": 0.4,
            "service_time": 10.0,
            "slack": 1.35,
        },
        exploit=(
            "only 40% of customers have a real time window; the other 60% are "
            "open all day.  The constrained minority forms the skeleton of "
            "every feasible plan."
        ),
        intended_specialization=(
            "schedule the windowed customers first into a feasible skeleton, "
            "then insert the open customers as pure distance fill, and never "
            "spend a time-feasibility scan on a move that touches only open "
            "customers."
        ),
        cost_of_not_knowing=(
            "the general solver runs a forward time scan on every candidate "
            "move, so most of its feasibility work is spent proving that an "
            "unconstrained customer is unconstrained."
        ),
    ),
    Distribution(
        id="d12-vrptw-tight-clustered",
        subproblem="vrptw",
        base_seed=52_000,
        params={
            "n_customers": (40, 55),
            "family": "clustered",
            "depot_position": "central",
            "demand_shape": "uniform",
            "avg_route_size": 8.0,
            "window_width": (100.0, 240.0),
            "windowed_fraction": 1.0,
            "service_time": 10.0,
            "slack": 1.25,
        },
        exploit=(
            "windows are narrow and every customer has one, and because the "
            "witness routing that generated them visited each cluster in one "
            "sweep, temporal and spatial neighbourhoods coincide."
        ),
        intended_specialization=(
            "make candidate lists space-*and*-time nearest, so the search "
            "never evaluates a geometrically close move that is temporally "
            "impossible."
        ),
        cost_of_not_knowing=(
            "a purely spatial candidate list on a tight-window instance is "
            "mostly infeasible moves; the effective branching factor is far "
            "below the nominal k and the solver does not know it."
        ),
    ),
)

BY_ID: dict[str, Distribution] = {entry.id: entry for entry in ROSTER}

#: The first tranche: the distributions a hand-specialist was actually built
#: for.  Chosen for structural variety rather than for likely success --
#: exact small-subproblem optimization, angular geometry, spatial clustering,
#: demand structure, a non-Euclidean metric, and one negative control.
TRANCHE_ONE: tuple[str, ...] = tuple(
    entry.id for entry in ROSTER if entry.tranche == 1
)

#: The second tranche: the *packing* axis.  Every tranche-one specialist
#: attacks routing or geometry -- tour order, angular structure, spatial
#: clustering, a non-Euclidean metric.  None attacks the assignment problem
#: underneath CVRP: which customers share a vehicle, under capacity.  These
#: three are the distributions the generator's demand axis was built for.
TRANCHE_TWO: tuple[str, ...] = tuple(
    entry.id for entry in ROSTER if entry.tranche == 2
)

#: Every roster entry that has a hand-specialist, in roster order.
WITH_SPECIALIST: tuple[str, ...] = tuple(
    entry.id for entry in ROSTER if entry.specialist_solver
)


def build_state(instance: Instance) -> CVRPState:
    """The problem state for one roster instance (CVRP or VRPTW)."""
    data = instance.data
    if instance.subproblem == "vrptw":
        return VRPTWState(
            instance.name,
            data["demands"],
            data["capacity"],
            data["time_windows"],
            data["service_times"],
            points=data.get("points"),
            distances=data.get("distances"),
            rounding=data.get("rounding", "exact"),
        )
    return CVRPState(
        instance.name,
        data["demands"],
        data["capacity"],
        points=data.get("points"),
        distances=data.get("distances"),
        vehicles=data.get("vehicles"),
        vehicle_fixed_cost=float(data.get("vehicle_fixed_cost", 0.0)),
        rounding=data.get("rounding", "exact"),
    )


def roster_mapping(ids: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """The roster as plain data, for embedding in a results artifact."""
    entries = ROSTER if ids is None else [BY_ID[name] for name in ids]
    return [entry.to_mapping() for entry in entries]


__all__ = [
    "BY_ID",
    "CHALLENGE_KEY_ENV",
    "Distribution",
    "ROSTER",
    "TRANCHE_ONE",
    "TRANCHE_TWO",
    "WITH_SPECIALIST",
    "TRAIN_OFFSET",
    "VALIDATION_OFFSET",
    "ZONE_SPLITS",
    "build_state",
    "challenge_seed",
    "roster_mapping",
]
