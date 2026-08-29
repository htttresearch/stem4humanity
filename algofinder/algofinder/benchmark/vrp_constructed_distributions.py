"""Pre-registered CVRP distributions whose objective values route elimination.

This is the machine-readable half of
``docs/vrp-headroom-by-construction.md``.  It is intentionally separate from
the historical twelve-row roster in :mod:`algofinder.benchmark.vrp_distributions`:
those rows and their null results remain immutable evidence, while these four
rows ask a different question by assigning a deployment cost to every vehicle
used.

The declarations in this module were committed before the generator accepted
``vehicle_fixed_cost`` and before any train or validation instance from these
seed zones was solved.  Keep the prose cards and these parameters together.
"""

from __future__ import annotations

from algofinder.benchmark.vrp_distributions import Distribution


CONSTRUCTED_ROSTER: tuple[Distribution, ...] = (
    Distribution(
        id="c01-fleet-cost-control",
        subproblem="cvrp",
        base_seed=53_000,
        params={
            "n_customers": (60, 80),
            "family": "uniform",
            "depot_position": "central",
            "demand_shape": "large",
            "avg_route_size": 4.0,
            "vehicle_fixed_cost": 0.0,
        },
        exploit="none -- the per-vehicle cost is zero",
        intended_specialization=(
            "run the fleet-cost ejection-chain specialist despite there being "
            "no value in eliminating a route; it must not beat the general "
            "baseline on this negative control"
        ),
        cost_of_not_knowing=(
            "zero.  If the mismatched specialist clears the headroom gate, "
            "the apparatus is rewarding implementation differences or timing "
            "noise and every positive fixed-cost row is void."
        ),
        specialist_solver="vrp-spec-fleet-cost",
        tranche=3,
        metadata={
            "study": "headroom-by-construction",
            "axis": "vehicle_fixed_cost",
            "fixed_cost_level": "control",
        },
    ),
    Distribution(
        id="c02-fleet-cost-low",
        subproblem="cvrp",
        base_seed=54_000,
        params={
            "n_customers": (60, 80),
            "family": "uniform",
            "depot_position": "central",
            "demand_shape": "large",
            "avg_route_size": 4.0,
            "vehicle_fixed_cost": 2_000.0,
        },
        exploit=(
            "each extra vehicle costs 2,000 distance-equivalent units, below "
            "the previously observed one-route elimination crossover"
        ),
        intended_specialization=(
            "use an ejection chain to empty a route, then fully descend and "
            "keep the result only when the complete fixed-cost objective falls"
        ),
        cost_of_not_knowing=(
            "the general improving neighbourhood cannot cross a temporarily "
            "worse capacity-feasible assignment to remove a vehicle, although "
            "this low cost may correctly be too small to pay for that move"
        ),
        specialist_solver="vrp-spec-fleet-cost",
        tranche=3,
        metadata={
            "study": "headroom-by-construction",
            "axis": "vehicle_fixed_cost",
            "fixed_cost_level": "low",
        },
    ),
    Distribution(
        id="c03-fleet-cost-medium",
        subproblem="cvrp",
        base_seed=55_000,
        params={
            "n_customers": (60, 80),
            "family": "uniform",
            "depot_position": "central",
            "demand_shape": "large",
            "avg_route_size": 4.0,
            "vehicle_fixed_cost": 6_000.0,
        },
        exploit=(
            "each extra vehicle costs 6,000 distance-equivalent units, just "
            "above the one-instance crossover reported by the prior study"
        ),
        intended_specialization=(
            "cross the capacity barrier with route-targeted ejection chains, "
            "then re-optimize travel and accept only an objective improvement"
        ),
        cost_of_not_knowing=(
            "near-full routes make relocate and swap sequences infeasible or "
            "locally worsening, so a solver without a route-elimination move "
            "can pay for one avoidable vehicle on the deployment objective"
        ),
        specialist_solver="vrp-spec-fleet-cost",
        tranche=3,
        metadata={
            "study": "headroom-by-construction",
            "axis": "vehicle_fixed_cost",
            "fixed_cost_level": "medium",
        },
    ),
    Distribution(
        id="c04-fleet-cost-high",
        subproblem="cvrp",
        base_seed=56_000,
        params={
            "n_customers": (60, 80),
            "family": "uniform",
            "depot_position": "central",
            "demand_shape": "large",
            "avg_route_size": 4.0,
            "vehicle_fixed_cost": 10_000.0,
        },
        exploit=(
            "each extra vehicle costs 10,000 distance-equivalent units, so "
            "fleet count dominates the local travel penalty of re-partitioning"
        ),
        intended_specialization=(
            "explicitly eliminate a route by ejection chain, repair and full "
            "descent, without ever accepting a worse complete objective"
        ),
        cost_of_not_knowing=(
            "the generic search can improve arcs indefinitely while remaining "
            "one vehicle above a reachable packing because none of its atomic "
            "moves can traverse the full capacity barrier"
        ),
        specialist_solver="vrp-spec-fleet-cost",
        tranche=3,
        metadata={
            "study": "headroom-by-construction",
            "axis": "vehicle_fixed_cost",
            "fixed_cost_level": "high",
        },
    ),
    Distribution(
        id="c05-fleet-cost-loose-packing",
        subproblem="cvrp",
        base_seed=57_000,
        params={
            "n_customers": (60, 80),
            "family": "uniform",
            "depot_position": "central",
            "demand_shape": "large",
            "avg_route_size": 10.0,
            "vehicle_fixed_cost": 10_000.0,
        },
        exploit=(
            "the same high vehicle-day cost as c04 with the capacity barrier "
            "removed: routes average ten customers rather than four, so mean "
            "fill is far below c04's 93% and ordinary relocate, swap and "
            "2-opt* moves are not capacity-blocked"
        ),
        intended_specialization=(
            "none should be available.  The ejection chain exists to cross a "
            "capacity barrier; with slack in every route the corrected generic "
            "descent can consolidate routes on its own"
        ),
        cost_of_not_knowing=(
            "zero, if the mechanism claim is right.  This row is the "
            "discriminating control: it holds the objective fixed at c04's "
            "level and removes only the tightness, so a gain here would show "
            "the specialist's advantage is a general missing operator rather "
            "than the planted packing structure"
        ),
        specialist_solver="vrp-spec-fleet-cost",
        tranche=3,
        metadata={
            "study": "headroom-by-construction",
            "axis": "capacity_tightness",
            "fixed_cost_level": "high",
            "added": "2026-08-29, after the original pre-registration; see the "
                     "study document section 7",
        },
    ),
)

CONSTRUCTED_BY_ID: dict[str, Distribution] = {
    entry.id: entry for entry in CONSTRUCTED_ROSTER
}
FLEET_COST_DISTRIBUTIONS: tuple[str, ...] = tuple(
    entry.id for entry in CONSTRUCTED_ROSTER
)


__all__ = [
    "CONSTRUCTED_BY_ID",
    "CONSTRUCTED_ROSTER",
    "FLEET_COST_DISTRIBUTIONS",
]
