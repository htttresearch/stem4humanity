"""Pre-registered CVRP distributions whose objective values route elimination.

This is the machine-readable half of
``docs/vrp-headroom-by-construction.md``.  It is intentionally separate from
the historical twelve-row roster in :mod:`algofinder.benchmark.vrp_distributions`:
those rows and their null results remain immutable evidence, while these four
rows ask a different question by assigning a deployment cost to every vehicle
used.

Tranche 4 (``c06``-``c14``, 2026-09-06) carries the same vehicle-day cost onto the
historical roster's geometries and demand shapes, one row per family, with the
cost fixed per row from the train zone before any validation solve; see
``docs/prereg-headroom-survey-fleet-cost-families.md``.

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
    # ---- tranche 4: the family sweep (2026-09-06), see
    # docs/prereg-headroom-survey-fleet-cost-families.md ----
    Distribution(
        id="c06-fleet-short-routes",
        subproblem="cvrp",
        base_seed=58_000,
        params={
            "n_customers": (60, 80),
            "family": 'uniform',
            "depot_position": 'central',
            "demand_shape": 'uniform',
            "avg_route_size": 3.0,
            "vehicle_fixed_cost": 5600.0,
        },
        exploit=(
            "d02's geometry (three customers per route) with a vehicle-day cost of 6x the baseline's train-zone per-route travel (926): many short routes, each elimination worth one whole route's travel"
        ),
        intended_specialization=(
            "eliminate a route by capacity-feasible ejection chain, descend, keep only a complete-objective improvement"
        ),
        cost_of_not_knowing=(
            "one avoidable vehicle per instance where the chain closes; the robustness probe in vrp-headroom-by-construction.md section 10.3 saw +1.65% here with a per-instance fixed cost"
        ),
        specialist_solver="vrp-spec-fleet-cost",
        tranche=4,
        metadata={
            "study": "fleet-cost-families",
            "axis": "family x vehicle_fixed_cost",
            "fixed_cost_rule": "6x mean per-route travel of vrp-ils at F=0 on 8 train instances, 1.0 s, rounded to 100",
            "prediction": "indicative +1.652% (n=32, not pre-registered); prediction: clears the gate",
            "added": "2026-09-06, docs/prereg-headroom-survey-fleet-cost-families.md",
        },
    ),
    Distribution(
        id="c07-fleet-heavy-tail",
        subproblem="cvrp",
        base_seed=59_000,
        params={
            "n_customers": (60, 80),
            "family": 'uniform',
            "depot_position": 'central',
            "demand_shape": 'small-large',
            "avg_route_size": 8.0,
            "vehicle_fixed_cost": 7200.0,
        },
        exploit=(
            "d06's bimodal demand (a heavy minority of large customers) with a vehicle-day cost of 6x per-route travel (1202): large customers pin the packing, small ones are the slack the chain moves"
        ),
        intended_specialization=(
            "the same ejection chain; small customers are cheap to eject and reinsert, so chains close where relocate/swap are blocked by the large ones"
        ),
        cost_of_not_knowing=(
            "one avoidable vehicle per instance where the chain closes; section 10.3 saw +4.75%, the largest effect the project has measured"
        ),
        specialist_solver="vrp-spec-fleet-cost",
        tranche=4,
        metadata={
            "study": "fleet-cost-families",
            "axis": "family x vehicle_fixed_cost",
            "fixed_cost_rule": "6x mean per-route travel of vrp-ils at F=0 on 8 train instances, 1.0 s, rounded to 100",
            "prediction": "indicative +4.748% (n=32); prediction: clears the gate, the largest row",
            "added": "2026-09-06, docs/prereg-headroom-survey-fleet-cost-families.md",
        },
    ),
    Distribution(
        id="c08-fleet-suburbs",
        subproblem="cvrp",
        base_seed=60_000,
        params={
            "n_customers": (70, 90),
            "family": 'clustered',
            "depot_position": 'central',
            "demand_shape": 'uniform',
            "avg_route_size": 10.0,
            "vehicle_fixed_cost": 5600.0,
        },
        exploit=(
            "d04's clustered map with a vehicle-day cost of 6x per-route travel (931): the only slack for a displaced customer is in another suburb"
        ),
        intended_specialization=(
            "the same ejection chain; expected to close rarely because reinsertion across clusters costs more than a vehicle saves"
        ),
        cost_of_not_knowing=(
            "small; section 10.3 saw +0.56% undetected (route delta -0.06)"
        ),
        specialist_solver="vrp-spec-fleet-cost",
        tranche=4,
        metadata={
            "study": "fleet-cost-families",
            "axis": "family x vehicle_fixed_cost",
            "fixed_cost_rule": "6x mean per-route travel of vrp-ils at F=0 on 8 train instances, 1.0 s, rounded to 100",
            "prediction": "indicative +0.564% (CI -0.09..+1.48, n=32); prediction: below the gate or underpowered -- the family effect",
            "added": "2026-09-06, docs/prereg-headroom-survey-fleet-cost-families.md",
        },
    ),
    Distribution(
        id="c09-fleet-barrier",
        subproblem="cvrp",
        base_seed=61_000,
        params={
            "n_customers": (60, 80),
            "family": 'barrier',
            "depot_position": 'eccentric',
            "demand_shape": 'uniform',
            "avg_route_size": 8.0,
            "vehicle_fixed_cost": 10600.0,
        },
        exploit=(
            "d09's river-with-bridges metric with a vehicle-day cost of 6x per-route travel (1771): slack on the other bank is expensive to reach"
        ),
        intended_specialization=(
            "the same ejection chain; expected to close rarely"
        ),
        cost_of_not_knowing=(
            "small; section 10.3 saw +0.23% undetected (route delta -0.03)"
        ),
        specialist_solver="vrp-spec-fleet-cost",
        tranche=4,
        metadata={
            "study": "fleet-cost-families",
            "axis": "family x vehicle_fixed_cost",
            "fixed_cost_rule": "6x mean per-route travel of vrp-ils at F=0 on 8 train instances, 1.0 s, rounded to 100",
            "prediction": "indicative +0.225% (CI -0.09..+0.79, n=32); prediction: resolved null or underpowered",
            "added": "2026-09-06, docs/prereg-headroom-survey-fleet-cost-families.md",
        },
    ),
    Distribution(
        id="c10-fleet-long-radial",
        subproblem="cvrp",
        base_seed=62_000,
        params={
            "n_customers": (90, 110),
            "family": 'uniform',
            "depot_position": 'eccentric',
            "demand_shape": 'uniform',
            "avg_route_size": 25.0,
            "vehicle_fixed_cost": 15900.0,
        },
        exploit=(
            "d03's eccentric depot and 25-customer routes with a vehicle-day cost of 6x per-route travel (2658): 4-5 routes per instance at 88% fill, so the fleet is at its packing bound"
        ),
        intended_specialization=(
            "none should be available: with k-1 routes the demand does not fit (0.884 x 4.5 / 3.5 > 1 on train), so the chain cannot close"
        ),
        cost_of_not_knowing=(
            "zero if the packing bound binds; this row is the packing-bound control for the family sweep -- a high fixed cost alone must not produce headroom"
        ),
        specialist_solver="vrp-spec-fleet-cost",
        tranche=4,
        metadata={
            "study": "fleet-cost-families",
            "axis": "family x vehicle_fixed_cost",
            "fixed_cost_rule": "6x mean per-route travel of vrp-ils at F=0 on 8 train instances, 1.0 s, rounded to 100",
            "prediction": "prediction: null or worse (the specialist spends budget on chains that cannot close)",
            "added": "2026-09-06, docs/prereg-headroom-survey-fleet-cost-families.md",
        },
    ),
    Distribution(
        id="c11-fleet-random-clustered",
        subproblem="cvrp",
        base_seed=63_000,
        params={
            "n_customers": (80, 100),
            "family": 'random-clustered',
            "depot_position": 'random',
            "demand_shape": 'uniform',
            "avg_route_size": 12.0,
            "vehicle_fixed_cost": 9000.0,
        },
        exploit=(
            "d08's half-clustered, half-uniform map with a random depot and a vehicle-day cost of 6x per-route travel (1507)"
        ),
        intended_specialization=(
            "the same ejection chain; the uniform half supplies cheap reinsertion, the clustered half does not"
        ),
        cost_of_not_knowing=(
            "between c04 and c08; unmeasured before"
        ),
        specialist_solver="vrp-spec-fleet-cost",
        tranche=4,
        metadata={
            "study": "fleet-cost-families",
            "axis": "family x vehicle_fixed_cost",
            "fixed_cost_rule": "6x mean per-route travel of vrp-ils at F=0 on 8 train instances, 1.0 s, rounded to 100",
            "prediction": "prediction: positive, between the uniform and the clustered rows; may be underpowered at n=64",
            "added": "2026-09-06, docs/prereg-headroom-survey-fleet-cost-families.md",
        },
    ),
    Distribution(
        id="c12-fleet-unitary",
        subproblem="cvrp",
        base_seed=64_000,
        params={
            "n_customers": (70, 90),
            "family": 'uniform',
            "depot_position": 'central',
            "demand_shape": 'unitary',
            "avg_route_size": 9.0,
            "vehicle_fixed_cost": 7400.0,
        },
        exploit=(
            "d10's unit demands (capacity 9) with a vehicle-day cost of 6x per-route travel (1236): any customer fits any slack slot, so chains always close if slack exists"
        ),
        intended_specialization=(
            "the same ejection chain; here the barrier is purely that every single relocate is distance-worsening until the route is empty"
        ),
        cost_of_not_knowing=(
            "one avoidable vehicle where total slack >= 9; ruin-recreate can also empty a light route by itself, so the gap to the baseline should be smaller than c04's"
        ),
        specialist_solver="vrp-spec-fleet-cost",
        tranche=4,
        metadata={
            "study": "fleet-cost-families",
            "axis": "family x vehicle_fixed_cost",
            "fixed_cost_rule": "6x mean per-route travel of vrp-ils at F=0 on 8 train instances, 1.0 s, rounded to 100",
            "prediction": "prediction: clears the gate, smaller than c04 (compare c05 +0.83%)",
            "added": "2026-09-06, docs/prereg-headroom-survey-fleet-cost-families.md",
        },
    ),
    Distribution(
        id="c13-fleet-large-n",
        subproblem="cvrp",
        base_seed=65_000,
        params={
            "n_customers": (150, 200),
            "family": 'uniform',
            "depot_position": 'central',
            "demand_shape": 'large',
            "avg_route_size": 4.0,
            "vehicle_fixed_cost": 5300.0,
        },
        exploit=(
            "c04's packing regime (large demands, four per route, 92% fill) at 150-200 customers and 45 routes, with a vehicle-day cost of 6x per-route travel (891); the scale probe"
        ),
        intended_specialization=(
            "the same ejection chain, with many more candidate targets per instance and fewer ILS iterations at the 2 s budget"
        ),
        cost_of_not_knowing=(
            "several avoidable vehicles per instance; unmeasured at this size"
        ),
        specialist_solver="vrp-spec-fleet-cost",
        tranche=4,
        metadata={
            "study": "fleet-cost-families",
            "axis": "family x vehicle_fixed_cost",
            "fixed_cost_rule": "6x mean per-route travel of vrp-ils at F=0 on 8 train instances, 1.0 s, rounded to 100",
            "prediction": "prediction: clears the gate; route delta larger than c04's -0.66, percent gain of the same order",
            "added": "2026-09-06, docs/prereg-headroom-survey-fleet-cost-families.md",
        },
    ),
    Distribution(
        id="c14-fleet-medium-routes",
        subproblem="cvrp",
        base_seed=66_000,
        params={
            "n_customers": (60, 80),
            "family": 'uniform',
            "depot_position": 'central',
            "demand_shape": 'uniform',
            "avg_route_size": 8.0,
            "vehicle_fixed_cost": 7500.0,
        },
        exploit=(
            "d01's control geometry (uniform map, uniform demand, eight per route, 94% fill) with a vehicle-day cost of 6x per-route travel (1254): fleet cost on the roster's negative-control map"
        ),
        intended_specialization=(
            "the same ejection chain"
        ),
        cost_of_not_knowing=(
            "one avoidable vehicle where the chain closes; sits between c04 (4 per route) and c05 (10 per route)"
        ),
        specialist_solver="vrp-spec-fleet-cost",
        tranche=4,
        metadata={
            "study": "fleet-cost-families",
            "axis": "family x vehicle_fixed_cost",
            "fixed_cost_rule": "6x mean per-route travel of vrp-ils at F=0 on 8 train instances, 1.0 s, rounded to 100",
            "prediction": "prediction: clears the gate, around +1%",
            "added": "2026-09-06, docs/prereg-headroom-survey-fleet-cost-families.md",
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
