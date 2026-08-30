# CVRP headroom by construction: vehicle-day cost

**Status: pre-registration.  Everything through §6 was committed before the
generator accepted these rows and before any train or validation solve was
run.**  Results, including a null, belong after that boundary and must not
rewrite it.

This study follows `vrp-headroom-roster.md`.  That study tested nine
specialists against `vrp-ils` and found zero usable denominators.  Its
diagnosis was specific: every planted fact was already encoded in the static
distance matrix, and every generic operator recomputed its decisions from that
matrix.  A hard-coded specialist was therefore a lower-resolution copy of the
general solver.

This study changes the *objective*, not the map.  A deployed fleet pays a
vehicle-day cost in addition to travel.  Eliminating a vehicle from near-full
routes commonly requires a sequence of temporarily non-improving assignments,
which the generic relocate, swap and 2-opt-star descent cannot traverse as a
single move.  The specialist adds that missing move: a capacity-feasible
ejection chain that empties one route, followed by ordinary full descent.

The machine-readable cards are in
`algofinder/benchmark/vrp_constructed_distributions.py`.

## 1. Direction choice and cost

Four directions from the work brief were considered before choosing this one.

- **Time-dependent travel times:** high cost.  It needs a path- and
  departure-time-dependent problem state, an exact schedule evaluator, and a
  general solver whose every candidate delta is schedule-aware.  Reusing the
  static solver would create a straw baseline.
- **Asymmetric/non-metric cost:** medium-to-high cost.  The current state can
  hold a directed matrix, but 2-opt, segment reversal, savings orientation and
  several constant-time deltas rely on symmetry.  A trustworthy experiment
  starts by replacing those operators with directed-safe ones.
- **Stochastic demand with recourse:** very high cost.  It needs scenario
  semantics, a recourse policy in the solution, common-random-number
  evaluation and an expectation-aware general baseline.  Otherwise the
  apparent gain is simulation noise or withheld information.
- **Multi-period consistency:** very high cost.  It needs a batch-of-days
  state, cross-day feasibility and synchronized moves in the general solver.
  Comparing against the current per-instance solver would be intentionally
  weak.

The chosen **vehicle-day fixed-cost** direction is low-to-medium cost and
already authoritative: `CVRPState`, `RouteModel` and `vrp_lower_bound` all
carry `vehicle_fixed_cost`, and the prior study already built the ejection
chain needed to exploit it.  What remains is to make the generator expose the
axis, make every generic move objective-correct when a route appears or
disappears, and put the chain on a specialist's live path.

## 2. Seed zones and disclosure

The existing zone protocol is unchanged:

- `train = base_seed + 0`: visible; implementation and any tuning live here.
- `validation = base_seed + 300000`: aggregate-only; this is where headroom is
  measured.
- `challenge = test_iid`: seed derived from `ALGOFINDER_CHALLENGE_KEY` and
  never committed or opened by this study.

Base seeds are 53000 through 56000, disjoint from the historical roster.  The
validation generator is sequential, so an extension from 64 to 160 instances
is a strict superset rather than a new draw selected after seeing a result.

## 3. Exploit cards

All four rows use 60–80 customers, uniform coordinates, a central depot,
large demands in `[1, 100]`, and target four customers per route.  The prior
study measured this regime at about 93% mean fill and found that its baseline
was one route above a reachable packing bound while ordinary inter-route moves
were mostly capacity-blocked.  The only changed axis is the vehicle-day cost.

### c01 — `c01-fleet-cost-control` *(negative control)*

`vehicle_fixed_cost = 0`.

**Planted:** nothing.  **Intended specialization:** deliberately run the
fleet-cost specialist where eliminating a vehicle has no fixed-cost value.
**Cost of not knowing:** zero.  If this row clears the gate, implementation or
timing differences—not the planted objective—are producing the effect, and all
other rows are void.

### c02 — `c02-fleet-cost-low`

`vehicle_fixed_cost = 2,000` distance-equivalent units.

**Planted:** a real but deliberately low vehicle-day cost, below the
one-instance elimination crossover reported in the earlier study.
**Intended specialization:** empty a route by ejection chain, fully descend,
and retain it only if the complete objective falls.  **Cost of not knowing:**
possibly zero—the row is intended to locate the lower side of the crossover,
not guaranteed to pass.

### c03 — `c03-fleet-cost-medium`

`vehicle_fixed_cost = 6,000` distance-equivalent units.

**Planted:** a cost just above the prior study's reported 5,401-unit travel
penalty for one route elimination.  The value was fixed from that already
published apparatus result, not from these seeds.  **Intended
specialization:** use a route-targeted ejection chain to cross the capacity
barrier.  **Cost of not knowing:** one avoidable vehicle when ordinary atomic
moves cannot enter the necessary intermediate assignments.

### c04 — `c04-fleet-cost-high`

`vehicle_fixed_cost = 10,000` distance-equivalent units.

**Planted:** fleet count dominates the local travel penalty of
re-partitioning.  **Intended specialization:** the same route-elimination move,
with no change of tuning or implementation from c02/c03.  **Cost of not
knowing:** the fixed cost of a reachable extra vehicle.  This is a
high-cost deployment regime, not evidence about zero-cost classical CVRP.

## 4. Competent general baseline

The general baseline remains `vrp-ils`, but it must pass an objective-correctness
bar before measurement:

1. savings must count the fixed cost saved by merging two non-empty routes;
2. a local move that empties or creates a route must score that route-count
   change, not only its arc delta;
3. ruin/recreate, record-to-record acceptance, incumbent selection, the final
   state cross-check and the lower bound must all use the same complete
   objective;
4. at fixed cost zero, a deterministic iteration-capped differential sweep
   must reproduce the landed solver's costs exactly;
5. on the new rows, every returned solution must pass `CVRPState.verify`, and
   the solver's recorded cost must equal `CVRPState.objective_value`.

This makes the baseline aware of the new problem and its objective.  It does
not receive the specialist's ejection-chain neighbourhood.  A competent
baseline need not contain every specialist move; it must optimize the right
problem strongly and without a known scoring defect.

## 5. Hand-specialist, fixed before measurement

`vrp-spec-fleet-cost` is a superset of the corrected general search:

- the same six savings starts and variable-neighbourhood descent;
- the same radial ruin, regret-2 repair and record-to-record acceptance;
- an additional whole-route ruin half of the time;
- after construction and on promising accepted candidates, try up to six
  non-empty routes in ascending load order as ejection targets;
- for each target, run the existing capacity-feasible ejection chain with at
  most two simultaneously ejected customers and 600 chain steps, fully
  descend the result, and keep the best *complete-objective* improvement;
- never force a fleet count, never accept a worse objective, and fall back to
  the unchanged routing when no chain closes profitably.

No parameter sweep is pre-authorized.  Structural correctness or performance
defects may be fixed from traces and profiles on `train`, and every such change
must be reported.  No implementation choice may use a validation headroom
number.

## 6. Measurement protocol and verdict rule

- baseline: corrected `vrp-ils`, published defaults;
- specialist: `vrp-spec-fleet-cost`, identical configuration on all rows;
- zone: `validation`; challenge remains closed;
- 64 instances initially, one replicate, 2.0-second identical wall-clock
  budget per arm, arms interleaved per instance, sequential at `nice -n 10`;
- canonical paired bootstrap only:
  `report/specialization.py::specialization_recovery`, 10,000 resamples;
- gate: point estimate at least `+0.25%` and confidence-interval lower bound
  above zero;
- power: if a failed row's interval still includes `+0.25%`, extend that row
  to 160 validation instances as a strict pre-registered superset.  Do not
  extend resolved or worse rows;
- negative control: c01 must fail the gate.  If it passes, all rows are void;
- diagnostics: route count, ILS iterations, wall time and certified lower
  bound are recorded.  A positive is interpreted only if it is accompanied by
  a route-count mechanism or another explicit objective improvement—not by
  fewer iterations or a timing accident alone.

The expected first sweep is 512 solver runs plus bounds: approximately
15–25 minutes sequentially on the shared machine.  A null is a complete result
and will be reported without changing the gate or tuning until something wins.

---

## 7. Addition after the original pre-registration

**Added 2026-08-29, by a different author, after §1–§6 were committed and after
the first sweep had produced numbers. Declared here, and committed, before the
row was generated or solved.** It is recorded as an addition rather than folded
into §3 so that the boundary between what was fixed in advance and what was
added later stays visible.

### Why the original roster cannot settle its own interpretation

c01 through c04 hold the map fixed and vary only the vehicle-day cost. That
isolates the objective axis cleanly, and the monotone route-count mechanism
(specialist minus general: +0.09, −0.28, −0.34, −0.66 routes as the cost rises)
is good evidence that the fixed cost is what the specialist is exploiting.

It does not distinguish two readings of *why* the specialist wins:

- **(A) planted structure.** Near-full routes make ordinary relocate, swap and
  2-opt* moves capacity-blocked, so crossing to a smaller fleet needs a chain of
  temporarily infeasible-looking assignments. This is a property of the declared
  deployment distribution, and recovering it is specialization.
- **(B) a missing general operator.** The corrected baseline simply has no
  route-elimination neighbourhood, and would be beaten by one on *any* instance
  where fleet cost is high. That is a generally better solver, which
  `thesis-distributional-specialization.md` §1 explicitly does not claim and
  does not want to claim.

Reading (B) would make the two passing rows a statement about `vrp-ils`'s move
set rather than about the distribution, and `specialization_recovery` would be
measuring the wrong thing.

### c05 — `c05-fleet-cost-loose-packing` *(discriminating control)*

`vehicle_fixed_cost = 10,000` — **identical to c04** — with `avg_route_size`
raised from 4.0 to 10.0 and every other parameter unchanged. Mean fill falls far
below c04's ~93%, so the capacity barrier is removed while the objective that
rewards a smaller fleet is held exactly fixed.

The incentive is, if anything, *stronger* than c04's: fewer, larger routes mean
each elimination saves a larger share of the total objective.

**Prediction under (A):** headroom at or near zero. With slack in every route the
corrected generic descent consolidates on its own, and the chain adds nothing.
**Prediction under (B):** headroom comparable to c04's +2.2%, because the
baseline still lacks the operator regardless of tightness.

**Verdict rule, fixed now.** If c05 clears the +0.25% gate with its interval
above zero, reading (B) is supported: the study is then reporting a general
solver improvement, the c03/c04 passes must be reported as such, and they must
not be described as distributional headroom or fed to `specialization_recovery`.
If c05 is a resolved null while c03/c04 pass, reading (A) is supported and the
capacity barrier is the operative planted structure.

Protocol is otherwise unchanged from §6: `validation` zone, 64 instances, one
replicate, 2.0 s matched budget, arms interleaved, the canonical paired
bootstrap, and the same `vrp-spec-fleet-cost` at the same configuration. No
tuning is authorized for this row.

---

## 8. Results

Measured on `validation`, 64 instances per row, one replicate, 2.0 s matched
budget, arms interleaved. 512 solver runs for c01–c04 plus 128 for c05, all
`ok`, no timeouts, no infeasible routings, and no negative certified gap.

| row | fixed cost | n | headroom % | 95% CI | wins | gate |
| --- | --- | --- | --- | --- | --- | --- |
| `c01-fleet-cost-control` | 0 | 64 | −0.784 | −0.991 .. −0.589 | 16% | no — **worse** |
| `c02-fleet-cost-low` | 2,000 | 64 | +0.205 | −0.023 .. +0.450 | 39% | no — underpowered |
| `c03-fleet-cost-medium` | 6,000 | 64 | +0.963 | +0.640 .. +1.305 | 72% | **yes** |
| `c04-fleet-cost-high` | 10,000 | 64 | +2.232 | +1.765 .. +2.676 | 86% | **yes** |
| `c05-fleet-cost-loose-packing` | 10,000 | 64 | +0.833 | +0.286 .. +1.481 | 34% | **yes** |

The negative control behaved: at zero fixed cost the specialist is significantly
*worse*, which is what a specialist that spends budget on a move with no payoff
should be. The mechanism §6 requires is present and monotone in the fixed cost —
mean routes, specialist minus general:

| | c01 | c02 | c03 | c04 | c05 |
| --- | --- | --- | --- | --- | --- |
| route delta | +0.094 | −0.281 | −0.344 | −0.656 | −0.141 |

and the specialist wins while running ~3 ILS iterations against the baseline's
~40, so the gain is move quality rather than more search.

## 9. Verdict: reading (B). This is a general operator, not distributional headroom.

**c05 clears the gate at +0.833% with its interval above zero.** §7 fixed the
consequence before the row was generated, and it applies without amendment:

> If c05 clears the +0.25% gate with its interval above zero, reading (B) is
> supported: the study is then reporting a general solver improvement, the
> c03/c04 passes must be reported as such, and they must not be described as
> distributional headroom or fed to `specialization_recovery`.

So the honest statement of what was found is:

**A capacity-feasible ejection chain is a real improvement to `vrp-ils` wherever
a vehicle-day cost is high. Tight packing amplifies it about 2.7-fold — +2.232%
at 93% fill against +0.833% with the barrier removed — but does not create it.**

The amplification is genuine and the mechanism is consistent: with slack routes
the chain fires far less often (−0.141 mean eliminations against −0.656), but
each elimination is worth a larger share of a smaller fleet's objective, so the
row still clears the gate. Capacity tightness changes the *rate* at which the
missing move pays, not whether the baseline is missing it.

**`specialization_recovery` must not be computed from c03 or c04.** Its
denominator is defined as what a human specialist can win *on a declared
distribution*; a move that wins on every distribution in the family is
`thesis-distributional-specialization.md` §1's explicitly disclaimed target — a
generally better algorithm — and reporting it as headroom would inflate the
denominator with a solver defect. The project still has no usable denominator.

### What this does establish

1. **`vrp-ils` has a missing neighbourhood**, and the fix is known and already
   implemented: put route-targeted ejection-chain elimination on the general
   solver's own path, not only the specialist's. This is a straightforward
   improvement to the baseline and should be made.
2. **The objective-correctness work in `b8b1367` stands on its own.** Making
   `or_opt`, `_try_reinsert` and `two_opt_star` score route creation and
   destruction was a genuine scoring-defect fix. Verified F=0-neutral by
   differential sweep: 20 instances across four historical distributions,
   iteration-capped, bit-identical costs and route counts against the landed
   solver, so no earlier result moves.
3. **The apparatus discriminates.** A four-row roster that varied only the
   objective produced two gate-clearing rows that looked like the project's
   first usable denominator. One control row, holding the objective fixed and
   removing the capacity barrier, reclassified them. That is the roster protocol
   working as designed.

### What would settle the distributional question

Give the corrected `vrp-ils` the ejection chain, then re-measure c04 and c05
against *that* baseline. If a specialist still beats it on the tight row and not
on the loose one, the residual is distributional structure and the denominator
is real. If neither survives, the fleet-cost axis is a solver-quality axis and
this direction is exhausted. That comparison is the honest next experiment and
is a few hours of work, most of it running rather than writing.

### Not done

`c02` remains underpowered (its interval still contains +0.25%). §6 prescribes
extending it to 160 instances. It was not extended: under reading (B) the row
would refine a number that cannot be used as headroom regardless of where it
lands. It is left open rather than quietly dropped.

---

## 10. Verification of the improvement itself

§9 reclassified the fleet-cost result: it is a general operator, not
distributional headroom. That settles what it is *not*. This section asks the
separate question of whether it is **real** — a genuine improvement to
`vrp-ils`, or an artifact of how it was measured. Three tests, all on
`validation`, all against the corrected baseline.

Raw output and the throwaway scripts are archived outside the repository at
`~/Labora/artifacts/fleet-chain-verification/`; per `AGENTS.md` the scripts are
not committed.

### 10.1 Attribution — is it the chain, or the other thing?

`vrp-spec-fleet-cost` adds **two** things to the corrected baseline: a
route-targeted ejection chain (`max_targets`) and an extra whole-route ruin half
the time (`route_ruin_probability`). The headline +2.232% cannot tell them
apart. A 2×2 on c04, n=64, 2.0 s, arms interleaved per instance:

| arm | mean cost | routes | gain % | 95% CI | wins |
| --- | --- | --- | --- | --- | --- |
| general | 206926.5 | 18.812 | — | — | — |
| ruin only (`max_targets=0`) | 206463.0 | 18.766 | +0.207 | −0.288 .. +0.712 | 45% |
| **chain only** (`route_ruin_probability=0`) | 202404.7 | **18.188** | **+2.130** | **+1.675 .. +2.562** | 86% |
| both (as measured) | 202438.1 | 18.188 | +2.115 | +1.656 .. +2.553 | 86% |

**The chain carries the entire gain.** The extra ruin contributes nothing
measurable and barely moves the route count. Chain-only is fractionally *better*
than the full specialist, so `route_ruin_probability` is dead weight and can be
dropped.

Both knobs still consume their RNG draw when disabled, so the arms remain
comparable rather than diverging through the random stream.

### 10.2 Durability — does it survive more compute?

The precedent in this repository is unkind: the synthetic-city headroom went
+0.325% → +0.010% → −0.059% as its budget grew 0.25 s → 4 s. c04, chain-only:

| budget | n | gain % | 95% CI | wins | routes, general → chain |
| --- | --- | --- | --- | --- | --- |
| 2.0 s | 64 | +2.130 | +1.675 .. +2.562 | 86% | 18.81 → 18.19 |
| 8.0 s | 48 | +1.374 | +0.882 .. +1.882 | 65% | 18.71 → 18.23 |

It shrinks by about a third and stays five times clear of the gate. The
mechanism explains the shrinkage: with four times the time the baseline improves
on its own and wins more often, but it still **cannot shed the vehicles** —
18.81 → 18.71 routes with all that extra budget, against the chain's 18.23. More
search does not substitute for a move the solver does not have.

The deployment-realistic 27 s budget remains untested.

### 10.3 Generality — which maps does it pay on?

Historical distributions, each given a fleet cost normalised to its own scale
(6× mean per-route travel, above the ~4.8× crossover), n=32, 2.0 s.
**These are robustness probes, not pre-registered rows**: F was derived
per-instance rather than declared in advance, and n=32 is small. They are
reported as indicative, and no number here should be quoted as a study result.

| distribution | family | route Δ | gain % | 95% CI | wins |
| --- | --- | --- | --- | --- | --- |
| `d06-heavy-tail-demand` | uniform | −0.60 | +4.748 | +3.350 .. +6.128 | 72% |
| `d02-short-routes` | uniform | −0.65 | +1.652 | +1.254 .. +2.052 | 88% |
| `d04-suburbs` | clustered | −0.06 | +0.564 | −0.093 .. +1.481 | 19% |
| `d09-barrier-one-bridge` | barrier | −0.03 | +0.225 | −0.088 .. +0.791 | 28% |

**The improvement is conditional, and the route-count column says why.** The
chain pays exactly when it manages to remove a vehicle, and on clustered and
barrier maps it barely fires — 0.03 to 0.06 routes against 0.6 on uniform maps.
That is mechanically sensible: closing a chain means reinserting a displaced
customer somewhere affordable, and on a clustered map the only slack is in a
*different* suburb, which costs more than the vehicle saves. The move exists;
the geometry denies it.

Note this is a *family* effect, not merely a tightness effect: c05 (uniform,
loose) paid +0.833% while d04 (clustered, similarly loose) did not.

`d04` and `d09` are **not detected**, not shown absent — d04's interval spans
−0.09 to +1.48, so an effect of a full percent could hide inside it.

### 10.4 Verdict

The ejection chain is a **real, conditional improvement** to `vrp-ils`:

- not noise — tight intervals at n=64, monotone in the fixed cost across c01–c04;
- correctly attributed — the chain alone, the other component contributes nothing;
- mechanism-verified — vehicles are shed only in the arms that should shed them;
- durable — survives 4× compute with the interval still well clear of the gate;
- correctly *negative* where it should be — −0.784% at zero fixed cost;
- measured on held-out instances against a baseline whose scoring defect was
  fixed first and proven neutral at F=0 by differential sweep.

It remains **recovery of known art** — Nagata–Bräysy route minimization, which
the ejection-chain implementation already cites — over a baseline that was below
the field's standard on this axis. It is not a discovery, and the claim should
never be stated as one.

**What it is good for.** `vrp-ils` should simply be given the move. And until it
is, c04 is a target with a verified payoff, an identified mechanism and a known
correct answer — which is what a rediscovery benchmark needs and what this
project has not previously had. d02 and d06 with a declared fleet cost look like
two more, and d06's +4.748% is the largest effect the project has measured; both
would need pre-registering properly before they count.
