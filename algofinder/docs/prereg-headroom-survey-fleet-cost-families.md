# Headroom survey, tranche 4: the vehicle-day cost across the roster's families

**Status: pre-registration. Everything through §5 was committed before any
validation instance of rows c06–c14 was generated or solved.** The only
solves that preceded this commit were the train-zone calibration in §3, which
is what fixes each row's cost. Results belong in §6, after the boundary.

Branch `agent/headroom-survey`, copy 1, 2026-09-06. Part of the headroom
survey H. asked for on 2026-09-06: more deployments on which the search has
verified room over `vrp-ils`. This tranche is the zero-code part of that
survey — nine rows that need no new solver, no new generator axis and no new
specialist, because the reference (`vrp-spec-fleet-cost`, the route-targeted
ejection chain) already exists and is already verified on c04.

## 1. Question

`vrp-headroom-by-construction.md` §9–10 established that the ejection chain
is a real, conditional improvement over `vrp-ils` wherever a vehicle-day cost
is high, and §10.3 probed four historical families with a per-instance cost
and n = 32: uniform maps paid (+1.65 %, +4.75 %), clustered and barrier maps
did not detectably (+0.56 %, +0.23 %). Those probes were explicitly not
pre-registered and their numbers may not be quoted as results.

This tranche asks the same question properly: **on which of the roster's
geometries and demand shapes does the vehicle-day cost give the search a
verified target?** Under `DEFINITIONS.md` and H.'s ruling of 2026-09-03
("any real algorithmic improvement counts; a missing-operator win is a win")
a row that clears the gate is a usable target for the search and for loop 1,
whatever the distributional reading. The distributional question (§9 of the
construction study) is not reopened here.

Two rows are controls in the sense that they should *not* pay: c10, where
the packing bound makes route elimination infeasible, and to a lesser extent
c08/c09, where §10.3 predicts the chain rarely closes. A sweep in which every
row pays would say the cost term alone manufactures headroom, which is the
reading c01 already excludes; the sweep is informative only if it also
returns some "no".

## 2. Rows

All rows: `subproblem = cvrp`, reference `vrp-spec-fleet-cost` at its
published defaults, general baseline `vrp-ils` at its published defaults.
Geometry and demand parameters are copied verbatim from the historical row
named in each card; the **only** change is `vehicle_fixed_cost`. Base seeds
58 000–66 000, disjoint from every zone used before (roster 41 000–52 000,
construction 53 000–57 000, Track E and loop 1 manifests ≥ 10 M and 260 9xx).
Machine-readable cards: `benchmark/vrp_constructed_distributions.py`,
tranche 4.

| row | copied from | family / depot / demand / per route | n | F |
| --- | --- | --- | --- | --- |
| c06-fleet-short-routes | d02 | uniform / central / uniform / 3 | 60–80 | 5 600 |
| c07-fleet-heavy-tail | d06 | uniform / central / small-large / 8 | 60–80 | 7 200 |
| c08-fleet-suburbs | d04 | clustered / central / uniform / 10 | 70–90 | 5 600 |
| c09-fleet-barrier | d09 | barrier / eccentric / uniform / 8 | 60–80 | 10 600 |
| c10-fleet-long-radial | d03 | uniform / eccentric / uniform / 25 | 90–110 | 15 900 |
| c11-fleet-random-clustered | d08 | random-clustered / random / uniform / 12 | 80–100 | 9 000 |
| c12-fleet-unitary | d10 | uniform / central / unitary / 9 | 70–90 | 7 400 |
| c13-fleet-large-n | c04 × scale | uniform / central / large / 4 | 150–200 | 5 300 |
| c14-fleet-medium-routes | d01 | uniform / central / uniform / 8 | 60–80 | 7 500 |

## 3. How F was fixed (train zone only)

§10.3 used F = 6 × the mean per-route travel, derived per instance. That is
not a declarable constant. Here the same ratio is applied once per row to a
train-zone statistic, before any validation instance exists:

    F(row) = round_100( 6 × mean over 8 train instances of
                         cost(vrp-ils, F = 0, 1.0 s) / routes )

The ratio 6 is inherited from §10.3, which placed it above the ≈ 4.8× crossover
at which eliminating a vehicle starts to pay on the c04 regime. The
calibration ran on 2026-09-06 (78 s, single process, `nice 10`, thermal cell
guard, CPU peak 79 °C):

| row | mean n | routes | fill | per-route travel | F |
| --- | --- | --- | --- | --- | --- |
| c06 | 69.4 | 24.12 | 0.932 | 926 | 5 600 |
| c07 | 65.5 | 8.88 | 0.915 | 1 202 | 7 200 |
| c08 | 77.0 | 8.38 | 0.912 | 931 | 5 600 |
| c09 | 73.2 | 9.50 | 0.954 | 1 771 | 10 600 |
| c10 | 99.2 | 4.50 | 0.884 | 2 658 | 15 900 |
| c11 | 84.6 | 7.50 | 0.936 | 1 507 | 9 000 |
| c12 | 80.6 | 9.50 | 0.943 | 1 236 | 7 400 |
| c13 | 165.5 | 44.75 | 0.924 | 891 | 5 300 |
| c14 | 65.4 | 8.62 | 0.942 | 1 254 | 7 500 |

`fill` is total demand over routes × capacity for the baseline's solution.
Note that the generator's `avg_route_size` rule sets capacity from total
demand, so every row is tightly packed (0.88–0.95); the rows differ in
geometry and demand shape, not in slack. c10's fill of 0.884 over 4.5 routes
means that k − 1 routes cannot carry the demand (0.884 × 4.5 / 3.5 > 1) on an
average train instance, which is why it is the packing-bound control.

## 4. Predictions, fixed now

| row | prediction | basis |
| --- | --- | --- |
| c06 | clears the gate | §10.3 indicative +1.65 %, route Δ −0.65 |
| c07 | clears the gate; largest row | §10.3 indicative +4.75 %, route Δ −0.60 |
| c08 | below the gate or underpowered | §10.3 +0.56 % undetected, route Δ −0.06; the family effect |
| c09 | resolved null or underpowered | §10.3 +0.23 % undetected, route Δ −0.03 |
| c10 | **null or worse** | the packing bound binds; chains cannot close; the specialist spends budget for nothing (compare c01's −0.78 %) |
| c11 | positive, between uniform and clustered rows; may be underpowered | half the map is uniform |
| c12 | clears the gate, smaller than c04 | any customer fits any slack; ruin-recreate can also empty light routes, so the baseline gets part of the way (compare c05 +0.83 %) |
| c13 | clears the gate; route Δ larger than c04's −0.66 | more targets per instance; fewer ILS iterations at 2 s |
| c14 | clears the gate, around +1 % | between c04 (4 per route, +2.2 %) and c05 (10 per route, +0.8 %) |

The pattern that would confirm §10.3's reading: uniform-map rows (c06, c07,
c12, c13, c14) pay, clustered/barrier rows (c08, c09) do not, and the
packing-bound row (c10) does not. The pattern that would refute it: c08 or
c09 pays as much as the uniform rows (then geometry is not what gates the
chain), or c10 pays (then something other than route elimination is being
rewarded, and §6's route-count diagnostic must say what).

## 5. Protocol and verdict rule (unchanged from the construction study §6)

- baseline `vrp-ils`, published defaults; reference `vrp-spec-fleet-cost`,
  published defaults, identical on every row; no tuning of any kind;
- zone `validation`; `challenge` stays closed;
- 64 instances per row, one replicate, 2.0 s identical wall-clock budget per
  arm, arms interleaved per instance, one process at `nice -n 10`, under the
  thermal cell guard (added to `benchmark/vrp_headroom.py` in this commit:
  it holds *between* cells while CPU > 80 °C, never inside one, so matched
  budgets stay matched; total wait is recorded in the result);
- canonical paired bootstrap, 10 000 resamples;
- gate: point estimate ≥ +0.25 % and the interval's lower end above zero;
- power: a row whose interval still contains +0.25 % is extended to 160
  validation instances as a strict superset; resolved and worse rows are not
  extended;
- diagnostics: route count per arm, iterations, wall time, certified bound;
  a positive is interpreted only with a route-count mechanism;
- the run is reported in full whatever it says; a null row is a result.

Command:

    python -m algofinder.benchmark.vrp_headroom \
        --distributions c06-fleet-short-routes c07-fleet-heavy-tail \
            c08-fleet-suburbs c09-fleet-barrier c10-fleet-long-radial \
            c11-fleet-random-clustered c12-fleet-unitary c13-fleet-large-n \
            c14-fleet-medium-routes \
        --instances 64 --replicates 1 --budgets 2.0 --bound-seconds 0.75 \
        --zone validation --out public/results/vrp-headroom-families.json

Expected cost: 9 × 64 × 2 × 2 s ≈ 40 min of solves plus ≈ 7 min of bounds,
plus thermal holds.

---

## 6. Results — measured 2026-09-06, after the boundary above

Ran the §5 command verbatim from commit `0bef0e0` (runner without the
incremental output added later in `738ebb6`). 1 152 solver runs, all `ok`,
no inapplicable, no infeasible routing; both arms 2.00–2.07 s against the
2.0 s budget. Wall ≈ 2 h 25 min of which 2 798 s (47 min) were thermal cell
holds (361 holds; the CPU sat on the 80 °C line with the desktop load).
Result file `public/results/vrp-headroom-families.{json,md}`.

| row | headroom % | 95 % CI | wins | gate | power | routes gen → spec | ILS iters gen / spec | predicted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| c06 short routes | **+1.182** | +0.849 .. +1.527 | 73 % | **yes** | — | 23.61 → 23.17 | 46 / 3.9 | clears ✔ |
| c07 heavy tail | **+3.926** | +2.832 .. +5.068 | 56 % | **yes** | — | 9.66 → 9.14 | 52 / 2.9 | clears, largest ✔ |
| c08 suburbs | **+0.892** | +0.301 .. +1.620 | 27 % | **yes** | — | 8.53 → 8.42 | 34 / 1.1 | below gate ✘ |
| c09 barrier | −0.011 | −0.039 .. +0.022 | 31 % | no | resolved | 9.06 → 9.06 | 42 / 1.6 | null ✔ |
| c10 long radial | −0.170 | −0.222 .. −0.122 | 5 % | no | **worse** | 4.50 → 4.50 | 14.5 / **0.0** | null or worse ✔ |
| c11 random-clustered | +0.260 | −0.066 .. +0.746 | 19 % | no | underpowered | 7.91 → 7.88 | 23 / 0.7 | positive, maybe underpowered ✔ |
| c12 unitary | −0.145 | −0.187 .. −0.103 | 11 % | no | **worse** | 9.30 → 9.30 | 47 / 1.0 | clears ✘ |
| c13 large n | +0.121 | −0.097 .. +0.338 | 58 % | no | underpowered | 45.20 → 45.08 | **2.5 / 0.0** | clears ✘ (budget-starved, see below) |
| c14 medium routes | +0.282 | −0.077 .. +0.737 | 25 % | no | underpowered | 8.98 → 8.94 | 56 / 1.9 | clears ≈ +1 % ✘ (direction right) |
| pooled | +0.704 | +0.512 .. +0.901 | — | yes | — | | | |

**Three new rows clear the gate: c06, c07, c08.** With c03 and c04 that
makes five verified fleet-cost deployments. Six of nine predictions held in
direction; three were wrong, each for a reason the diagnostics make plain.

**What the diagnostics say.**

1. *The mechanism is the route count, as required.* Every gate-clearing row
   sheds vehicles (−0.44, −0.52, −0.11 routes); every null or worse row sheds
   none (c09, c10, c12 exactly 0.00). c08's +0.89 % on only 27 % wins is the
   fleet-cost signature: the chain closes on a quarter of the instances and
   each closure is worth a whole vehicle.
2. *c08 refutes the "family effect" reading of §10.3.* Clustered maps do pay,
   at the gate-clearing level, once n = 64 and the cost is fixed per row.
   The §10.3 probe was underpowered, not wrong in sign. Geometry gates the
   *rate* of closure, not whether the move pays.
3. *c10 and c12 are packing-bound rows, and the reference is wasteful on
   them.* On c10 (4.5 routes, fill 0.884) and c12 (9.3 routes of capacity 9,
   fill 0.943, total slack ≈ 4.8 < 9) k − 1 routes cannot carry the demand,
   so no chain can close. The prediction for c12 missed this because it
   reasoned about slack per route rather than total slack against one full
   route; the §3 fill table already contained the answer. The specialist
   then runs 0–1 ILS iterations against the baseline's 15–47 because it
   spends the budget on chains that cannot close, and is significantly
   *worse*. **That is a defect of the reference, not evidence about the
   deployment**: gating the chain on `routes > minimum_vehicles_l2` (the
   packing bound the repository already computes) would make it a no-op
   there. The verdict rule stands as written; the row is recorded as
   "worse", and the reference improvement is noted for the next tranche.
4. *c13 is budget-starved, not resolved.* At 150–200 customers the general
   arm completes 2.5 ILS iterations in 2 s and the specialist 0.0 — neither
   solver gets past construction and one descent, so the row measures
   construction quality, not the chain. The pre-registered extension to 160
   instances is run because the rule says so, but a scale row needs a budget
   that scales; a c13 variant at 8 s is proposed as a new pre-registered row,
   not run here.
5. *The chain is expensive everywhere.* Specialist iterations are 1–4
   against the baseline's 14–56 on every row; the gain on c06/c07/c08 is
   move quality beating a 10–20× iteration deficit. A cheaper chain (fewer
   steps, fewer targets, the packing-bound gate) would likely widen every
   positive row and remove the "worse" verdicts. Not tuned here; no tuning
   was authorised.

**Power extensions (pre-registered in §5).** c11, c13 and c14 have intervals
containing +0.25 % and are extended to 160 validation instances (strict
supersets: the generator is sequential, so instances 000–063 are the same
draws). Launched after this commit, one row per invocation with the
incremental runner; results in `public/results/vrp-headroom-families-power-<row>.{json,md}`
and in §7 below when they land.

## 7. After the results: the packing-bound gate on the reference (declared before the re-run)

§6 item 3 named the defect: on packing-bound rows the reference spends the
budget on chains that cannot close and comes out worse. The fix is now in
`vrp-spec-fleet-cost` (`packing_gate=True` by default, commit after
`d70be13`): the chain phase is skipped whenever the routing already sits at
the Martello–Toth L2 fleet bound, a proven bound, so nothing reachable is
skipped; on every instance above the bound the reference is unchanged.
Train-zone check (2 s, 2 instances each): on c12 the gated reference runs
14–18 ILS iterations instead of 1 and is at or above the baseline; on c04 it
is unchanged where the routing is above the bound and skips the chain where
it is not.

**Re-run, declared now:** c10 and c12 at n = 64 on the same validation
instances with the gated reference, reported in §8 as a *check on the
reference*, not as a replacement of §6 (which stands as measured).
Prediction: both move from "worse" to a resolved null at or near parity
(the gate makes the reference the baseline plus a no-op); neither clears
the gate. If either clears it, the gate has changed more than it should
and §8 must say how. The three gate-clearing rows (c06–c08) are not
re-run: on them the reference's behaviour is identical above the bound.

## 8. Power extensions — measured 2026-09-06 (160 validation instances, strict supersets of §6's 64)

| row | n | headroom % | 95 % CI | wins | verdict |
| --- | --- | --- | --- | --- | --- |
| c11 random-clustered | 160 | +0.074 | −0.060 .. +0.270 | 20 % | still underpowered (the interval contains +0.25 %); the point estimate is a third of the gate, so it is not extended further |
| c14 medium routes | 160 | **+0.271** | +0.037 .. +0.549 | 25 % | **clears the gate** — the fourth new row |
| c13 large n | 160 | +0.097 | −0.021 .. +0.219 | 48 % | resolved null at 2 s; §6 item 4 stands: the row is budget-starved and a scaled-budget row is the right test |

Tranche 4 closes with four rows over the gate (c06, c07, c08, c14), two
resolved nulls (c09, c13), one row underpowered at n = 160 with a point estimate
well below the gate (c11) and two "worse" rows at the packing bound
(c10, c12), whose gated re-measurement follows in §9.

## 9. The gated reference on c10 and c12 — measured 2026-09-06 (a check on the reference, not a replacement of §6)

Same 64 validation instances, same protocol, `vrp-spec-fleet-cost` with
`packing_gate=True` (commit `15dc8d1`). Files
`public/results/vrp-headroom-families-gated-<row>.{json,md}`.

| row | §6 (ungated) | gated | 95 % CI | wins | routes | ILS iterations gen / spec | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| c12 unitary | −0.145 (worse) | **−0.033** | −0.077 .. +0.010 | 38 % | 9.30 → 9.30 | 49 / 31 | resolved null — parity, as predicted |
| c10 long radial | −0.170 (worse) | **−0.093** | −0.142 .. −0.045 | 22 % | 4.50 → 4.50 | 15 / 5.3 | still worse — prediction failed |

c12 behaves as §7 predicted: with the chain gated off the reference is the
baseline plus a no-op and the row resolves to parity. c10 does not, and the
diagnostics say why. The gate fires on **64 of 64** c10 instances (the
baseline's routing sits at the L2 fleet bound everywhere), so no chain runs;
yet the reference still completes 5 ILS iterations against the baseline's
15. The remaining deficit is the reference's *other* difference from
`vrp-ils`: `route_ruin_probability = 0.5`, a whole-route ruin half the time,
which on 4–5-route instances of 25 customers removes a fifth of the
customers per ruin and makes every regret repair three times as expensive.
§10.1 of the construction study already showed this component contributes
nothing on c04 ("dead weight"); on c10 it costs 0.09 %. The chain was the
defect §6 named, and gating it halves the loss; the ruin is a second one.

Consequence for the rows that count: none. On c06–c08 and c14 the route
counts are 8–24 and the whole-route ruin removes 4–12 % of customers, the
regime where §10.1 measured it as neutral; the gate is a no-op above the
bound. Dropping `route_ruin_probability` to 0 by default is the obvious next
change to the reference, and is not made here because no further tuning was
declared; it is recorded for the next tranche.

**Tranche 4 closes:** four rows over the gate (c06, c07, c08, c14), two
resolved nulls (c09, c13), one underpowered at n = 160 well below the gate
(c11), one packing-bound row at parity once the reference is gated (c12),
and one packing-bound row on which the reference is still 0.09 % worse for a
reason now identified (c10).
