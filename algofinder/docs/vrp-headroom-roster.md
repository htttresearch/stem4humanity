# The CVRP deployment roster: twelve distributions with planted exploits

**Status: pre-registration (§1-§6), then results (§7, §8).** Sections 1 to 6
were written and committed *before* any headroom number existed. Its purpose is to fix, in advance, what structure
each distribution contains, what a specialist is supposed to do about it, and
what it should cost a general solver not to know — so that a later measurement
can only confirm or refute a stated prediction, never be fitted to one.

Read `thesis-distributional-specialization.md` §6 and §7 first. The rule this
document exists to serve is §7's:

> **Verify headroom before searching.** If a human cannot beat the general
> baseline on D, the agent will not either, and the campaign is wasted budget.
> The hand-specialist is a required piece of experimental apparatus, not an
> optional comparison.

The quantity being established is the denominator of

```
specialization_recovery = (general - found) / (general - specialist)
```

The machine-readable half of this pre-registration is
`algofinder/benchmark/vrp_distributions.py`; every parameter quoted below is
read from `ROSTER` there, so the two cannot drift apart.

---

## 1. What is already known, and what it forbids

This is not the first attempt. `problem-class-lineup.md` §5 records two
earlier headroom probes on this problem class, **both negative**, and their
diagnoses constrain the design here more than any positive result would have.

**§5.1 — the hard side-split barrier specialist lost.** A specialist that
solved each river bank as its own CVRP and concatenated was beaten by
`vrp-ils` by 3.23% at three bridges, and tied at one. The general ILS already
avoids the barrier without being told it exists. That document's own verdict:
the specialist was wrong, not the family, and the untried specialization is
*"route within a side, and when you must cross, cross at the nearest bridge
and serve a contiguous chunk on the far bank."*

> **Constraint 1: no specialist here forbids anything.** Structure may bias a
> construction or aim a perturbation. It may not remove a move from the
> search. The failed side-split is what removing moves looks like.

**§5.2 — tuning the construction produced nothing that survived.** Over a
54-point grid of savings λ, μ and candidate width k on three route-size
distributions, every effect was under 1%, the distribution-specific
configuration was beaten by the generic one on one distribution, and both
tuned configurations were beaten by the untuned default on another. The
diagnosis: *"the savings parameters shape the construction, and the
variable-neighbourhood descent then washes most of that difference out."*

> **Constraint 2: a specialist that is only a retuned construction is not a
> specialist.** Every entry below specializes the **search** — what the
> perturbation removes, or what the improvement operator is allowed to prove
> — not merely how the first routing is built.

**§5.2 also — eight instances cannot resolve a sub-1% effect.** The earlier
probe's split unit was too small and it produced a result that reversed
between the tuning set and the fresh one.

> **Constraint 3: measure on tens of instances, report a paired bootstrap
> interval, and gate on it.** The gate is
> `report/specialization.py`'s existing one: the point estimate must clear
> `MINIMUM_CREDIBLE_HEADROOM = 0.25%` **and** the interval must exclude zero.
> Anything else is a failure and is reported as one.

**Constraint 4: the baseline is `vrp-ils`, not `vrp-savings-ls`.**
`problem-class-lineup.md` §5.1's second lesson is that headroom is a property
of the *pair*, not of the distribution: the same barrier specialist showed
+1.46% against the weak baseline and +0.01% against the strong one. A
headroom number measured against a construction-plus-descent solver that
finishes in 10 ms is not a headroom number.

---

## 2. Seed zones

Three zones per distribution, disjoint by seed. Because every generator in
`instances/vrp.py` is a pure function of `np.random.default_rng(seed)`,
disjoint seeds mean disjoint instances — the structural guarantee
`benchmark/compiler.py::_check_lineage_leakage` checks for the TSP suites.

| zone | split label | seed | visibility | used for |
| --- | --- | --- | --- | --- |
| `train` | `train` (a `FIT_ROLE`) | `base_seed + 0` | agent-visible, unmetered | writing and tuning a specialist, human or found |
| `validation` | `validation` (a `FIT_ROLE`) | `base_seed + 300000` | metered, **aggregate-only** | **measuring headroom** |
| `challenge` | `test_iid` (an `EVAL_SPLIT`) | *not committed* | evaluator-only | confirmatory evaluation of a found solver |

The challenge zone has **no seed in this repository**. It is derived at
evaluation time from a key held outside the repo:

```python
challenge_seed(distribution, key)  # key from $ALGOFINDER_CHALLENGE_KEY
    = 600000 + int(sha256(f"{key}:{distribution_id}")[:12], 16) % 10**8
```

A process without the key cannot construct the zone at all. This is stronger
than the contract-level rule in `agents/contracts.py:127-128` (challenge suite
*paths* must not appear in campaign records) because it removes the seeds from
the artifact as well as the paths, and it keeps the pre-registration
reproducible for an evaluator who does hold the key.

**This document's measurement does not open the challenge zone.** Headroom is
measured on `validation`, which nothing was tuned on, and only the aggregate
leaves it — a headroom table is exactly an aggregate. Reserving `test_iid`
for the found solver is what keeps thesis §4's primary holdout intact for the
claim that will eventually need it.

---

## 3. The roster

Twelve distributions. Every one is a setting of parameters that already
existed in `instances/vrp.py` — `family`, `depot_position`, `demand_shape`,
`avg_route_size`, `n_customers`, `bridges`, and the VRPTW window knobs. **No
generator axis was added.**

Each card states three things, in this order, because that is the order in
which they can be falsified: what is planted, what a specialist should do, and
what it should cost a general solver not to know.

### d01 — `d01-uniform-control` *(negative control)*

`uniform`, central depot, `uniform` demand, `avg_route_size` 8, n ∈ [60, 80].

**Planted:** nothing. This is the control.
**Intended specialization:** none exists. A specialist should *not* win here.
**Cost of not knowing:** zero. This row is measured with a specialist built
for a *different* distribution (the cluster one), which is the cheapest
available falsification test of the apparatus itself: if a mismatched
specialist shows headroom on a structureless distribution, the rig is
measuring machine noise and every other row is suspect.

### d02 — `d02-short-routes`

`uniform`, central depot, `uniform` demand, **`avg_route_size` 3**, n ∈ [60, 80].

**Planted:** about three customers to a route. The depot arcs dominate the
objective and the instance is far more a capacitated clustering problem than a
routing one — the *partition* decides nearly everything.
**Intended specialization:** exact two-route re-optimization. The union of two
routes is six or seven customers, and one Held–Karp dynamic program over that
union scores *every* capacity-feasible two-way split of it exactly. So replace
heuristic inter-route moves with a provably optimal one, on the only
subproblem a distribution ever makes small enough to afford it.
**Cost of not knowing:** the general ILS reaches a better partition only
through sequences of or-opt / swap / 2-opt\* steps that must each be
individually improving. The exact pair move crosses cost barriers no single
one of those can.

### d03 — `d03-long-radial`

`uniform`, **eccentric depot** (corner), `uniform` demand, **`avg_route_size`
25**, n ∈ [90, 110].

**Planted:** the depot is at a corner and routes are long, so an optimal plan
is a fan of angular sectors — drive out on a bearing, serve a wedge, return.
**Intended specialization:** construct by sweep (bearing order around the
depot, cut at capacity, best of several rotation offsets) and perturb by
*sector* — remove a contiguous angular wedge.
**Cost of not knowing:** radial ruin removes a compact disc, which on a
25-stop route usually lands inside a single route and repairs straight back
where it came from. The wedge is the removal whose repair can hand a whole
bearing from one vehicle to the next.

### d04 — `d04-suburbs`

`clustered` (four centres, σ = 6% of grid), central depot, `uniform` demand,
`avg_route_size` 10, n ∈ [70, 90].

**Planted:** four tight suburbs around an empty core with the depot in it.
Inter-suburb arcs cost an order of magnitude more than intra-suburb ones.
**Intended specialization:** cluster first, route second — recover the suburbs
by k-means with the generator's own cluster count, split each by capacity
along its bearing order, and perturb by emptying one suburb so its internal
partition is rebuilt rather than nudged.
**Cost of not knowing:** honestly, possibly very little. A general solver's
candidate lists are already mostly intra-cluster on this geometry, so it
starts with the structure implicitly. This row exists to find out how little.

### d05 — `d05-quadrant-demand` *(declared; specialist not built)*

`clustered`, central depot, **`quadrant` demand**, `avg_route_size` 8,
n ∈ [70, 90].

**Planted:** demand is a deterministic function of geometry — customers in the
NE and SW quadrants draw 51–100, the other two draw 1–50. This is the one
demand shape in the generator that couples demand to position, and its source
comment says so explicitly.
**Intended specialization:** read the quadrant and pair a heavy-quadrant chunk
with a light-quadrant chunk, so every vehicle leaves nearly full without the
packing search ever running.
**Cost of not knowing:** the general solver sees demand only as a per-customer
number and must rediscover the geometric coupling one insertion at a time.

### d06 — `d06-heavy-tail-demand`

`uniform`, central depot, **`small-large` demand**, `avg_route_size` 8,
n ∈ [60, 80].

**Planted:** 15% of customers draw 30–50 units against a background of 1–5. A
handful of heavy customers decides the packing; everyone else is filler.
**Intended specialization:** seed one heavy customer per route, fill around it
by regret-2 insertion, and weight every removal by demand.
**Cost of not knowing:** uniform-probability radial ruin spends roughly 85% of
its removals on customers whose placement is nearly free to change, so most
perturbation effort buys nothing.

### d07 — `d07-large-demand-tight` *(declared; specialist not built)*

`uniform`, central depot, **`large` demand** (1–100), **`avg_route_size` 4**,
n ∈ [60, 80].

**Planted:** demands span two orders of magnitude with only four customers to
a route — bin packing with a routing tie-break.
**Intended specialization:** pack first (first-fit-decreasing down to the
certified minimum fleet), route second, and reject any move that raises the
route count.
**Cost of not knowing:** distance-driven savings merges stall early against
capacity and leave a fleet above the bin-packing bound.

### d08 — `d08-random-clustered` *(declared; specialist not built)*

`random-clustered`, **random depot**, `uniform` demand, `avg_route_size` 12,
n ∈ [80, 100].

**Planted:** exactly half the customers are drawn around four centres and half
uniformly. Two regimes in one instance.
**Intended specialization:** detect each customer's regime from local density
and use a different candidate width and removal operator for each.
**Cost of not knowing:** one global candidate width is wrong for both halves —
too narrow for the sparse half, wastefully wide for the dense one.

### d09 — `d09-barrier-one-bridge`

`barrier` with **one bridge**, eccentric depot, `uniform` demand,
`avg_route_size` 8, n ∈ [60, 80].

**Planted:** a river at x = 500 splits the city; one bridge sits at (500, 500);
the depot is on one bank. The metric is genuinely non-Euclidean — every
cross-river arc routes through the gate.

**Intended specialization, and why this is not the probe that already
failed.** §5.1's specialist was a *hard* side split and it lost. This one is
the specialization §5.1 named as untried. Nothing is forbidden:

- the construction *prices* cross-bank merges above their true cost so the
  savings pass prefers same-bank merges — and both the biased and the plain
  construction are then scored on the **true** matrix, so the bias steers the
  merge order and never decides what a solution is worth;
- the descent afterwards sees the true matrix and may cross freely;
- the perturbation is aimed at the gate — remove customers nearest the bridge
  on both banks, since every decision involving the barrier lives there.

The bridge count is **one** rather than three, so the gate is unambiguous and
the "cross at the nearest bridge" rule has no choice to get wrong. Under
§5.1's own table, one bridge is also the configuration where the failed
specialist at least tied (+0.01%) rather than losing by 3.23%.

**Cost of not knowing:** the general solver spends removals uniformly over the
map while every barrier-related decision is concentrated at one gate.

### d10 — `d10-unitary-balanced` *(declared; specialist not built)*

`uniform`, central depot, **`unitary` demand**, `avg_route_size` 9, n ∈ [70, 90].

**Planted:** every demand is 1, so capacity is a pure cardinality constraint —
each route holds exactly nine customers.
**Intended specialization:** balanced k-medoid partition into equal-cardinality
routes, then TSP within each; every capacity check in the inner loop becomes an
O(1) length check.
**Cost of not knowing:** the general solver re-derives a load sum on every
candidate move for a constraint that is a constant.

### d11 — `d11-vrptw-rush-hour` *(declared; specialist not built)*

VRPTW, `uniform`, central depot, `window_width` (120, 300), **`windowed_fraction`
0.4**, `service_time` 10, `slack` 1.35, n ∈ [40, 55].

**Planted:** only 40% of customers have a real time window; the rest are open
all day. The constrained minority is the skeleton of every feasible plan.
**Intended specialization:** schedule the windowed customers first into a
feasible skeleton, insert the open ones as pure distance fill, and never spend
a time-feasibility scan on a move touching only open customers.
**Cost of not knowing:** the general solver runs a forward time scan on every
candidate move, so most of its feasibility work proves that an unconstrained
customer is unconstrained.

### d12 — `d12-vrptw-tight-clustered` *(declared; specialist not built)*

VRPTW, `clustered`, central depot, `window_width` (100, 240),
`windowed_fraction` 1.0, `slack` 1.25, n ∈ [40, 55].

**Planted:** narrow windows on every customer, and because the witness routing
that generated them visited each cluster in one sweep, temporal and spatial
neighbourhoods coincide.
**Intended specialization:** candidate lists that are space-*and*-time nearest,
so the search never evaluates a geometrically close move that is temporally
impossible.
**Cost of not knowing:** a purely spatial candidate list on a tight-window
instance is mostly infeasible moves; the effective branching factor is far
below the nominal k and the solver does not know it.

---

## 4. The first tranche

Six rows get a hand-specialist in this pass: **d01, d02, d03, d04, d06, d09**.

They were chosen to maximize *structural variety*, not likelihood of success —
the point of a headroom probe is to learn where headroom is, and six near-copies
of one idea would learn one thing six times. The exploits they span are
mutually distinct in kind:

| row | kind of structure | what the specialist changes |
| --- | --- | --- |
| d02 | subproblem *size* | an exact operator (Held–Karp over a two-route union) |
| d03 | *angular* geometry | construction order and a sector-shaped removal |
| d04 | *spatial* clustering | cluster-first construction and whole-cluster removal |
| d06 | *demand* distribution | seeded packing and demand-weighted removal |
| d09 | the *metric itself* (non-Euclidean) | soft arc pricing and gate-aimed removal |
| d01 | none — control | nothing; a mismatched specialist is run deliberately |

d05, d07, d08, d10, d11 and d12 are declared and reproducible but have no
specialist yet. Two of them (d11, d12) are VRPTW, where the specialization is
about *feasibility checking* rather than cost, and that is a large enough
change of kind to deserve its own pass rather than a rushed one here.

### 4.1 The second tranche: the packing axis

**d05, d07 and d10** get a specialist in a second pass, recorded in §8.

The first tranche was chosen for structural variety and got it — but every
one of its six exploits is about *routing or geometry*: tour order, angular
structure, spatial clustering, a non-Euclidean metric. None of them touches
the **assignment**: which customers share a vehicle, under capacity. CVRP's
difficulty is substantially a bin-packing problem, and these three
distributions are the ones the generator's demand axis was built for:

| row | kind of structure | what the specialist changes |
| --- | --- | --- |
| d05 | demand *coupled to geometry* | a complementary heavy/light construction and a re-pairing ruin |
| d07 | *capacity tightness* | an exact two-route re-partition over the union |
| d10 | capacity as pure *cardinality* | an O(1) capacity predicate and a three-route cyclic transfer |

With them, nine of the twelve rows have a specialist, spanning exact
small-subproblem optimization, angular geometry, spatial clustering, demand
distribution, a non-Euclidean metric, packing tightness, demand/geometry
coupling, and pure cardinality — which is enough of the space to make a
pooled verdict on the problem class worth stating.

---

## 5. Measurement protocol, fixed in advance

- **Baseline:** `vrp-ils` at its published defaults. It is the competent
  general solver thesis §3 requires; `vrp-savings-ls` is not.
- **Zone:** `validation`. Specialists were written against `train`.
- **Pairing:** per instance. Arms are interleaved instance by instance, the
  way `benchmark/city_headroom.py:124-131` does it, so machine-load drift is
  shared between arms rather than assigned to whichever ran during it.
- **Matched wall clock:** both arms get the identical `budget_seconds`.
- **Statistic:** `report/specialization.py::paired_delta` — per-instance
  percent improvement, paired bootstrap over instances, 95%. No second
  bootstrap is written.
- **Gate:** `headroom.mean_percent >= 0.25` **and** `headroom.ci_low > 0`.
- **Certificate:** a Fisher K-tree / Lagrangian lower bound per instance
  (`benchmark/vrp_bound.py`), used as a sanity floor and as the *ceiling* on
  what any solver could recover. There are no best-known values for generated
  instances, by policy — a heuristic's own incumbent must never become a
  reference optimum.
- **Prod mode:** no `SolveContext`, no `DevSession`, no trace recorder.
  Capture can consume a wall-clock budget outright.

**Declared in advance: a negative result is the expected outcome and is a
result.** `problem-class-lineup.md` §5.3 already states that no deployment
distribution in this repository has verified headroom. If this roster adds
none, that is a third recorded "no" against a cheap check, and it is worth
more to the project than a tuned win would be. A specialist that is iterated
until it wins and then reported as headroom is not apparatus; it is
self-deception. Any tuning performed on the `train` zone is stated, with its
iteration count, alongside the numbers.

### 5.1 Tuning actually performed, stated as promised

**One exploratory variant sweep, on the `train` zone, and nothing was
adopted from it.** Four configurations per specialist (the as-written default
plus three variants moving the one or two knobs each specialist's exploit
hangs on), eight `train` instances, 2.0 s matched budget, scored against
`vrp-ils` on the same instances:

| distribution | default | best variant | verdict |
| --- | --- | --- | --- |
| d02 | −0.118% | `max_pairs=12`: −0.088% | within n=8 noise; default kept |
| d03 | +0.055% | none better (`sector=1.0` −1.297%, `k=12` −0.580%) | default kept |
| d04 | −0.128% | `cluster_probability=0.3`: +0.146% | within n=8 noise; default kept |
| d06 | −0.277% | `weighted_probability=1.0`: −0.183% | still negative; default kept |
| d09 | +0.753% | none better (`cross_penalty=0.25`: +0.744%) | default kept |

Eight instances cannot resolve a 0.3% difference — that is §5.2's own lesson
— so adopting the best of four variants at n=8 would have been selecting
noise, and the reported headroom would then have been a number tuned until it
won. Every specialist was therefore measured at the configuration it was
written with.

The sweep did establish one mechanism claim: on d02, disabling the exact
two-route re-optimization entirely (`max_pairs=0`) cost 0.46% relative to
leaving it on, so the exact operator does pay for its own runtime. It simply
does not pay enough to overtake the baseline.

One correctness defect was found and fixed before measurement, by running the
operator rather than reasoning about it. `exact_pair_reoptimize` chose a split
by the exact Held–Karp cycle cost but then rebuilt the visiting order with a
brute-force search that held the first customer fixed — which does not span
the orders of a depot cycle. The accepted move therefore need not have
delivered the improvement it was selected for, and could damage the incumbent.
The order is now reconstructed from the same dynamic-programming table that
scored the split. Checked by running: over 400 random unions × every subset,
zero reconstructed orders disagreed with the DP cost, and over 300 randomized
two-route pairs, zero re-optimizations raised the pair's cost.

---

## 6. Where the numbers land

`benchmark/vrp_headroom.py` is the driver:

```
python -m algofinder.benchmark.vrp_headroom \
    --instances 32 --replicates 2 --budgets 2.0 \
    --out public/results/vrp-headroom.json
```

It takes `--found-solver`, so when a campaign eventually produces a candidate,
`specialization_recovery` drops in with no new code.


---

## 7. Result: measured 2026-08-29. **No distribution has usable headroom.**

Ran, on the `validation` zone, after rebasing onto the landed harness deadline
fix (`8e1f44f`):

```
python -m algofinder.benchmark.vrp_headroom \
    --instances 48 --replicates 1 --budgets 2.0 --bound-seconds 0.75 \
    --zone validation --out public/results/vrp-headroom.json
```

576 solver runs, all `ok`, no timeouts, no infeasible routings, ~25 min wall
clock on 16 cores at `nice -n 10`, one process. Both arms measured
2.000–2.029 s against a 2.0 s budget, so the wall clock really was matched.

| distribution | n | headroom % | 95% CI | specialist wins | clears gate |
| --- | --- | --- | --- | --- | --- |
| `d01-uniform-control` | 48 | +0.017 | −0.206 .. +0.219 | 46% | no |
| `d02-short-routes` | 48 | −0.021 | −0.234 .. +0.187 | 56% | no |
| `d03-long-radial` | 48 | **−0.605** | −1.115 .. **−0.134** | 38% | no — *significantly worse* |
| `d04-suburbs` | 48 | −0.068 | −0.310 .. +0.158 | 52% | no |
| `d06-heavy-tail-demand` | 48 | +0.074 | −0.126 .. +0.278 | 42% | no |
| `d09-barrier-one-bridge` | 48 | +0.011 | −0.325 .. +0.294 | 52% | no |
| **pooled** | 288 | −0.099 | −0.227 .. +0.023 | — | no |

**Zero of six distributions clear the gate.** This is the third recorded "no"
on this problem class, and it is reported rather than buried, per §5.

Four things are worth keeping.

**1. The negative control behaved.** `d01`, which has no planted structure and
was deliberately measured with a specialist built for a *different*
distribution, came in at +0.017% with an interval tight around zero. The rig
is not manufacturing headroom out of machine noise, which is the one result
that would have invalidated every other row.

**2. The design resolves the gate on four of six rows, and not on two.**
Half-width of the 95% interval, against the 0.25% threshold:

| | d01 | d02 | d03 | d04 | d06 | d09 |
| --- | --- | --- | --- | --- | --- | --- |
| ±95% | 0.213 | 0.214 | **0.499** | 0.231 | 0.201 | **0.313** |

So `d01`, `d02`, `d04` and `d06` are genuine "there is no 0.25% here"
findings. `d03` and `d09` are weaker: "no headroom was detected", and a 0.25%
effect could still hide inside their intervals. Their per-instance spread is
simply larger (sd 1.77% and 1.11% against ~0.75% elsewhere). Raising *those two*
to n≈150 is the cheapest way to close the question, and is the natural next
step rather than a new distribution.

**3. `d03` is a real negative, not a null.** Its interval excludes zero on the
*wrong* side: the sweep construction plus sector ruin is significantly
**worse** than `vrp-ils`, by 0.605%. That is the §5.1 barrier lesson
reappearing on a different axis — a structural prior that is *correct* about
the geometry can still cost more than it earns, because it spends the budget
committing to a partition the general search would have reached anyway and
then perturbs in a shape that fits the prior rather than the instance.

**4. `d09`'s promise did not survive the split.** On 8 `train` instances the
barrier specialist showed +0.753%. On 48 `validation` instances it is +0.011%.
Nothing was tuned in between — this is the same eight-instance illusion §5.2
diagnosed, reproduced exactly, and it is the strongest argument in this
document for the split discipline that caught it.

### What this does and does not falsify

It does **not** show that CVRP has no exploitable deployment structure. It
shows that *these* five specializations, at *this* budget, do not beat
`vrp-ils`. Two specific limits are worth stating plainly:

- **Budget.** Everything here is at a 2.0 s matched budget. The
  city-headroom precedent is that headroom shrinks as budget grows
  (+0.325% → +0.010% → −0.059% at 0.25/1.0/4.0 s), so 2.0 s is if anything a
  *favourable* point for a specialist, not a hostile one. But the deployment
  budget a real operator would use — the harness's own derived 27 s — is
  untested here, and 6 × 48 × 2 arms × 27 s is 4.3 hours, which is a
  deliberate future run and not an oversight.
- **The mechanism is the search, and the search is shared.** Every specialist
  here reuses `vrp-ils`'s descent and its regret-2 repair, changing only the
  construction, the ruin, and (on `d02`) adding an exact operator. That is the
  right first cut — it isolates the specialization — but it also means none of
  them can win by being a *better metaheuristic*, only by aiming the same one
  better.

Per thesis §9 and `problem-class-lineup.md` §5.3, **no deployment distribution
in this repository has verified headroom, and this change does not add one.**
What it adds is a reusable rig, a twelve-row pre-registered roster, six seed
zones split three ways, and a fourth recorded instance of the apparatus
returning "no" for about half an hour of compute. Six of the twelve rows still
have no specialist; `d05`, `d07` and `d10` in particular attack packing
structure rather than geometry, which is the one axis this tranche did not
test and the one the demand-shape generator was built for.

> **Followed up in §8.** Those three rows were built and measured, and `d09`
> was re-measured at the power §7 asks for. `d09` resolves to −0.026% at
> n=200 -- a real negative, not an undetected effect. The packing axis
> produces the first significant positive this problem class has seen,
> `d07` at +0.124%, and it is resolved *below* the 0.25% gate.

---

## 8. Result: the packing tranche, `d09` resolved, and a verdict on the class

§7 measured six specialists, all of them aimed at *routing or geometry*, and
found nothing. It closed by naming the gap: `d05`, `d07` and `d10` "attack
packing structure rather than geometry, which is the one axis this tranche
did not test and the one the demand-shape generator was built for." This
section tests that axis, and re-measures the one row §7 left undecided.

```
python -m algofinder.benchmark.vrp_headroom \
    --distributions d05-quadrant-demand d07-large-demand-tight \
                    d10-unitary-balanced \
    --instances 120 --replicates 1 --budgets 2.0 --bound-seconds 0.75 \
    --zone validation --out public/results/vrp-headroom-packing.json

python -m algofinder.benchmark.vrp_headroom \
    --distributions d09-barrier-one-bridge \
    --instances 200 --replicates 1 --budgets 2.0 --bound-seconds 0.75 \
    --zone validation --out public/results/vrp-headroom-d09-power.json

python -m algofinder.benchmark.vrp_headroom \
    --distributions d07-large-demand-tight \
    --instances 280 --replicates 1 --budgets 2.0 --bound-seconds 0.75 \
    --zone validation --out public/results/vrp-headroom-d07-power.json
```

All runs `ok`, no timeouts, no infeasible routings. Both arms measured
2.002-2.005 s against the 2.0 s budget, so the wall clock really was matched.

### 8.1 What the baseline was already doing, measured before writing any code

Three facts, all on `train` with `vrp-ils` at 2.0 s. They are recorded here
because they decided what the specialists do, and two of them refute a card
in §3 that was written before anyone had run the baseline.

**1. Route *order* is already optimal.** Solving every route of every
`vrp-ils` solution to proven optimality by Held--Karp recovered **0.000%** on
`d05`, `d07` and `d10` -- one unit of cost, on one instance out of twelve. So
no specialist here spends budget on intra-route exactness. Whatever headroom
exists is in the **partition**, which is precisely the packing axis.

**2. The certified minimum fleet is the wrong target, and `d07`'s card is
wrong.** The card says "pack first (first-fit-decreasing to the certified
minimum fleet), route second". Its premise checks out: `vrp-ils` sits exactly
one route above the Martello--Toth L2 bin-packing bound on every `train`
instance, and that bound is reachable -- randomized first-fit-decreasing
finds a packing into it every time. Its conclusion does not:

| what was routed | cost against `vrp-ils` |
| --- | --- |
| a demand-only FFD packing at the bound, ordered exactly, then descended | **20% to 90% worse** |
| one route eliminated from `vrp-ils`'s *own* solution by ejection chain, then fully descended | **32% worse** |

The reason is in the objective. `instances/vrp.py` sets no `vehicles` limit
and `vehicle_fixed_cost` is `0.0`, so a route costs exactly its two depot
legs and nothing else -- about 650 of a 17000 total -- while a packing at
98% mean fill leaves almost no freedom in *which* customers share a vehicle,
and the geometry pays far more than the depot legs save. `vrp-ils`'s route
count is correct. **No specialist here forces a fleet size**, and the
ejection-chain route minimizer (:func:`eliminate_route`) is kept in the
module, off the default path, as the apparatus that established the fact.

**3. The move that does pay is the exact two-route re-partition.** Run as a
post-pass on a *converged* `vrp-ils` solution, for 0.1-0.5 s:

| distribution | per-instance gain on four `train` instances |
| --- | --- |
| `d07` | +0.80%, +0.22%, 0, 0 |
| `d05` | +0.49%, +0.10%, 0, 0 |
| `d10` | 0, 0, 0, 0 -- routes of nine make the union eighteen, past Held--Karp |
| `d09` | 0, 0, +0.008%, 0 |

Two further calibrations. Ten times the budget (2.0 s to 20 s) buys only
**+0.10% to +1.68%**, so the search is close to converged at the measurement
budget. And the Fisher K-tree bound is too loose on these demand shapes --
certified gaps of 33-44% against 20% on `d09` -- so on this tranche it is a
floor but not a usable ceiling.

### 8.2 The three specialists

Each changes the **search**, not only the construction, per Constraint 2; and
each forbids nothing, per Constraint 1.

`d07` -- **`vrp-spec-large-demand`.** At 93% mean fill nearly every
inter-route move is capacity-blocked: a relocate needs room for a customer
averaging 53 units, a swap needs two demands differing by less than the
receiving route's slack. The general search's partition is close to frozen
after construction. The specialist supplies the move it cannot make: over the
union of two routes -- six to ten customers at this route length -- Held--Karp
scores *every* capacity-feasible two-way split exactly, and the cheapest is
taken. Ruin is by whole route and by demand weight.

`d05` -- **`vrp-spec-quadrant`.** The generator's rule is read directly:
demand is 51-100 where `(x >= 500) == (y >= 500)` and 1-50 otherwise. The
coupling is stronger than §3's card states -- the family is `clustered` with
sigma = 6% of the grid, so a suburb almost never straddles a quadrant
boundary and each suburb is essentially all-heavy or all-light. The
construction cuts heavy customers into bearing-ordered chunks of ~60% of a
vehicle and lets regret-2 insertion fill the rest with light ones; the ruin
removes a route's heavy customers *together with* the light customers nearest
them, which is the removal whose repair can re-pair a heavy chunk with a
different light one.

`d10` -- **`vrp-spec-unitary`.** Unit demands make capacity a cardinality
bound, and the specialist takes all three consequences.
`CardinalityRouteModel` replaces the demand-vector sum with `len(route) <= 9`
-- not an approximation but the identical predicate, and it is the hottest
one in the search. The packing is already solved, so the construction aims at
*balance* rather than packing. And with every route at exactly nine,
relocation is dead, so the surviving inter-route move is the
cardinality-preserving three-route rotation `v1: R1 -> R2`, `v2: R2 -> R3`,
`v3: R3 -> R1`. It is a product of two transpositions, so the swap
neighbourhood contains it -- but only through an intermediate a
first-improvement descent will not enter. Run alone from a random
equal-cardinality partition it takes one instance from 40286 to 10964 against
`vrp-ils`'s 10592, which is what shows the operator works rather than merely
runs.

All three construct by a **superset** of `vrp-ils`'s own six-point savings
multi-start, then add their structural construction as an extra start. The
first tranche constructed *once*; that was a handicap of the apparatus rather
than of the specialization, and it is corrected here.

### 8.3 The numbers

`power` separates the two things a failed gate can mean, and the driver now
emits it rather than leaving it to prose: **resolved** -- the interval's upper
end is below 0.25%, so the data exclude a usable effect; **underpowered** --
the interval still contains 0.25%, so the finding is about `n`;
**worse** -- the interval lies entirely below zero.

| distribution | axis | n | headroom % | 95% CI | wins | gate | power |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `d01-uniform-control` | control | 48 | +0.017 | −0.206 .. +0.219 | 46% | no | resolved |
| `d02-short-routes` | subproblem size | 48 | −0.021 | −0.234 .. +0.187 | 56% | no | resolved |
| `d03-long-radial` | angular geometry | 48 | **−0.605** | −1.115 .. −0.134 | 38% | no | **worse** |
| `d04-suburbs` | spatial clustering | 48 | −0.068 | −0.310 .. +0.158 | 52% | no | resolved |
| `d05-quadrant-demand` | demand × geometry | 120 | −0.058 | −0.219 .. +0.101 | 46% | no | resolved |
| `d06-heavy-tail-demand` | demand distribution | 48 | +0.074 | −0.126 .. +0.278 | 42% | no | underpowered |
| `d07-large-demand-tight` | capacity tightness | 280 | **+0.124** | **+0.047** .. +0.201 | 57% | no | **resolved** |
| `d09-barrier-one-bridge` | non-Euclidean metric | 200 | −0.026 | −0.142 .. +0.082 | 48% | no | **resolved** |
| `d10-unitary-balanced` | pure cardinality | 120 | −0.021 | −0.136 .. +0.093 | 45% | no | resolved |
| **packing tranche pooled** | | 360 | +0.024 | −0.054 .. +0.100 | | no | resolved |

Rows at n=48 are §7's, unchanged. `d09` and `d07` were re-measured at higher
`n` under the identical protocol; `d05`, `d07` and `d10` are new.

**`d09` is now settled, and it is a real negative.** §7 left it at +0.011%
with a half-width of 0.313 -- "not detected", not "no headroom" -- and
estimated n≈150 to close it. At n=200 it is **−0.026% (−0.142 .. +0.082)**,
half-width 0.112, and the interval now excludes a 0.25% effect. The roster's
classic planted exploit -- a river with one bridge, the configuration
`problem-class-lineup.md` §5.1 named as the untried specialization -- has no
usable headroom. The +0.753% seen on eight `train` instances was the
eight-instance illusion, and it is now excluded rather than merely unrepeated.

**`d07` is the one row with a real effect, and it is still under the gate.**
At n=120 it read +0.152% with an interval excluding zero but containing
0.25% -- significant, but "not detected" against the threshold. Extended to
n=280 (a strict superset: the generator is sequential in its seed, so the
first 120 instances are the same instances) it reads **+0.124%
(+0.047 .. +0.201)**, half-width 0.077. The interval now excludes **both**
zero and 0.25%. So `d07` is simultaneously the first statistically
significant headroom this problem class has produced and a *resolved* failure
of the gate: the effect is real, it is a packing effect, and it is about half
the size a usable denominator needs.

Three things say the effect is genuinely the planted structure and not an
artifact. It tracks capacity tightness across the tranche -- `d07` runs at
93% mean fill and is the only positive, `d05` has 3-9% slack and reads
-0.058%, and `d10`, whose packing the baseline already solves exactly, reads
-0.021%. Its size was predicted before the validation run, from the same
operator applied as a post-pass on `train` (+0.26% mean, against +0.124%
measured after the operator pays for its own runtime). And the mechanism is
specific: at 93% fill a relocate needs room for a customer averaging 53 units
and a swap needs two demands differing by less than the receiving route's
slack, so the exact re-partition is the only move that reaches past a frozen
partition.

It is worth being precise about *which* half of the packing exploit pays.
The exact re-partition does not reduce the fleet -- it re-partitions the
union of two routes back into two. So the entire gain is "which customers
share a vehicle at fixed K", and the fleet-size half of the card contributes
nothing, for the geometric reason in §8.1 rather than merely because
`vehicle_fixed_cost` is zero: forcing K-1 costs 5401 of distance against the
~650 the two saved depot legs are worth, a loss of roughly eight to one.

The cost of the specialization is visible in the same run, because the driver
now records per-arm iteration counts: at a matched 2.0 s the baseline
completed **140.3** ILS iterations on average and the specialist **65.4**.
The specialist buys +0.124% with less than half the iterations, and the
residue is the dynamic program itself.

Incidentally, the two `d07` runs calibrate the rig's own noise: the same 120
instances read +0.152% in one run and +0.159% as the first 120 of the other.
A paired mean over 120 instances of a wall-clock-budgeted search moves by
about 0.01% between runs, which is well under every effect discussed here.

### 8.4 What was tuned, stated as promised

**No parameter sweep was run and no parameter variant was adopted.** Every
specialist was measured at the configuration it was written with. §5.1's
four-variants-at-n=8 exercise was deliberately not repeated, because its own
conclusion was that adopting from it would be selecting noise.

Two **structural** defects were found after a `train` `n=8` check and fixed.
Both were diagnosed from iteration counts and a profiler rather than from the
headroom number, and both are recorded because "the specialist was too slow
to use its own specialization" is the most dangerous way for this measurement
to produce a false null:

1. **The exact operators ran on every repaired candidate.** On `d07` the
   specialist completed **41 ILS iterations against the baseline's 150** and
   lost 0.55% on `train` doing it. An intensification operator belongs where
   the search actually goes, so `polish` is now gated to candidates the
   acceptance rule will keep. Opt-in via `SpecialistBase.polish_only_promising`,
   default `False`, so the first tranche is untouched.
2. **Two operators were far more expensive than their own bounds claimed.**
   `cyclic_transfer`'s budget counted *triples* while the real cost is the
   position scans, so one nominally bounded sweep spent **72% of a 2.0 s
   budget**; and `exact_pair_reoptimize` re-solved identical unions, running
   the dynamic program 524 times in a single solve. The scans are now charged
   against the budget and the DP is memoized on its union, which is sound
   because the optimal split of a union depends only on the union.

After both fixes `d10` runs at parity with the baseline on iterations and
`d07` at about a third -- the residue is the dynamic program itself, which is
the specialization and not overhead.

The tranche-one specialists were then checked by **differential comparison
against the landed implementation at `fc0a78a`**: five specialists, twenty
`train` instances, a fixed iteration cap instead of a wall clock so the
comparison is deterministic. **20/20 identical costs**, so §7's numbers
reproduce unchanged.

One further honest note: the design was iterated while `train` headroom
numbers were visible. The changes above were driven by iteration counts and
profiles, but they were not made blind, and the reader is entitled to weigh
that. Nothing was iterated on `validation`, which every reported number comes
from, and the `challenge` zone was not opened.

### 8.5 The verdict

Nine of the twelve rows now have a hand-specialist and a measured number.
They span exact small-subproblem optimization, angular geometry, spatial
clustering, demand distribution, a non-Euclidean metric, demand coupled to
geometry, capacity tightness, pure cardinality, and one negative control.

**No. CVRP as generated by this repository does not offer measurable headroom
to a competent specialist at a 2.0 s budget.**

Zero of nine rows clear the gate. Seven are *resolved* nulls -- the data
exclude a 0.25% effect, they do not merely fail to find one. One (`d03`) is
significantly **worse** than the baseline. One (`d07`) is significantly
**better** and is resolved at half the size the gate requires. Pooled over
the packing tranche the estimate is +0.024% (−0.054 .. +0.100).

This is stated without hedging because it is the outcome §5 declared in
advance as expected and valuable, and because it is a named falsifier:
thesis §8's first bullet is "deployment distributions with plausible
real-world structure turn out to offer negligible headroom over a competent
general baseline (`general - specialist` is consistently near zero)." That is
what nine rows now show. Per `problem-class-lineup.md` §5.3 and thesis §9,
**no deployment distribution in this repository has verified headroom, and
this change does not add one.**

One loose end, named rather than buried: `d06-heavy-tail-demand` remains the
only *underpowered* row (n=48, +0.074%, −0.126 .. +0.278). Its interval still
contains 0.25%. Resolving it needs n≈100, about eight minutes, and it is the
cheapest remaining item on this roster.

### 8.6 Why -- diagnosis

§7 listed four candidate explanations. Weighed against what was actually
observed:

**The general solver already adapts to this structure at run time. Primary,
and strongly supported.** The mechanism is concrete and it is the same one on
every row: *every prior this roster plants is expressible in the distance
matrix, and every one of `vrp-ils`'s operators is defined in terms of that
matrix.* Its savings multi-start sweeps lambda from 0.6 to 1.4 and mu from
0.0 to 0.3 and keeps whichever wins **on the instance in front of it**, which
is per-instance construction adaptation rather than a fixed constant. Its
candidate lists are the k nearest customers *under the instance's own
metric*, so they are automatically intra-cluster on `d04`, intra-sector on
`d03`, and same-bank on `d09` -- on a barrier instance the metric itself
defines who is near, so the candidate list is bank-aware without being told a
river exists. Its radial ruin is defined by the same matrix, so it is already
a cluster ruin on `d04` and already a gate ruin on `d09`.

A hard-coded prior is therefore not new information. It is a lower-resolution
copy of information the general solver recomputes, per instance, more
accurately. `d03` is the clean proof: its sweep-and-sector prior is *correct*
about the geometry -- the depot really is in a corner and routes really are
angular wedges -- and it still loses by 0.605%, because committing to the
prior costs more than the prior is worth against a search that would have
found the same partition anyway.

**The structure is too easily discovered. Supported -- it is the same fact
from the other side.** The strongest single piece of evidence is `d09`: the
barrier metric is the most genuinely non-Euclidean structure in the roster,
it is the one the thesis singles out as having a *known correct*
specialization, and at n=200 it is resolved at −0.026%.

**The specialists are not strong enough. Partially true, and bounded.** In
its favour: the `d07` specialist runs at **65 iterations against the
baseline's 140** at a matched budget, purely because `_exact_subset_costs` is
a Python dynamic program, and a compiled one would recover most of that gap.
Larger exact neighbourhoods -- a three-route re-partition, or set
partitioning over enumerated route columns -- were not tried. Against it, and
this is the part that bounds the objection: three operator classes were tested
at their *provable* limit rather than at a heuristic approximation of it, and
the ceiling in each case is small. Exact Held--Karp over every route recovers
0.000%. The exact two-route re-partition, which is optimal over its
subproblem, recovers +0.124%. The three-route cyclic transfer demonstrably
works -- it takes a random partition from 40286 to 10964 -- and finds *zero*
improving moves on a converged baseline solution. Those are ceilings on what
those operators can deliver here, not artifacts of how well they were coded.

**The instances are small enough that a good general heuristic is
near-optimal. Unsettled by this evidence, and it should not be claimed.** The
supporting observations are real: ten times the budget buys only +0.10% to
+1.68%, and every exact operator above returns almost nothing. But the
certified gaps are 20-44%, so these solutions are *not* demonstrably close to
optimal in absolute terms -- the Fisher K-tree bound is simply too loose on
these demand shapes to adjudicate. The honest statement is narrower: the
improvements *reachable by the operator classes tried* are of order 0.1%,
which is not the same as proving little room exists.

### 8.7 What a stronger specialist would need, and what to do next

Stated explicitly, because a weak specialist making real headroom look absent
is the one failure mode this measurement cannot tolerate. **A stronger `d07`
specialist is possible than the one measured here**, in a specific and
unglamorous way:

1. **Compile the dynamic program.** The `d07` specialist spends its
   specialization budget in interpreted Python and runs at 47% of the
   baseline's iterations. A numba or C `_exact_subset_costs` is a pure
   engineering change that costs no principle, and on the arithmetic above it
   is the one change with a plausible path from +0.124% to the 0.25% gate.
   This is the first thing to try and it is cheap.
2. **A three-route exact re-partition**, or set partitioning over enumerated
   route columns, which is the operator class that decides the *global*
   partition rather than a pairwise one. Unions of 12-18 are past Held--Karp
   but not past a column formulation.
3. **A non-zero `vehicle_fixed_cost`.** The fleet-size half of the packing
   exploit is nulled here, and the route minimizer that would exploit it is
   already written and works. But note this changes the *objective*, not the
   distribution, so it cannot rescue any number above -- it opens a different
   and arguably better-motivated question, since a real operator pays per
   vehicle-day. Do the cheap version first: sweep the fixed cost on eight
   `train` instances to find where K-1 overtakes K, roughly five minutes, and
   only commit to a full measurement if the crossover sits at a cost a
   deployment would plausibly charge. On the instance measured in §8.1 the
   crossover is below 5401 per vehicle but otherwise unknown, because that
   figure came from a penalty-minimizing ejection chain rather than a
   distance-optimized search at fixed K.
4. **The deployment budget.** Everything here is at 2.0 s; the harness's own
   derived 27 s is untested. The city-headroom precedent is that headroom
   *shrinks* as budget grows, so this is unlikely to help, but it is the
   budget an operator would actually use.

For the campaign, the operational consequence is the one §7 anticipated and
this section confirms across a second, structurally independent axis: **the
CVRP roster is not where campaign budget should go.** Nine rows, five kinds
of planted structure, one significant positive at half the required size. The
falsifier fired, it fired cheaply -- about ninety minutes of compute across
both tranches -- and finding it now is worth more than the roughly thirty
campaigns it redirects.
