# The CVRP deployment roster: twelve distributions with planted exploits

**Status: pre-registration.** This document is written and committed *before*
any headroom number exists. Its purpose is to fix, in advance, what structure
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
