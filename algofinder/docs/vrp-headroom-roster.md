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
