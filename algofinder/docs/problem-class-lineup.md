# The four problem classes

This document decides which problems AlgoFinder is *about*. It follows
`thesis-distributional-specialization.md` and should be read after it.

The repository currently carries eleven declared problems, seven
implemented, accumulated opportunistically. That list was fine while the
question was "does the harness run." It is the wrong list for the two
questions now being asked of the project:

1. **Can an automated pipeline specialize a solver to one declared
   deployment distribution and beat a competent general baseline?**
2. **Is this environment worth selling to an AI lab as a place to train
   and validate models?**

Both questions are answered by the *problem class*, not by the harness.
A class with no headroom cannot answer the first no matter how good the
search is (thesis §6: if `general - specialist` is near zero, nothing
measured on it means anything). A class that is trivially memorized, or
that costs a minute per evaluation, cannot answer the second.

So: four classes, chosen deliberately, argued below.

> **On citations.** The literature claims here were gathered by targeted
> search and are attributed to specific sources. Where a source could not
> be reached or a number could not be extracted, the text says so
> explicitly rather than rounding the uncertainty away. §8 lists
> everything still unverified.

---

## 1. The lineup

| # | Class | Subproblems | Objective | Verification | Status |
|---|---|---|---|---|---|
| 1 | **Vehicle routing** | `cvrp`, `vrptw` (TSP as a special case) | total travel cost + fixed fleet cost | strict combinatorial check, O(n) | **implemented in this change** |
| 2 | **Polynomial & modular arithmetic** | `multiply`, `ntt`, `multipoint-eval`, `gcd` | wall time to a *bit-exact* answer, integrated over a size band | output is exactly checkable; the *objective* is timing and needs discipline | to build |
| 3 | **Sparse matrix reordering** | `fill-reducing`, (later) `precondition-solve` | `nnz(L)` / Cholesky flop count from symbolic factorization | exact integers, no floating point at all | to build |
| 4 | **Disjunctive scheduling** | `job-shop`, `flow-shop`, `parallel-dag` | makespan | strict precedence + machine-disjunction check, O(operations) | partially present, to consolidate |

Classes 1 and 2 were given. The argument for 3 and 4 — and against the
alternatives, two of which came close — is §3.

The lineup is deliberately spread across a 2×2 that matters for both
goals:

|  | **objective is solution quality** | **objective is cost of computation** |
|---|---|---|
| **geometric / metric structure** | 1. Vehicle routing | 3. Sparse reordering (the matrix *is* a graph with geometry) |
| **no metric, pure combinatorial or algebraic** | 4. Disjunctive scheduling | 2. Polynomial arithmetic |

Two classes ask "find a better object"; two ask "compute the *same*
object faster." Those are different RL problems with different action
spaces, and an environment that only contains the first kind is a
narrower product.

---

## 2. The criteria, and why each one is load-bearing

Each criterion below exists because failing it makes a specific claim in
the thesis unmeasurable.

**C1. Exactly verifiable objective.** Not "we trust the solver's
self-report." A returned solution must be independently checkable, and
its cost independently recomputable, from the instance alone. The
DIMACS-12 VRP controller is the right model: *the controller's recomputed
cost is authoritative, never the solver's printed value.* The repo
already enforces the pattern in
`instances/base.py::annotate_best_known`, which re-verifies an exact
solver's claim before recording it.

**C2. Genuine exploitable distributional structure.** There must exist a
hand-specialization that measurably beats the general baseline on a
declared distribution. This is the *denominator* of
`specialization_recovery`. Thesis §7 makes it a precondition: verify the
headroom before spending any search budget. The strongest form of
evidence for this is a **measured rank flip** — a table where the
first-place algorithm changes when you slice by instance family — not
prose asserting that families differ.

**C3. A competent general baseline with real headroom left.** Both halves
matter and they pull against each other. A strawman baseline makes every
gain fake; a baseline at the true optimum makes every gain zero. There is
also a third failure that is easy to miss: a baseline that is *strong but
unmodifiable* (a C binary whose internals the search cannot reach) turns
the project into algorithm *selection* rather than specialization.

**C4. Distinct algorithmic character.** The unit of evidence is a
*distribution*, and the unit of generalization is a *class*. Four classes
that are all "permutation + 2-opt" give one result reported four times.

**C5. Resistance to memorization.** A solver that stores answers keyed by
instance must not win. This is the "overfitting to the sample" failure of
thesis §4, and it is the single thing that makes a benchmark worthless to
an AI lab. Note the subtler version: published *heuristics* are also
memorizable. A pipeline that regurgitates CHOLMOD's documented
`f/|L| ≥ 500` switching rule scores well while discovering nothing.

**C6. Cheap evaluation.** Thesis §7: twenty distributions with a few
replicates beats four replicates on one. That design is only affordable
if an evaluation is milliseconds-to-seconds, deterministic, and does not
need a cluster.

**C7. Usable as an RL environment.** Added for the second goal. Needs:
unlimited fresh instances from a parameterized generator; a dense or
shapeable reward; a verifier that explains *why* an action was rejected
rather than returning a bare `False`; a natural difficulty curriculum;
and episode costs low enough for on-policy rollouts.

---

## 3. The choices

### 3.1 Class 1 — Vehicle routing (given)

**Why it stays the anchor.** VRP is the class where the thesis's own
motivating story is literally true, and — unusually — where the rank-flip
evidence has already been collected by someone else and published.

**C2 is not asserted here, it is measured.** From the DIMACS-12
implementation challenge result tables:

- **CVRP Phase 2** ran 8 finalists on 100 *fresh* instances drawn from
  the Uchoa generator with unseen seeds — which is exactly the
  `test_iid` protocol thesis §4 demands. **Three different solvers hold
  first place depending on the slice**: FHCSolver overall, MDM-HGS on
  long routes, AILS-II on large `n` (mean primal integral 0.0488 vs
  MDM-HGS's 0.1198, a 2.5× gap on that slice alone). FSP4D moves from 3rd
  to 7th on the route-length axis alone.
- **No solver wins more than 21% of instances.** The best single solver
  averages PI 0.0343; a per-instance oracle averages **0.0114 — a 3.0×
  improvement**. That is the denominator, measured, on a problem where
  everyone has been optimizing for decades.
- **Phase 1 by family**: four different first-place solvers across six
  families. MDM-HGS is first on the X set and **sixth on the AGS
  real-world 3k–30k instances** (PI 4.22 vs FSP4D's 0.653).
- Uchoa et al. (EJOR 257(3):845–858, 2017) say it outright: *"some methods are more suited for
  short routes and other methods for longer routes."*
- **The VRPTW challenge winner hard-codes a two-feature selector.** Kool
  et al. branch on (>25 customers per route) and (any time window >70% of
  the horizon) to pick between three parameter schedules. That is this
  project's pipeline, executed manually, by the people who won.

**Honest qualification: lead with CVRP, not VRPTW.** On VRPTW one solver
(Router) wins 71% of Phase 1 and 59% of Phase 2, and oracle headroom is
only ~10%. Both subproblems are implemented, but the experimental weight
should sit on CVRP.

- **C1** — strict and cheap. Every customer served exactly once, capacity
  per route, hard time windows with waiting allowed, depot return, fleet
  size. Implemented in `problems/vrp.py::CVRPState.check`, which returns
  a `FeasibilityReport` naming every violated rule.
- **C3** — see §4. The published reference points are HGS-CVRP at 0.11%
  mean gap to best-known and FILO at 0.34% in a flat 75 s, against LKH-3
  at 1.00% and **OR-Tools at 4.01% with zero best-knowns matched**.
  Accorsi, Lodi and Vigo specifically call out that ML papers
  "erroneously" treat OR-Tools as a strong baseline — a trap this project
  must not fall into, since a 4% baseline makes any gain look enormous.
- **C4** — geometric, metric, constructive-then-local-search.
- **C5** — the best of the four, and the mitigation is already worked out
  in this exact domain. `generator.py` from the Uchoa work is a 7.5 KB
  seeded script parameterized by
  `(n, depotPos, custPos, demandType, avgRouteSize, id, seed)` — **378
  structural cells**. The generator shipped in `instances/vrp.py` is
  aligned to those axes: depot positioning (central / eccentric /
  random), customer positioning (random / clustered / random-clustered,
  plus `barrier`), demand shape (five of the published seven — unitary,
  uniform, large, small-large, and the geometry-coupled `quadrant`), and
  **average route size**, which is the axis Uchoa's own text singles out
  (*"some methods are more suited for short routes and other methods for
  longer routes"*) and is therefore the one most likely to carry real
  headroom. Route size is drawn in the published work from `T(3,6,25)`
  split into quintiles; `avg_route_size` takes the target directly and
  sets capacity to `total_demand * r / n`. DIMACS Phase 2 drew fresh seeds from it; the VRPTW
  phase applied a pure depot-position shift holding everything else
  fixed. **XML100 supplies 10,000 instances at n=100 across all 378
  cells, every one proven optimal** — free ground truth for training
  cells with fresh test draws. This is the contamination protocol to
  copy.
- **C6** — the published protocols are expensive (Vidal's 2.4n s ⇒ ~27.5 h
  per solver sweep of the X set; FILO's flat 75 s ⇒ ~2 h). **Work at
  n=100–400 on XML100 cells**, where a 26-instance distribution cell
  evaluates in minutes.
- **C7** — good. Actions are natural, reward is the cost delta, the
  verifier explains rejections, and instance size is a clean curriculum.

**TSP is folded in, not kept alongside.** `tsp_as_cvrp_state` builds the
CVRP whose only feasible solutions are Hamiltonian cycles: one vehicle,
zero demands. This is not a cosmetic re-labelling — it means the CVRP
baseline is *scored against* the repository's existing TSP solvers on
identical instances, which is how §4 establishes the baseline is not a
strawman.

### 3.2 Class 2 — Polynomial and modular arithmetic (given)

**Why it belongs.** This is the class where the project's thesis is not a
hypothesis but shipped engineering. Real arithmetic libraries already
produce *exactly* the artifact this project claims to produce
automatically: a machine-tuned dispatch table of size thresholds.

The numbers are not close:

- **GMP** declares **78 `*_THRESHOLD` names** in `gmp-impl.h`, 75 of them
  tuned by `tune/tuneup.c`, and ships **118 per-CPU `gmp-mparam.h`
  files**. Skylake alone carries 68 thresholds plus a **227-entry FFT
  split table**. Across GMP's own 44 monitored hosts the measured spread
  is `MUL_TOOM22` 14–46 (3.3×), `MUL_TOOM33` 30–129 (4.3×), `MUL_FFT`
  2112–11136 (**5.3×**), `GCD_DC` 206–1003 (4.9×). The orderings even
  flip between machines (Skylake `TOOM44`=208 > `TOOM33`=73; Zen3
  130 > 89).
- **The shipped defaults are measurably stale.** GMP's own dashboard
  flags Skylake `GCD_DC` measured at 1003 against a configured 618, and
  Apple M1 measured at 206 against a configured 435 — off by 2.1×.
- **FLINT** sets `FLINT_FFT_SMALL_MUL_THRESHOLD` to 240 (Zen3) / 500
  (Skylake) / 810 (M1) / 1000 (generic) — a 4× spread — with maintainer
  comments reading `/* warning: set by default, likely not optimal */`
  and `/* Tuning for generic CPU. Is probably far from optimal. */`. Its
  changelog quantifies the prize: *"tuning algorithm cutoffs for each bit
  size. The speedup is more than 2x for some sizes."*
- **The tables are non-monotone with structural discontinuities.**
  FLINT's `fft_mul_tab` falls 1326 → 80 across modulus bit-widths then
  **jumps back to 438 at 22 bits** when a packing trick stops applying;
  `nmod_poly_gcd_hgcd_cutoff_tab` drops 1901 → 1170 at the 32/33-bit
  boundary. One FLINT function (`mpn_mod/poly_mullow.c`) carries **600
  tuned constants**.
- **NTL** ships `// FIXME: I should have a way of setting all these
  crossovers automatically` in `src/ZZX1.cpp`, and its `zz_pX` plain→FFT
  crossover is 150 for an FFT-friendly prime versus 500 for a 3–4
  CRT-prime modulus *on the same machine*.
- **FFTW3** (Frigo & Johnson, Proc. IEEE 93(2):216–231, 2005) quantifies
  the cost of getting it wrong: `FFTW_ESTIMATE` alone *"imposes median and
  maximum speed penalties of 20% and 72%"*, and *"using the wrong
  machine's plan imposes a speed penalty of 20% or more for at least 1/3
  of the cases benchmarked, up to 40%."*
- **Cryptographic NTT flips winner with modulus family, ring size, and
  ISA simultaneously.** Saber's ring is NTT-unfriendly yet NTT beats
  Toom-Cook by 61% on Cortex-M4; the same authors use one 32-bit NTT on
  M4 and two 16-bit NTTs plus CRT on AVX2; Cortex-M3 needs a third
  decomposition because its long-multiply instruction is
  early-terminating and therefore unusable on secret data. On GPUs,
  ZKProphet reports *"no single MSM or NTT implementation is universally
  fastest across all problem scales."*

- **C1** — the *answer* is bit-exact, and this is the cleanest
  correctness story of the four: compare against a reference
  implementation (GMP ships `tests/refmpn.c` for exactly this), plus
  Schwartz–Zippel evaluation at random points and CRT spot-checks for
  large operands. **One real hazard:** several fast algorithms have input
  range preconditions (Plantard reduction's `q < 2^{l-α-1}`; lazy-reduction
  NTTs), so a specialized routine can be correct on its tuning
  distribution and silently wrong outside it. Verification must include
  extremal inputs, not just distribution samples.
- **C2** — the deployment distribution is *operand shape*: fixed modulus,
  fixed degree band, coefficient bit-width, one-sided size ratios
  (4096-bit × 64-bit is a different algorithm from 4096 × 4096),
  sparsity, and repeated operands (a fixed evaluation-point set makes
  multipoint evaluation precomputable). Every one is a real deployment
  property of a crypto or coding-theory inner loop.
- **C3** — this is the class's *hardest* criterion, and it cuts the
  opposite way from every other class: the baseline is **too strong**.
  GMP is decades of hand-written assembly plus its own autotuner.
  Re-deriving the threshold ladder only ties it. The two places real wins
  exist are (i) retuning where the shipped defaults are stale or generic
  — FLINT's `generic` profile, NTL's hardcoded crossovers, GMP's own
  flagged mismatches — and (ii) specialization *beyond* threshold
  setting: fixed-size straight-line kernels, precomputed twiddles,
  eliminated dispatch. Libraries can never ship (ii) because they must
  stay general. That is the headroom, and it should be stated as the
  target up front.
- **C4** — completely distinct: exact arithmetic, divide-and-conquer
  recursion, no search at all.
- **C5** — subtle, and worth stating precisely. A model plausibly knows
  the whole algorithm ladder and rough default constants. **That earns
  nothing**: no memorized number is right for an arbitrary machine (3–5×
  spread, shipped values off by 2×), the tables are far too large to
  recite (600 constants for one function), and they are non-monotone with
  discontinuities that cannot be inferred from asymptotics.
- **C6** — the cheapest of the four in raw terms (`mpz_mul` is 0.78 µs at
  512 bits, 7.26 ms at 2 Mbit).
- **C7** — good, once the objective is fixed. See below.

**Correction to the obvious design instinct, and it matters.** The
natural move is to score a deterministic *operation count* instead of
wall time, to escape timing noise. **Do not.** FFTW's authors state
flatly that *"there is no longer any clear connection between operation
counts and FFT speed"*, and SPIRAL's DFT formula space contains formulas
differing by only O(n) operations whose performance differences are
*"due to differences in locality, block sizes, and data access
patterns."* An operation-count objective would optimize the wrong thing
and would make the whole class unfalsifiable.

The objective must be wall time, measured with discipline. The
discipline is GMP's, and it is worth copying exactly: min-of-k repeats
(~1–2% reproducibility, against ~15% batch-to-batch variance) and a
**"total badness" integral over a size band rather than a pointwise
argmin** — because crossovers are *by construction* the points where two
algorithms are within a few percent of each other, so pointwise
comparison is pure noise there.

### 3.3 Class 3 — Sparse matrix reordering (**accepted, with the scope narrowed**)

The recommendation was "sparse numerical linear algebra: matrix
reordering, preconditioner selection for iterative solvers." Accepted —
but the two halves are not equally good and should not be shipped
together. **Reordering is the strongest C1 in the entire review;
preconditioner selection is the weakest.** Start with reordering.

**The distributional fit is almost too good, and the libraries prove it
by shipping portfolios.**

- **CHOLMOD's documented default is itself an algorithm selector**: try
  AMD; if `f/|L| ≥ 500` and `|L| ≥ 5a`, also try METIS and keep whichever
  gives fewer nonzeros. SuiteSparseQR has an analogous cascade,
  UMFPACK auto-selects among three strategies, and MUMPS's `ICNTL(7)`
  defaults to *auto* over {AMD, AMF, SCOTCH, PORD, METIS, QAMD}. When
  every serious library ships a portfolio, "the right algorithm depends
  on the matrix family" is not a hypothesis.
- **The family flip, verbatim** (CHOLMOD, TOMS 2008): *"Nested dissection
  orderings (METIS and NESDIS) are typically better than minimum degree
  (AMD) for 3D problems, and often tie in quality with AMD for 2D
  problems."* And the opposite corner (KLU, TOMS 2010): *"AMD gives best
  results on circuit matrices"*, where supernodal methods "are not
  effective because of the extreme sparsity."
- Portfolio value is quantified: CHOLMOD's cascade is fastest for only
  20% of 137 matrices but within 10% of fastest for 78%; on Gould, Hu and
  Scott's 42 larger matrices it invoked both AMD and METIS on 30 of 42.
- The deployment story is the most literal of any class. A simulation
  code discretizes the same PDE on the same mesh family and factors the
  resulting matrix *every timestep, for years*. The distribution is not
  merely narrow — it is fixed by physics and known in advance.

- **C1 — the best in the review, and the reason to lead with this
  subproblem.** Permutation validity is O(n). `nnz(L)` and the Cholesky
  flop count are **integers determined by the sparsity pattern alone**,
  computed by symbolic factorization (elimination tree plus column
  counts) in near-O(nnz) **with no floating-point arithmetic anywhere**.
  Bit-identical across machines, and ungameable. *Caveats, stated:* this
  is exact for Cholesky only (LU with partial pivoting depends on numeric
  pivots), and scoring by wall clock instead of fill/flops throws the
  exactness away.
- **C2** — see above. Additionally, a 2023 survey of Lighthouse (arXiv:1408.1363) reports
  that *the optimal selector itself* differs by library (BayesNet best
  for PETSc, random forest for Trilinos) — the distribution-dependence
  goes a level deeper than the algorithms.
- **C3** — the honest baseline is **CHOLMOD's actual cascade**, not a
  single-method strawman. Beating "AMD only" would prove nothing; the
  library already does better than that by default.
- **C4** — distinct: a graph-structural, integer-valued problem with no
  metric geometry and no local-search neighbourhood in the routing sense.
- **C5 — the biggest risk of the four, and it needs two explicit
  decisions.** SuiteSparse is **2,904 matrices with 90 `kind` labels and
  grew by only 11 in three years** — a frozen, named, heavily-tabulated
  collection. Worse, **the `kind` string ships in the metadata and is
  itself a near-oracle** ("circuit simulation" → AMD + BTF). The
  benchmark must decide whether `kind` is an allowed feature or a leak,
  and say which. And the published *heuristics* are memorizable too:
  CHOLMOD's `f/|L| ≥ 500` rule is in the TOMS paper, so a pipeline can
  recite it and score well while discovering nothing. Mitigations:
  generate fresh matrices (PDE discretizations on random meshes,
  random-geometry graphs, scale-free graphs), and report **balanced**
  accuracy or per-family win rate, because label imbalance in this domain
  is severe (one solver-preconditioner class covers >50% of cases in the
  RAF study; Morpheus-Oracle reports 92.63% raw versus 80.22% balanced
  accuracy). **The obvious mitigation carries its own warning**, and it
  comes from the collection's maintainers: SuiteSparse's own About page
  states that *"performance results with artificially-generated matrices
  can be misleading."* So generation cannot simply replace the collection
  here the way it can in class 1 — the resolution is to hold out real
  matrices by `kind` and use generated families only as a diagnostic
  split, not as the primary `test_iid`.
- **C6** — the cheapest large family-conditioned benchmark available:
  near-zero when scored symbolically.
- **C7** — very good, and the action space is small and typed.

**Why `precondition-solve` is deferred rather than shipped now.** It has
the largest measured spread of anything in this review — a GNN
preconditioner selector over 614 SuiteSparse matrices and 33
solver×preconditioner classes turns `circuit_1` from *>600 s (timeout)*
into **0.42 s**, and Sood's thesis reports **7.4× over PETSc's default
GMRES + BlockJacobi**. But it fails C1 as stated: **`‖b − Ax̂‖/‖b‖` is a
tolerance, not a proof.** A small residual does not imply a small error
(it is bounded by `κ(A)·‖r‖/‖b‖`), residuals stagnate, floating-point
non-determinism is the default in PETSc/Trilinos/MUMPS, and
BiCGStab/ILU breakdown must be caught explicitly. It also fails C6: good
configurations run in 0.2–0.6 s while bad ones burn the full timeout, so
**the labelling budget is dominated by the configurations you don't
want** (Sood's dataset is ~156,000 solves). Add it once the reordering
pipeline is trusted, and when it is added, pin down tolerance and norm
(prefer backward error), a fixed right-hand side, an iteration cap *and*
a wall-clock timeout, and the machine and rank count.

**A concrete opening.** The literature contains no published table of
"best reordering by SuiteSparse `kind`" at scale. The clean statements
(CHOLMOD on 2D versus 3D, KLU on circuits) are prose. Since symbolic
factorization makes the experiment nearly free and exactly verifiable,
producing that table is plausibly the single best unclaimed task in this
whole space — and it is squarely inside this project's competence.

### 3.4 Class 4 — Discrete constrained search: **disjunctive scheduling**

The recommendation offered SAT/CSP *or* job-shop scheduling. These are
not interchangeable, and the evidence gathered makes this the closest
call in the lineup. It is argued rather than assumed, and the losing
candidates are named with their numbers.

#### 3.4.1 SAT is the strongest evidence and still the wrong choice here

Understating SAT's case would be dishonest. It is the best-evidenced
distributional-specialization domain in computer science, and two of its
results are more on-thesis than anything in the other four classes:

- **SPEAR** (Hutter et al., FMCAD 2007) is `specialization_recovery`
  measured, on one parameterized solver, with a three-level ladder:
  hand-tuned default (a week of expert effort *by the solver's own
  author*) → **generic** tuning on mixed industrial instances (~2× on
  bounded model checking, ~78× on software verification) →
  **distribution-specific** tuning (a further >2× and >20×). The
  end-to-end figure is **4.5× on BMC and 500× on software
  verification**, and the clinching sentence is *"SPEAR with the default
  settings even times out on four SWV instances after 10 000 seconds,
  while the tuned version solves every single instance in less than 20
  seconds."*
- **SATenstein** configured a 41-parameter framework (4.82×10¹²
  instantiations) separately on six distributions and **outperformed all
  11 state-of-the-art SLS solvers in all six categories**. **Hydra**
  reached comparable quality from one parameterized solver with *zero*
  domain knowledge, beating a 17-challenger portfolio on under a third of
  the CPU time.
- **The oracle gap survives homogenization.** SAT Competition 2023's main
  track (400 instances, 5000 s per instance, PAR-2, single core) fielded
  49 sequential solvers, nearly all Kissat/CaDiCaL
  derivatives. A per-instance oracle over that near-identical field still
  solved **346 versus the single best solver's 284 — 22% more instances,
  PAR-2 halved (1.95×)**. So "just use Kissat" is the baseline you are
  trying to beat, not the answer.
- Verification is the best anywhere: a model checks in one linear pass,
  and DRAT has been mandatory for UNSAT since 2013 with formally verified
  checkers (cake_lpr in HOL4/CakeML, GRAT in Isabelle/HOL).
- The anti-contamination protocol is already written: instances are
  scrambled, 20 fresh instances per team are mandatory (306 of 400 in
  2023 were new), 2024 added an isomorphism checker, and the 2022
  Anniversary Track carries an explicit rule that *"solvers which contain
  code which could be perceived as instance-specific branching or a
  result-lookup table will be disqualified."*

**Why it is nevertheless not class 4, on three grounds.**

1. **The objective is a decision, so the metric becomes runtime.** Every
   piece of measurement apparatus this repository has built —
   `gap_percent`, `best_known`, `specialization_recovery` — assumes a
   continuous cost. Scoring runtime imports hardware dependence and a
   heavy tail, and the headroom numbers most often quoted are inflated:
   **ASlib's famous SBS→VBS factors of 10–413× are PAR10 ratios magnified
   by the 10× timeout penalty**, whose honest counterparts are the
   competition PAR-2 ratios of 1.4–2.0× and instance-count deltas of
   +10–22%. A project whose §9 already reports effect sizes below the
   resolution of its own setup should not adopt the noisiest metric
   available.
2. **UNSAT verification carries a 1–9× checking bill.** SAT Competition
   2023 allowed 5,000 s to solve and **45,000 s for the checker tool
   chain**. Checker timeouts count as unsolved and visibly perturb
   rankings (2024: GRAT 2, DPR-trim 17, VeriPB 25 timeouts). GRAT's own
   benchmark over 235 certificates cost 44 h of checking; Schur number
   five cost ~14 CPU-years to solve and **"a little more than 36 CPU
   years" to check**, with proofs in the petabyte range. *There is an
   escape hatch* — restrict to satisfiable instances and checking is
   near-free — but it narrows the class.
3. **The competent baseline is unreachable from inside this
   repository.** A competent SAT solver is a large C artifact. Wrapping
   one satisfies C3 and destroys the point, because the search space a
   small model can edit sits *outside* the binary. Writing a Python CDCL
   satisfies nothing: it is a strawman by two orders of magnitude, and
   thesis §3 forbids that explicitly.

Note that objection 3 is the one that would be *fixed* by the
SPEAR/SATenstein model — expose a parameterized C solver's configuration
space as the genome. That is a real option, and it is why SAT is recorded
below as the first candidate for a fifth class rather than dismissed.

#### 3.4.2 Maximum clique was the closest runner-up

Rejected in the first draft on the grounds that "the structure collapses
to graph density." The evidence refutes that, so the rejection is
restated honestly.

A 2025 selection study over 4 exact solvers and 572 instances (28–55,371
nodes, densities <0.001–0.9963) reports clean per-family win rates:
sparse → **dOmega 90.0%** with CliSAT winning *zero*; structured
combinatorial → **MoMC 65.8%**; random → dOmega 62.8%; artificial-hard →
MoMC 56.8%. Its selector achieves 90.43% accuracy, **13.6% better clique
size** than the single best solver, **9.4× runtime speedup**, and closes
72% of the oracle gap. An independent instance-space analysis over 6,138
instances reports 88% top-1 / 97% top-2 selection accuracy. The mechanism
is concrete rather than statistical: kernelization and core-number
pruning are the *only* viable approach on 10⁸-edge sparse graphs and are
useless on dense DIMACS synthetics, where coloring-bound branch-and-bound
wins.

That is better-quantified C2 than scheduling has, and better C4 (it would
add an exact branch-and-bound regime the lineup otherwise lacks).
**It loses on C3, for the same reason SAT loses**: the competent
baselines are CliSAT, MoMC and dOmega — C++ artifacts — and a Python
branch-and-bound is not within reach of them. Applying that objection to
SAT and not to max-clique would be special pleading. It is recorded as
the second candidate for a fifth class, ahead of everything in §3.5.

#### 3.4.3 The case for disjunctive scheduling, which is accepted

- **C1** — makespan is an exact integer, and feasibility (job-order
  precedence, one operation per machine at a time, no overlap) is a
  single O(n·m) pass. Same *shape* of verifier as VRP's, so the same
  `FeasibilityReport` contract works, and there is no proof-checking
  problem anywhere.
- **C2** — real, and there is at least one measured rank flip. Zhang et
  al. (NeurIPS 2020) report that the best priority dispatch rule
  **changes with instance size**: FDD/MWKR is best at 6×6 (24.0% gap)
  while MOPNR overtakes it by 30×20 (44.7% vs 48.6%); their own learned
  policies degrade across sizes the same way. Strassl and Musliu
  (*Computers & OR* 141:105661, 2022) built a JSSP algorithm selector
  that **obtained the best solution on 90% of instances against 64% for
  the best individual algorithm**. Pagnozzi and Stützle (EJOR 276(2),
  2019) used grammar-based automatic assembly under irace to *"generate a
  new state-of-the-art algorithm for some of the most widely studied
  variants of the PFSP"* — automated specialization beating human SOTA,
  in this exact class. And irace's own formal problem statement is this
  project's thesis stated as a definition: find the configuration
  minimizing expected cost over a *distribution* of instances, estimated
  by sampling from that distribution.
- **C3 — the criterion that decides it.** Iterated Greedy (Ruiz &
  Stützle, EJOR 177(3), 2007) is the standard competent baseline for
  permutation flow shop and is famously simple; a critical-block tabu
  search in the Nowicki–Smutnicki style is a few hundred lines for job
  shop. These are genuinely strong *and* fully modifiable by the search.
  No other candidate in §3.4 offers both.
- **C4** — distinct from VRP in the way that matters. There is no metric
  space and therefore no geometric candidate lists; the structure is a
  disjunctive graph and the neighbourhood is defined by the **critical
  path**, a global property recomputed after every move.
- **C5/C6** — deterministic, integer-valued, milliseconds. Generators are
  trivially free (Taillard's recipe is integer processing times ~U[1,99]).
- **C7** — the canonical RL scheduling environment; the step-wise
  dispatching formulation gives a natural action space (which operation
  to schedule next) with a dense reward.

**Two honest weaknesses.**

- **Permutation flow shop is close to saturated.** Of Taillard's 120 PFSP
  instances, 92 have known optima and the remaining 28 sit 0.94% from
  their lower bounds; parallel Iterated Greedy reaches 0.25% mean
  deviation from best-known. Vallada, Ruiz and Framinan built the VRF
  benchmark (240 large + 240 small, up to 800×60) *precisely because*
  Taillard lacks "statistical and discriminant power". **Job shop is much
  healthier** — 23 of Taillard's 120 JSSP instances stayed open for
  roughly three decades — so `job-shop` is the primary subproblem and
  `flow-shop` is secondary.
- **Its C2 evidence is thinner than CVRP's or SAT's.** The rank flips are
  real but there is no equivalent of the DIMACS per-instance result
  tables. Watson et al. (INFORMS J. Computing 14(2), 2002) is the
  on-point reference for structured-versus-random flow-shop search-space
  topology, and their generator (job-correlated, machine-correlated and
  mixed-correlated instances with overlap and noise parameters) is
  exactly the right instrument — but the paper's per-algorithm findings
  could not be retrieved and must be verified before being quoted.

**Verdict: accept disjunctive scheduling**, with `job-shop` primary. It
consolidates the `scheduling` and `parallel-scheduling` code already in
the repository into one class with one objective and one verifier, and it
is the only candidate in §3.4 where a competent baseline is both strong
and editable.

### 3.5 Candidates considered and rejected

**Graph partitioning / bisection.** Rejected on two counts. First,
redundancy: nested dissection *is* graph partitioning, so it already sits
inside class 3. Second, and decisively, **the Walshaw archive is a
public, permanently-maintained leaderboard of best-known cuts** (34
graphs × 4 imbalance values × 6 values of k = 816 instances) with
submitted partitions validated and added on improvement — the most
memorization-exposed artifact encountered in this review. Its objective
also has two parts (edge cut *and* a balance constraint) which both have
to be pinned down. The underlying structure is genuine — matching-based
coarsening fails on power-law graphs because *"vertices incident to
high-degree vertices often remain unmatched"*, which is why KaHIP
adopted label-propagation coarsening — but that value is captured inside
class 3.

**Graph coloring.** Good mechanism, thin quantification. The per-family
flips are documented but mostly qualitative (RLF wins on Leighton, flat
and random graphs while a weighted-priority greedy wins on register
allocation, Mycielski, Miles, Book and Game graphs; TensCol is
competitive on geometric R1000.5 yet *"less competitive on some random
graphs"*). Musliu and Schwengerer built a 78-feature selector over 6
metaheuristics, but its accuracy and SBS/VBS numbers could not be
retrieved. Max-clique's evidence is strictly better on the same axis, so
if a graph-structural class is ever added it should be that one.

**Steiner tree.** Attractive verifier and genuine structure, but its
natural deployment stories are network design problems that are, in
practice, routing problems — too close to class 1.

**Join ordering / query optimization.** Genuinely tempting: the
distribution *is* the schema plus the workload, the purest deployment
distribution imaginable, and real optimizers already specialize.
Rejected because the objective depends on a cost model, and building a
trustworthy cost model is a larger project than the class it would
support. C1 fails outright: you would be verifying against your own
model.

---

## 4. Is the VRP baseline actually competent?

Thesis §3 requires that "the general baseline must be a competent one,
not a strawman." That is a claim about this repository's code, so it is
measured here rather than asserted.

Two solvers ship in `solvers/vrp/`:

- `vrp-savings-ls` — Clarke-Wright savings construction in its
  generalized λ/μ form (Yellow's route-shape parameter, Paessens'
  asymmetry term) followed by a variable-neighbourhood descent over four
  neighbourhoods: intra-route 2-opt, Or-opt segment relocation,
  inter-route swap, and 2-opt\* tail exchange. Deterministic.
- `vrp-ils` — a six-point multi-start over the savings parameter grid,
  each descended, then iterated local search with radial
  ruin-and-recreate perturbation, regret-2 repair, and record-to-record
  acceptance, running to the harness's time budget.

Three independent checks were run.

**Exact optimality on tiny instances.** On 6- and 7-customer CVRP
instances, both solvers reach the brute-force optimum over every ordered
partition of the customers, at zero gap, on every seed tried. This is a
correctness result, not a quality one, but it rules out the verifier and
the objective disagreeing with each other.

**Against the repository's own TSP solvers, on the TSP special case.**
`tsp_as_cvrp_state` reduces TSP to CVRP with one vehicle and zero
demands, so the VRP baseline can be scored on identical instances against
the TSP solvers already in the repository — including
`strong-ils-euclidean`, a purpose-built Euclidean TSP iterated local
search with geometric candidate lists.

| n | `vrp-ils` (5 s) | best in-repo TSP solver (5 s) | delta |
|---|---|---|---|
| 50 | 5486.9 | 5486.9 (`strong-ils-euclidean`) | 0.00% |
| 100 | 7611.0 | 7714.6 (`strong-ils-euclidean`) | **−1.34%** |
| 200 | 10690.1 | 10831.1 (`strong-ils-euclidean`) | **−1.30%** |

A general VRP solver matching or beating a specialized TSP solver on TSP
is the evidence that mattered. It is not a strawman.

**Where the gain comes from, on CVRP.** 100 customers, 10-second budget:

| family | savings only | + descent | + ILS |
|---|---|---|---|
| uniform | 9521.4 | 9129.6 (−4.11%) | 8792.5 (−7.66%) |
| clustered | 4687.7 | 4643.1 (−0.95%) | 4431.4 (−5.47%) |
| random-clustered | 7702.4 | 7530.4 (−2.23%) | 7363.7 (−4.40%) |
| barrier | 4842.1 | 4803.0 (−0.81%) | 4598.1 (−5.04%) |

Both stages contribute and neither dominates, which is what a healthy
baseline looks like. A construction-only baseline would have been a
strawman; a baseline whose descent found nothing would have meant the
operators were broken.

**Where it stands against the real state of the art — unmeasured, and
the number to beat is known.** No published best-known values were
available in this environment, so the absolute gap is not established.
The reference points are HGS-CVRP at **0.11%** and FILO at **0.34%**;
LKH-3 sits at 1.00% and OR-Tools at 4.01%. A savings-plus-ILS baseline in
pure Python should be expected somewhere in the low single digits — that
is, better than OR-Tools and well short of HGS. **This must be measured
before any specialization result from this class is reported**, because a
specialization gain is only meaningful relative to where the baseline
actually sits. §6 lists it as the first task.

---

## 5. Two headroom probes, both negative, reported rather than buried

Thesis §7 makes verifying headroom a precondition for spending search
budget. Two candidate specialization axes were probed before this class
was declared ready. **Neither produced verified headroom.** Both probes
cost under fifteen minutes, which is the argument for running them.

### 5.1 The `barrier` family: the intended specialization is wrong

The `barrier` generator was built because thesis §7 asks for
"distributions with known exploitable structure … so recovery can be
scored against ground truth." A synthetic city split by a river with a
small number of bridges has an obvious intended specialization:
partition on the barrier, solve each side, cross only at a bridge.

**It does not hold.** Measured over five seeds at 60 customers, with the
hand-specialist implemented as an exact side-split (solve each bank as
its own CVRP with the shared depot, then concatenate):

| bridges | weak general (`vrp-savings-ls`) | strong general (`vrp-ils`, 5 s) | side-split specialist | headroom vs weak | headroom vs strong |
|---|---|---|---|---|---|
| 3 | 5159.9 | 5054.5 | 5217.8 | **−1.12%** | **−3.23%** |
| 1 | 5295.2 | 5218.6 | 5217.8 | +1.46% | +0.01% |

The general ILS already avoids the barrier without being told about it:
its solutions cross the river about 5 times across roughly 15 routes. The
hard side-split then *costs* more than it saves, because forbidding the
two or three genuinely worthwhile crossings is a worse error than making
them.

Three things follow, and all three are more useful than a positive
result would have been.

1. **This is exactly the precondition failure thesis §6 describes.** For
   this family and this specialist, `general - specialist` is negative.
   Spending campaign budget here would have been wasted, and the check
   that revealed it cost about ten minutes.
2. **Headroom is a property of the pair, not of the distribution.**
   Against the weaker baseline at one bridge there is +1.46%; against the
   stronger one there is nothing. Any reported
   `specialization_recovery` is meaningless without naming which baseline
   sits in the denominator — which is the same trap as treating OR-Tools
   as a strong VRP baseline (§3.1).
3. **The specialist was too crude, and that is informative too.** A hard
   side-split is not the right specialization; "route within a side, and
   when you must cross, cross at the nearest bridge and serve a
   contiguous chunk on the far bank" is. Building *that* and re-measuring
   is the honest next step. Until it beats `vrp-ils`, the `barrier`
   family should not be described as having verified headroom, and this
   document does not so describe it.

The generator stays: it is cheap, it produces genuinely non-Euclidean
metric instances, and it remains a plausible place to construct verified
headroom once the specialist is better.

### 5.2 The route-size axis: real parameter flips, no surviving gain

The published evidence points at average route size as the axis most
likely to carry headroom (§3.1). It was probed with the ladder SPEAR
made standard — default configuration → best **generic** configuration
tuned on pooled training instances → best **distribution-specific**
configuration tuned on that distribution alone — scored on **fresh**
instances from the same distribution, which is the only split thesis §4
allows to confirm a claim.

Three distributions at n=60 (`avg_route_size` 4, 10, 25), 8 training and
8 fresh test instances each, over a 54-point grid of the savings
parameters λ and μ and the candidate-neighbour count k, using the
deterministic `vrp-savings-ls`:

| distribution | best specific config | default | generic | specific |
|---|---|---|---|---|
| short, r=4 | λ=0.6, μ=0.0, k=20 | 1.0000 | 0.9973 | **0.9905** |
| medium, r=10 | λ=1.4, μ=0.6, k=6 | 1.0000 | **0.9876** | 0.9956 |
| long, r=25 | λ=1.2, μ=0.0, k=20 | 1.0000 | 1.0067 | 1.0067 |

(mean per-instance ratio to the default configuration on fresh
instances; lower is better)

**The parameter flip is real and in the predicted direction** — short
routes want a compact-route λ of 0.6, long routes want a radial λ of
1.2–1.4, which is what the Clarke-Wright literature has said since
Yellow. **The gain is not real.** Every effect is under 1%; on the
medium distribution the *distribution-specific* configuration is beaten
on fresh instances by the *generic* one; and on the long distribution
both tuned configurations are worse than the untuned default.

That is thesis §4's second failure mode caught in the act: overfitting
to the sample, not to the distribution. Two causes, both fixable:

1. **The split unit is far too small.** Eight instances cannot resolve a
   sub-1% effect. Thesis §4 already says the split must be large enough
   that a lucky seed cannot carry a result; this is what violating it
   looks like.
2. **The axis is probably the wrong one.** The savings parameters shape
   the *construction*, and the variable-neighbourhood descent then washes
   most of that difference out (§4 shows the descent moving 1–4%, which
   is larger than the entire effect being measured). A specialization
   that only reaches the construction has little left to win.

### 5.3 What both probes mean

Per thesis §9, **no deployment distribution in this repository has
verified headroom, and this change does not add one.** What it adds is
the apparatus to find out cheaply, and two recorded instances of the
apparatus returning "no." The next attempts should target the *search*
rather than the construction — candidate-list structure, move-operator
selection, acceptance schedule, precomputed spatial decomposition — and
should use split sizes an order of magnitude larger than these probes
used.

**Update, 2026-08-29.** Both recommendations in that last sentence were
followed, at scale, in `vrp-headroom-roster.md`: nine hand-specialists that
change the *search* rather than the construction, measured on 48 to 280
validation instances each. The verdict is unchanged and now much better
powered — see that document's §8. Zero of nine distributions clear the
0.25% gate; seven are *resolved* nulls rather than undetected effects; one
(`d03`) is significantly worse than the baseline; and one (`d07`, the
capacity-tightness row) is significantly *better* at +0.124%, which is
resolved at about half the size a usable denominator needs. The diagnosis
recorded there is that every prior the roster plants is expressible in the
distance matrix, and every `vrp-ils` operator is defined in terms of that
matrix, so a hard-coded prior is a lower-resolution copy of what the general
solver already recomputes per instance.

---

## 6. Disposition of the existing problem list

Decided honestly, per thesis §6: a class with no headroom is not a
research target, whatever else it is good for. Nothing is deleted —
"frozen" means kept, tested, and no longer a place to spend search budget.

| Existing | Disposition | Reason |
|---|---|---|
| `tsp:euclidean`, `tsp:clustered`, `tsp:general` | **folded into class 1**, kept as a frozen regression suite | It is the one-vehicle special case. The existing candidate-graph machinery, TSPLIB loader, LKH/Concorde adapters, and the TSPLIB leaderboard are a real asset and stay; they become class 1's reference implementations rather than a separate class. |
| `bin-packing:vector`, `bin-packing:large-items` | **folded into class 1**, frozen | Vector packing is the capacity half of CVRP with the routing removed. Keep as the cheapest end-to-end harness smoke test. `large-items` is exactly solved by matching — zero headroom by theorem. |
| `scheduling:job-shop` | **promoted**, becomes the core of class 4 | §3.4.3. |
| `scheduling:flow-shop-2` | **frozen as a correctness fixture** | Johnson's rule is optimal in `O(n log n)`. `general - specialist = 0` by theorem. It can never be a research target and should stop being listed as one. |
| `parallel-scheduling:general` | **folded into class 4** as `parallel-dag` | Same makespan objective, same verifier shape. |
| `parallel-scheduling:forest` | **frozen** | Hu's level algorithm is optimal on unit-time forests. No headroom. |
| `shortest-path:general`, `:dag` | **frozen as a harness fixture** | Dijkstra is optimal. The only headroom is in data structures and preprocessing, which is a different project with a different measurement apparatus. Its real value is being the trivially-checkable problem that catches harness bugs. |
| `knapsack:0-1`, `:subset-sum` | **frozen as unit-test fixtures** | Dynamic programming is exact at every size the repo uses. No denominator. |
| `knapsack:multidimensional` | **frozen**, revisit only if class 3 lands early | Genuinely NP-hard with real structure, but it is a packing problem and class 1 already covers packing-flavoured structure. |
| `unit-commitment:classic`, `:storage` | **frozen; third candidate for a fifth class** | The distributional story is excellent — a utility's own generator fleet and demand profile is a textbook declared deployment distribution. Frozen for one reason: without a MILP dependency there is no trustworthy reference optimum, so a reported gap is measured from an unknown point. |
| | **Update 2026-09-06: un-frozen as the second class** (H.'s decision, after `reviews/2026-09-06-energy-problem-lineup.md` in the research library). | The blocker was already paid: `scipy.optimize.milp` ships HiGHS. `uc-milp-highs` is the reference (matches the exact DP on every manifest instance), `uc-ils` the competent modifiable baseline, `benchmark/uc_bracket.py` the weak / strong / time-limited-MILP / optimum bracket; pre-registration and results in `docs/prereg-uc-bracket.md`. `:storage` stays a fixture. |
| `vrp` (was declared, unimplemented) | **implemented** | This change. |
| `sat` (declared) | **stays declared; first candidate for a fifth class** | §3.4.1. Re-enter under the SPEAR/SATenstein model — expose a parameterized solver's configuration space as the genome — restricted to satisfiable instances to avoid the proof-checking bill, and scored with PAR-2 discipline rather than raw runtime. |
| `max-clique` (declared) | **stays declared; second candidate for a fifth class** | §3.4.2. It has the best-quantified family flips of any rejected candidate. Blocked only on C3. |
| `coloring`, `steiner`, `partition` (declared) | **withdraw the declaration** | §3.5. Carrying dead roadmap entries makes the matrix look like a plan when it is a wish. |

Net effect: eleven declared problems become four classes plus a ranked
bench of three fifth-class candidates, with seven existing
implementations retained as regression suites or fixtures rather than
discarded.

---

## 7. What each class needs next

**Class 1 (vehicle routing) — implemented; remaining work, in order:**
1. **Measure the absolute gap.** Load CVRPLIB (Uchoa X, Christofides) and
   Solomon / Gehring-Homberger instances with their published bounds and
   record where `vrp-ils` actually sits against the 0.11% / 0.34% / 1.00%
   / 4.01% reference ladder. The instance representation already supports
   what this needs — integer `EUC_2D` rounding and an explicit fleet
   limit. Nothing else in this class means anything until this is done.
2. **Adopt XML100 as the deployment-distribution source.** 10,000
   instances at n=100 across 378 structural cells, all proven optimal:
   train on a cell, test on fresh draws from the same cell, and the
   ground truth is free. This is the cheapest possible route to a first
   real `specialization_recovery` number.
3. **Build a better `barrier` specialist** (§5) or retire the claim, and
   run the same headroom check on the `avg_route_size` axis, which the
   published evidence says is the more promising place to look.
4. Port the trace-contract instrumentation the TSP solvers already have.

**Class 2 (polynomial arithmetic):** decide the measurement protocol
*first* — wall time with min-of-k repeats and a total-badness integral
over a size band, **not** operation counts (§3.2) — then implement the
threshold-dispatch baseline and the deployment families. Target the two
places headroom actually exists: stale or generic shipped defaults, and
specialization beyond threshold-setting.

**Class 3 (sparse reordering):** start with `fill-reducing` only. It is
purely combinatorial, has an exact integer objective computed by symbolic
factorization with no floating point, and needs only SciPy for a first
pass. Baseline against CHOLMOD's actual cascade, not against AMD alone.
Decide up front whether the SuiteSparse `kind` label is a feature or a
leak, and report balanced accuracy. Defer `precondition-solve` until the
reordering pipeline is trusted.

**Class 4 (disjunctive scheduling):** consolidate `scheduling:job-shop`
and `parallel-scheduling:general` behind one state class and one
verifier; make `job-shop` primary because permutation flow shop is close
to saturated; build the critical-block tabu baseline.

**Across all four:** the missing piece is not a fifth class, it is the
hand-specialist. Thesis §9 records that no deployment distribution with
verified headroom has ever been constructed, and §5 above shows the first
attempt at one produced a *negative* denominator. Until a distribution
exists where a human specialist beats a competent general baseline, every
class in this lineup is a well-designed environment with an unmeasured
denominator.

---

## 8. Process worth copying, and evidence still unverified

**PACE 2025** is the best-designed challenge encountered and its
structure transplants directly: 100 public + 100 private instances per
track; a scoring function that pays more for improving already-good
solutions; and — most relevant — a **dedicated verification phase** in
which all solvers are published, participants are invited to break each
other's, and a large generated dataset is used *not for scoring* but to
disqualify incorrect solvers. Its central finding is this project's
thesis in miniature: benchmarks drawn from road networks, SAT reductions
and social graphs were all comfortably solved, while **Watts-Strogatz
graphs — withheld from the public set precisely because they were the
only hard family — accounted for every single unsolved instance in both
exact tracks**. One structural family separated tractable from
intractable across an entire field.

**Claims in this document that are not fully verified**, and must not be
quoted onward without checking:

- **Watson et al. (2002)**, structured versus random PFSP: the framing
  and the generator's parameters are confirmed; the paper's per-algorithm
  findings could not be retrieved (publisher returned 403).
- **Musliu & Schwengerer** graph-coloring selector: 78 features over 6
  solvers confirmed; accuracy and SBS/VBS numbers not retrieved.
- **Multipoint evaluation crossovers**: FLINT and NTL both gate fast
  multipoint evaluation behind a hardcoded `32` with no per-modulus or
  per-machine tuning. No measured crossover curves were found. Treat this
  as a hypothesis for class 2 to measure, not as a cited fact.
- **The reason the SAT Competition random track was discontinued**: it
  ended after 2018; no organizer statement was found. Do not attribute a
  reason.
- **The random 3-SAT phase transition**: verified only as ≈4.26
  (Selman, Mitchell & Levesque 1996). The commonly quoted 4.267 is the
  statistical-physics refinement and was not confirmed against a primary
  source.
- **A self-supervised sparse-reordering preprint** reports AMD as worse
  than the natural ordering, contradicting decades of practice. Its
  experimental design (per-`kind` bucketing, cross-family generalization)
  is worth copying; its numbers are not worth citing.
