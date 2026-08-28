# Thesis: distributional specialization, not general algorithm discovery

This document states what AlgoFinder is actually for. It is the premise behind
the campaign, learning, and evaluation layers, and it should be read before
`agent-campaign-infrastructure.md`.

Until now the premise existed only as a single argument value in
`algofinder/agents/learned_policy_comparison.py`:

```python
deployment_intent="learn city/distribution-specific TSP proposal biases
                   without claiming general ETSP superiority"
```

That sentence is the project. Everything below expands it.

## 1. The claim

**AlgoFinder does not try to discover generally better algorithms. It tries to
automatically produce a solver that is better than the general-purpose baseline
on one declared deployment distribution.**

Finding a genuinely better general algorithm — a new move operator, a stronger
bound — is the more valuable outcome and is not the target here. It is
extraordinarily hard, it is where frontier-scale search budgets go, and it is
out of reach at this project's scale. Deliberately choosing not to attempt it
is not a limitation of the design; it is the design.

## 2. Why the restricted target is worth hitting

Real deployments are not general. A delivery company operating in one city
never sees the space of all Euclidean TSP instances. It sees:

- points drawn from that city's street network and building density, not from
  a uniform square;
- a fixed or near-fixed depot;
- a stable instance size band set by vehicle capacity and shift length, not the
  full range from 5 to 10^6;
- recurring customer locations, day over day;
- geographic structure a general solver cannot know about — rivers with three
  bridges, a highway that is cheap along and expensive across, a pedestrian
  core, a port;
- a fixed, known time budget per solve.

That is an enormous restriction of support, and it is skewed further by which
parts of the city actually generate demand. A solver that exploits this
structure is not a worse solver that happens to be overfitted. On the
distribution that will actually be served, it is the better solver.

This is the standard reading of No Free Lunch rather than a departure from it:
if no algorithm dominates across all instances, then every real performance
gain is distributional. Specializing is not one way to gain. It is the only
place gains exist. The automated algorithm configuration literature
(SATzilla, ParamILS, SMAC, irace, and the ASlib ecosystem this repository
already exports to via `algofinder/report/aslib.py`) has been cashing this in
for two decades.

Neural combinatorial optimization reports the same fact with the opposite sign.
Models trained on uniform points at one size degrade sharply off-distribution,
and the field treats that as the central failure. Here it is the intended
behavior. The inversion is the point: we are not trying to build something that
survives distribution shift, we are trying to build something cheap enough that
you re-run it whenever the distribution shifts.

## 3. What counts as a result

A win is: **for a declared deployment distribution D, an automatically produced
solver beats the general baseline on fresh samples from D, by a margin that
survives a holdout and a power analysis.**

One city is enough. One city is a real result.

Explicitly not required:
- superiority on TSPLIB, DIMACS, or any general benchmark;
- superiority on any distribution other than D;
- a novel algorithmic idea, or any idea a human would call new;
- transfer between distributions.

Explicitly still required:
- the win must hold on samples of D never seen during search;
- the general baseline must be a competent one, not a strawman;
- the reported gap must be measured against a trustworthy reference.

## 4. The distinction that decides everything

Two failure modes look identical on a summary table and mean opposite things.

**Overfitting to the distribution is the product.** A solver that exploits
this city's river, this city's density, this city's size band, and is
therefore useless in another city, has done its job.

**Overfitting to the sample is still fatal.** A solver tuned to the particular
seeds drawn during search, which loses its advantage on fresh draws from the
same city, has found nothing. It is memorization wearing the costume of a
result.

The whole evaluation design reduces to keeping these apart. Concretely:

- the primary holdout must be **fresh samples from D** (`test_iid`), and it is
  the only split that can confirm or refute a claim;
- shifted-family and shifted-parameter splits are **diagnostics, not
  failures**. Losing on them is expected and is evidence the specialization is
  real rather than a general improvement in disguise;
- the split unit must be large enough that a lucky seed cannot carry a result.

The existing code already encodes this: `allowed_specialization_axes` names
what the solver is permitted to exploit, `meaning_preserving_transformations`
names what it must remain invariant to, and `diagnostic_transformations` names
the shifts that are measured but not scored.

## 5. Why small models are the subject, not a constraint

The models used here are small and quantized — 9B at the largest. This is
usually stated as an apology. It should be stated as the hypothesis.

Inventing Lin-Kernighan is a task where model capability is the binding
constraint. Specializing an existing heuristic to a distribution is largely a
structured-edit task: adjust a candidate-edge count, re-weight an edge score,
pick a different constructor for clustered inputs, partition on a known
barrier, precompute what the deployment makes reusable. Small models are poor
at the first and plausibly adequate at the second.

So the research question is not "can this model discover an algorithm." It is:

> **How much of the available specialization gain can a small local model
> recover, automatically, without a human in the loop?**

Under that question a 9B model recovering a third of the gain is a genuine,
reportable, useful result. Under a general-discovery framing the same number is
nothing. The framing is what makes the experiment worth running.

## 6. The metric this implies

Raw gap percent against an unknown optimum is unbounded, noise-dominated, and
uninterpretable at these effect sizes. The thesis supplies a better one.

For a deployment distribution D, measure three solvers on fresh samples of D:

- `general` — the untuned general-purpose baseline;
- `specialist` — a competent hand-specialization of that baseline to D, built
  once, by a human, with knowledge of D;
- `found` — whatever the campaign produced.

Then report:

```
specialization_recovery = (general - found) / (general - specialist)
```

- `0` — the search found nothing.
- `1` — the search matched a human specialist.
- `> 1` — the search beat a human specialist.

This is bounded, interpretable, comparable across distributions and across
models, and it fails loudly in the one case that matters: if
`general - specialist` is near zero, then D has no exploitable structure and
no search outcome on it means anything. **Establishing that the denominator is
large is a precondition for spending any budget on the numerator.**

## 7. Consequences for how experiments are designed

- **Verify headroom before searching.** If a human cannot beat the general
  baseline on D, the agent will not either, and the campaign is wasted budget.
  The hand-specialist is a required piece of experimental apparatus, not an
  optional comparison.
- **Replicate over distributions, not only over seeds.** The unit of evidence
  is a distribution. Twenty distributions with a few replicates each is a far
  better-powered design than four replicates on one, and distributions are
  cheap to generate.
- **The claim is about the pipeline, not about any one solver.** The result to
  be reported is "the automated specialization pipeline recovered X of the
  available gain on M of N distributions," which is a statement no single
  campaign can support.
- **Construct distributions with known exploitable structure.** A synthetic
  city with a river and three bridges has a known correct specialization, so
  recovery can be scored against ground truth rather than inferred.
- **The genome must be able to express the win.** A search space that cannot
  represent distribution-specific constants, spatial priors, or precomputed
  structure cannot find them, no matter which model proposes.

## 8. What would falsify the thesis

- Deployment distributions with plausible real-world structure turn out to
  offer negligible headroom over a competent general baseline
  (`general - specialist` is consistently near zero).
- Small models recover essentially none of the available gain across many
  distributions, while a strong model recovers much of it — which would make
  capability, not framing, the binding constraint after all.
- Specialization gains never survive fresh samples of the same distribution,
  across many distributions — indicating the pipeline can only memorize
  samples.

## 9. Status

As of 2026-08-25 none of the above has been tested. The campaign, learning, and
evaluation infrastructure exists and runs end to end. No deployment
distribution with verified headroom has been constructed, no hand-specialist
baseline exists, and therefore no `specialization_recovery` has ever been
measured. Completed comparisons to date measured learned-versus-baseline policy
deltas at effect sizes below the resolution of their own setup.
