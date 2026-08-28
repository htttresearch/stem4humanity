# Fine-tuning a small local model on this system's own history

Read after `thesis-distributional-specialization.md` (what counts as a result)
and `agentic-harness-design.md` (the literature, and why the data now has the
right shape). This document covers what was built on top of them: the corpus,
the training interface, the checkpoint identity, and the paired evaluation.

Status: implemented and verified end to end against a stub tuner and synthetic
campaign evidence. **No model was invoked and nothing was trained.** Section 6
lists exactly what that leaves unverified.

---

## 1. Why this is the follow-up the harness doc names

`agentic-harness-design.md` §6 lists "a DPO/rejection-sampling pass" as the
highest-value thing it deliberately did not build, and §5.3 explains why it
became possible: pooled proposals put **several authority-scored actions
against one identical context**, so an offline trainer can group attempts by
`state_before_digest` and read off (better, worse) pairs. A
one-proposal-per-step loop could produce STaR-style positives but never a
preference *pair* from the same state.

The literature is in that document and is not re-derived here. Three findings
determine the shape of what follows:

- **§1.10, DPO-AAD** ([arXiv:2507.10614](https://arxiv.org/abs/2507.10614)):
  preference pairs harvested from a search's own logs took a fine-tuned
  Llama-1B to 8.52 ±0.56 on Admissible Set, past base Llama-8B at 8.99 ±0.62 —
  with LoRA r=64, β=0.4, and the note that *full fine-tuning failed to
  converge*. The variance collapse (±8.88 → ±0.56) matters more here than the
  mean, because §1.1 says variance is the actual small-model tax.
- **§1.10, RFT and ReST-EM**: deduplicate before training; plan 2-4 rounds, not
  30; gains are log-linear in the number of *distinct problems*, not in `k`.
  FireAct's floor — a 7B could not learn a new agentic format from 100 or 200
  verified trajectories, with ability emerging near 500 — is the number to hold
  a first corpus against.
- **§1.7 and §1.11**: this project owns a ground-truth verifier, so weak-model
  data's only cost (its false-positive rate) is eliminated. Every label in
  every corpus here comes from `EvaluationAuthority` and nothing else.

## 2. The failure this layer is designed around

A contaminated feature table can be rebuilt. **A checkpoint trained on holdout
evidence cannot be un-trained**, and it silently invalidates every result ever
reported against that holdout, including results produced before anyone
noticed. So the integrity properties are not decoration around the training
code; they are the reason the training code is shaped the way it is.

Four are enforced rather than documented:

| Property | Where it is enforced | What it refuses |
|---|---|---|
| Only training evidence trains weights | `agents/learning/finetune_eligibility.py` | `sealed`, `outer_test`, `outer_validation`, `locked_test`, `holdout`, `shadow`, `dev` — refused by raising, not by filtering |
| Only the authority labels | `CorpusManifest.reward_source`, `AttemptRecord.authority_verified` | any corpus not labelled `evaluation_authority`; any attempt whose reward carries no `gate_results` |
| A checkpoint knows what trained it | `CheckpointIdentity` | a tuned checkpoint that names no training campaigns |
| A checkpoint is not evaluated on what trained it | `evaluation.assert_uncontaminated` | any comparison whose profiles or campaigns intersect the checkpoint's training set |

The chain that makes this checkable runs backwards: a comparison record cites
two checkpoint digests → a tuned checkpoint digest folds in its corpus digest →
a corpus manifest embeds the eligibility report whose digest it cites → the
eligibility report names every campaign, its tier, and the reason for every
refusal. Each link is a SHA-256 over the canonical form of the link below it,
and `verify` recomputes them.

## 3. What was built

### 3.1 Eligibility — `algofinder/agents/learning/finetune_eligibility.py`

`eligibility.py` already answers "may this campaign's evidence enter a dataset";
its tiers are the right primitive and are reused rather than reinvented. This
module layers the stricter question — *may this evidence be baked into
weights* — on top of `assess_campaign`:

- **Tier A or B only.** Tier C is admitted elsewhere for a diagnostic failure
  taxonomy. A taxonomy is read by a human; weights are not.
- **Trainable roles only**, and the forbidden set cannot be enabled by an
  argument. Asking for `holdout` raises, because a caller who asked for it has
  a bug that a filtered result would hide.
- **`supervised_targets` required.** A campaign admitted only for retrieval has
  no authority-measured labels to learn from.
- **Refusals are recorded**, so a thin corpus is visibly thin rather than
  quietly narrow — every refused campaign and its reasons appear in the report
  and again in the corpus manifest's warnings.

`CorpusEligibility.admits_role` is then applied *per episode*, not per
campaign: an admitted campaign can contain an episode carrying an evaluation
role, and it is the episode that decides.

### 3.2 Corpus — `algofinder/finetune/corpus.py`

Evidence is read from the **campaign ledger**, not from the DuckDB trace index
or the trajectory export. Two things are only there: the prompt and response
bytes (content-addressed blobs the `EpisodeRecorder` wrote) and the per-attempt
authority reward vector keyed by `state_before_digest`. `store/traces.py`
indexes ledger records as raw JSON and `store/trajectory.py` exports
trace-derived episodes; neither carries the `(state, prompt, action, measured
reward)` tuple that a preference pair needs. `CampaignLedger.read_path` also
verifies each record's content digest on the way in, which a re-projection
would not.

**Rejection sampling** (`build_sft_examples`) keeps attempts where the
authority passed every requested gate, discards the rest with a counted
reason, and deduplicates on `(prompt_digest, action_digest)`. The dedup is
exact rather than approximate — a dividend of the typed action space, the same
one the static screen exploits.

**Preference pairs** (`build_preference_pairs`) group by
`(campaign_id, state_before_digest, prompt_digest)`. The prompt digest is part
of the key on purpose: siblings drawn from one pooled call share a
byte-identical request, but a screening retry within the same state receives a
prompt containing the previous round's failure text. A pair assembled across
two different prompts is not a preference, it is a confound.

Two pair kinds, both labelled:

- `metric` — both siblings reached the authority and it measured them
  differently. Direction comes from the campaign objective, never from the
  model's emitted order. The margin is real and comparable.
- `verdict` — one sibling passed the authority and another, from the same state
  and prompt, never reached it (static screen or validation rejected it). There
  is no margin, only a verdict, and the record says so. This is the negative
  evidence the harness workstream stopped discarding.

Pairs are taken widest-margin first and capped per group, because the pair
count is quadratic in group size while the information is not.

The manifest carries per-shard SHA-256, a role census, a profile census, the
campaign→tier census, the embedded eligibility report, every exclusion count,
and warnings — including the FireAct floor when the corpus is under ~500
examples, so a pipeline test is never mistaken for a training set.

### 3.3 Training interface — `algofinder/finetune/interface.py`

Three things, deliberately separate.

**A plan.** `build_training_plan` freezes adapter rank and target modules,
optimizer, decoding, seed, base-model identity and corpus digest into a
`TrainingPlan` that can be written, reviewed, diffed and digested with no GPU
and no provider library present. Defaults are DPO-AAD's: LoRA r=64, α=128,
β=0.4, over a 4-bit NF4 base (QLoRA), because the deployment target is a local
quantized model on one consumer GPU. A DPO plan records in its own notes that
full fine-tuning is not offered and why.

`require_base_model_identity` refuses a base model named only by tag.
`qwen2.5-coder:7b` names a tag, not a set of weights; the tag can be repointed
and every checkpoint identity built on it becomes a lie.
`ollama_model_identity()` resolves the immutable blob digest and is the
intended source, but it makes a network call, so this layer takes the resolved
identity as an input.

**A tuner.** `FineTuner` is the port. `PeftFineTuner` is the real adapter and
is gated twice: it refuses unless `torch`/`transformers`/`peft`/`trl`/
`datasets` all import **and** the caller passed `allow_execution=True`. Its
default useful output is `materialize()`, which writes `plan.json`,
`training-arguments.json` and a runnable `train.py` for a human to launch. That
gate is not ceremony — a training run is the one step here that costs real
money and produces an artifact nothing downstream can audit after the fact, so
it must never happen as a side effect of building a dataset.
`register_external_checkpoint()` takes that run's adapter directory back in,
hashes the tree, and issues the checkpoint identity.

**A seam.** `TunedResearchModel` wraps any object satisfying the existing
`ResearchModel` protocol (forwarding `propose_pool` when the inner model has
it) and attaches a `CheckpointIdentity`. It changes no decision; it changes
what the campaign *records* about the model that made them. Without that, a
second round of rejection-sampling silently trains on its own first round's
output, which is exactly the diversity-collapse trap `agentic-harness-design.md`
§1.6 describes.

`CheckpointIdentity.digest` folds base weights, adapter tree, corpus, plan and
code into one value. Two checkpoints agreeing on it were trained on identical
evidence by identical code; two that disagree are not interchangeable, however
similar their file names.

### 3.4 Paired evaluation — `algofinder/finetune/evaluation.py`

Built around the four ways "is it better?" is usually asked dishonestly.

- **Unpaired.** Every unit is a `(distribution profile, seed)` given to *both*
  arms. Finalization refuses any unit missing an arm.
- **Unmatched budget or decoding.** Decoding and budget are frozen in the plan
  as digests carried on every arm; finalization refuses an outcome that changed
  either. A checkpoint compared at one temperature and deployed at another has
  not been compared.
- **Contaminated.** `assert_uncontaminated` runs at planning time against the
  checkpoint's recorded `training_profile_ids` and `training_campaign_ids`.
- **Underpowered, then narrated.** The decision rule — minimum units,
  direction, alpha, win fraction, and cost non-inferiority ratios — is frozen
  before any outcome exists. `default_decision_rule` refuses `min_units < 6`,
  because a two-sided sign test cannot reach p ≤ 0.05 with fewer than six units
  even if every one of them wins; `plan_comparison` refuses a plan that cannot
  reach the minimum.

Statistics are exact and dependency-free: a two-sided sign test over paired
deltas (no distributional assumption, which is right for a handful of units of
an unknown metric, and ties dropped, which is conservative) plus a
deterministic percentile bootstrap for the interval. Same inputs, same
interval, every time.

Two thesis-specific behaviours:

- **Diagnostic profiles are reported, not scored.** Per
  `thesis-distributional-specialization.md` §4, shifted-family and
  shifted-parameter splits are diagnostics; losing on them is expected and is
  evidence the specialization is real. Outcomes on profiles declared diagnostic
  are summarized separately and excluded from the decision, so they can neither
  sink nor rescue it.
- **`specialization_recovery` carries its own precondition.** When per-unit
  hand-specialist values are supplied, the thesis's bounded metric is reported
  per unit — and a unit where base and specialist are level reports `None` with
  the note that it has no exploitable structure and no search outcome on it
  means anything. Establishing the denominator is a precondition, not a
  footnote.

A verdict is `tuned_better` or `not_shown`. `not_shown` is stated in the record
to mean *this comparison did not establish an improvement*, not *the tuned
checkpoint is worse*.

### 3.5 CLI — `python -m algofinder.finetune`

`corpus`, `verify`, `plan`, `register`, `base-checkpoint`, `compare-plan`,
`compare-finalize`. Every subcommand reads recorded evidence and writes a
digested artifact; none starts a model or opens a socket. Records are read back
through `read_record`, which refuses a file whose body no longer matches its
recorded digest.

## 4. Verification

`tests/test_finetune.py` — 54 tests, passing, and passing again with
`socket.connect`, `create_connection` and `getaddrinfo` blocked. The full suite
is 252 tests, passing.

Covered: every forbidden evidence role refused at request time; an open
campaign, a campaign without source provenance, and an unregistered campaign
under `require_registered` all refused with recorded reasons; an
evaluation-role *episode* inside an admitted campaign excluded and counted;
rejection sampling keeping only authority-verified passes; a claimed pass with
no `gate_results` excluded; exact dedup on and off; preference pairs formed
only within one state *and* one prompt; pair direction following the campaign
objective in both directions; verdict pairs; ties and thin margins dropped with
reasons; the per-group cap taking widest margins first; manifest and shard
digests verifying, and both tamper cases detected; the manifest embedding the
eligibility report it cites; an empty corpus raising rather than succeeding
quietly; corpus directories immutable; a plan refusing a tag-only base model; a
DPO plan recording why it offers only LoRA; `PeftFineTuner` refusing to train
and materializing instead; the stub tuner refusing a corpus that is not the
planned one; checkpoint identity binding corpus, plan and code, and refusing to
exist without its training evidence; the wrapper forwarding `propose_pool`,
falling back when the inner model cannot pool, and refusing a non-model;
contamination refused; mismatched base models refused; underpowered plans
refused; every unit run by both arms with alternating order; a clean win, a
coin flip, and a win bought with extra tokens all decided correctly; frozen
fields, unmeasured arms and missing arms all refused at finalization;
diagnostic profiles excluded from the decision; zero-headroom units flagged;
the sign test checked against hand-computed exact values; the full pipeline
from synthetic evidence to a paired verdict; a structural guard that no module
in `algofinder/finetune/` imports `socket`, `urllib`, `subprocess`, `torch`,
`peft`, `trl`, `transformers`, or any AlgoFinder inference or execution
surface; and the CLI end to end.

One test is a drift guard rather than a behaviour test:
`objective_from_campaign` mirrors `research.campaign_objective`, which takes an
`AgentTools` port this layer deliberately does not depend on, and the test
asserts the two agree on five objective shapes.

## 5. What was deliberately not built

- **In-process training.** `PeftFineTuner.train` raises even when its
  dependencies are present and execution is allowed, and says so: run the
  materialized launcher. Embedding a training loop in a library that also
  builds datasets is how a dataset build turns into a GPU spend.
- **A second STaR round.** ReST-EM says plan 2-4 rounds. The machinery for
  round *n+1* is present — `TunedResearchModel` makes round-*n* evidence
  distinguishable by checkpoint digest — but the round loop is not, because it
  cannot be designed honestly before one round has been measured. The one rule
  worth writing down now: STaR fine-tunes **from the original base model each
  round**, not from the previous checkpoint.
- **Reading from `store/trajectory.py`.** The trajectory export is the right
  product for a buyer and the wrong source for this corpus (§3.2). If the
  export later carries `state_before_digest` and the prompt blobs, an adapter
  producing `AttemptRecord`s from it is a small addition.
- **A solver-trajectory corpus.** `trajectory.py` kind `solver` exports
  decision sequences for learning *search guidance*. That is a different
  training target with a different action space and belongs to whoever owns the
  solvers.
- **Any use of a model as a scorer, ranker, or judge**, at any point.
- **Editing `algofinder/agents/` core files.** Everything new is either under
  `algofinder/finetune/` or is a new file beside `agents/learning/eligibility.py`.

## 6. What could not be validated without a live model

Per the standing constraint, nothing here invoked an LLM and nothing was
trained. The tuner under test is a deterministic stub; the campaign evidence is
synthetic. That leaves the following genuinely unverified, and they are the
first things to check when models and a GPU are turned on.

1. **Whether real evidence has enough pooled siblings to form pairs at all.**
   Every preference-pair test constructs siblings that share a state and a
   prompt. The real yield depends on the pool width actually used, on the
   screen's rejection rate, and on how often a step retries within one state —
   and no campaign has yet been run with `--pool-size > 1`. If pooled draws
   collapse to near-identical edits (harness §8.3, still open), the exact dedup
   will report it as duplicates and the pair yield may be near zero.
2. **Whether the corpus reaches the ~500-example floor.** FireAct's number is
   the only empirical anchor for "enough", and it was measured on a Llama-2-7B
   learning a new output format, not on qwen2.5-coder learning typed genome
   edits. The manifest warns below 500; whether that is the right threshold
   here is unknown.
3. **Whether `_chat`'s recorded request blob is the right training prompt.**
   The corpus uses the Ollama chat body's `messages` verbatim. Whether that,
   re-rendered through the tokenizer's chat template, reproduces what the model
   actually conditioned on — including the structured-output `format` schema,
   which is *not* in `messages` — has never been checked against a tokenizer.
   This is the most likely place for a silent mismatch between training and
   inference, and it should be checked first.
4. **Whether the LoRA defaults transfer.** r=64 and β=0.4 come from DPO-AAD on
   Llama-3.1-8B-generated Admissible Set / EoH logs. Nothing here tests them on
   a 7-9B coder model over typed edits.
5. **Whether the adapter directory digest is stable across a real save.** PEFT
   writes `adapter_config.json` and safetensors; whether a re-save of identical
   weights is byte-identical (timestamps, metadata) is untested, and if it is
   not, checkpoint identity will differ between two saves of the same training
   run. The digest is over file contents, so this is checkable in one save.
6. **Every number in a comparison.** The evaluation harness has only ever been
   fed synthetic outcomes. It has never seen an `EvaluationAuthority`
   measurement, and the wiring that would run a campaign arm under a specific
   checkpoint and emit an outcome row does not exist yet — that is a campaign
   change and belongs with whoever owns the evaluator.
7. **Whether the whole exercise pays off.** The thesis's own falsifier applies:
   if coverage rather than selection is the binding constraint, a checkpoint
   trained on verified history will not move the authority-measured metric, and
   the honest report is a `not_shown` verdict on a well-powered comparison.
