# The agentic harness for weak local models

Read after `thesis-distributional-specialization.md` (what counts as a result)
and `agent-campaign-infrastructure.md` (what the trusted boundary is).

The premise this inherits: the models are local and quantized, 9B at the
largest, and per the thesis that is the hypothesis rather than an apology. The
question is **how much of the available specialization gain a small model can
recover**, and the harness is where most of the answer lives. The model will not
get better this quarter. Everything that can still change is in the loop around
it.

Sections 1-3 are the literature and the argument. Section 4 is the choice.
Section 5 is what was built. Sections 6-8 are what was left out, what would
falsify the design, and what could not be validated without a live model.

---

## 1. What the literature says

### 1.1 Is model capability even the binding constraint for *this* task?

This question comes first, because if the answer is yes the rest of the design
is beside the point.

The most direct evidence is **Zhang et al., *Understanding the Importance of
Evolutionary Search in Automated Heuristic Design with LLMs*, PPSN XVIII 2024,
[arXiv:2407.10873](https://arxiv.org/abs/2407.10873)** — nine LLMs × four
automated-heuristic-design problems × five runs at a 10,000-query budget.
Relative distance to best known, aggregated (lower is better):

| DeepSeek-Coder 6.7B | CodeLlama 7B | **StarCoder 15.5B** | DeepSeek-Coder 33B | CodeLlama 34B | GPT-3.5 | Claude 3 Opus | GPT-4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4.24% | 4.32% | **4.21%** | 4.59% | 4.48% | 4.31% | 4.63% | 4.44% |

The whole band is **4.21%-4.63%**, the ordering is **non-monotone in both
parameter count and HumanEval score**, and the best of the nine is
StarCoder-15.5B (HumanEval 33.6) while the worst is Claude 3 Opus (HumanEval
84.9). Their conclusions, verbatim: *"LLMs with more capacity … do not
necessarily lead to better performance on AHD problems"*, and *"a low-capacity
LLM coupled with a simple EPS baseline significantly [outperforms] standalone
LLMs with orders of magnitude more model capacities."*

But the same paper supplies the counterweight, and it is the one that shapes
this design: *"There are significant variances in performance attributable to
the choice of LLM for all EPS methods,"* and EoH is stable across LLMs *"whereas
the (1+1)-EPS's performance varies considerably **due to its greedy nature**."*

Corroboration from an open-weight run at scale: OpenEvolve on AlgoTune across
ten models found **Gemma 3 27B at 1.63× speedup against Gemini Flash 2.5 at
1.64×** at matched 100 iterations, and that **100 → 200 iterations bought +24%
— more than changing model** ([Dria, *Towards Open Evolutionary
Agents*](https://huggingface.co/blog/driaforall/towards-open-evolutionary-agents)).
The variance signature is quantified by **DPO-AAD
([arXiv:2507.10614](https://arxiv.org/abs/2507.10614))**: on Admissible Set with
EoH, base Llama-1B scores 17.02 **±8.88** where Llama-8B scores 8.99 **±0.62**.

**The synthesis that should govern this harness: model size does not set the
ceiling on this task, but model choice sets the variance — and search design
decides how much that variance costs. Greedy loops amplify weak-model noise;
diversity-preserving loops absorb it.** That is a direct argument for keeping
the MAP-Elites/UCB parent selection this repository already has, and against
anything that collapses onto one lineage.

### 1.2 FunSearch: constrain what the model may write, and sample fast

Romera-Paredes et al., *Mathematical discoveries from program search with large
language models*, **Nature 625, 468-475 (2024)**.

- **The model never writes a program.** It writes one function body inside a
  fixed human-written skeleton; harness and outer loop are untouchable. Same
  insight as the typed HIR lane here.
- **They deliberately chose a fast, weaker model:** *"we have chosen to work
  with a fast-inference model (rather than slower-inference, higher-quality)"* —
  Codey on PaLM 2 — because throughput is performance-defining. Results are
  *"not too sensitive to the exact choice of LLM, as long as it has been trained
  on a large enough corpus of code."* About **10^6 samples**, on **15 samplers
  and 150 CPU evaluators**.
- **Best-shot prompting:** prior programs sorted **ascending by score** and
  labelled `v0`, `v1`, … so the best sits immediately before the completion
  point. **k = 2**: *"two functions lead to better results compared to just one,
  with diminishing returns beyond that."*
- **Islands with resets:** every 4 hours the worst half of islands are discarded
  and reseeded from survivors.

### 1.3 AlphaEvolve: evaluation cascades and rich prior-program prompts

Novikov et al., *AlphaEvolve: A coding agent for scientific and algorithmic
discovery*, **[arXiv:2506.13131](https://arxiv.org/abs/2506.13131) (2025)**. Its
controller loop is literally:

    parent_program, inspirations = database.sample()
    prompt   = prompt_sampler.build(parent_program, inspirations)
    diff     = llm.generate(prompt)
    child    = apply_diff(parent_program, diff)
    results  = evaluator.execute(child)
    database.add(child, results)

- **The evaluation cascade**, quoted exactly: *"the user can specify ensembles of
  test cases of increasing difficulty, such that new solutions are evaluated on
  the next stage only if they achieve sufficiently promising results in all
  earlier stages. This helps to prune out less promising solutions more quickly.
  Moreover, new solutions are initially evaluated on a small scale before being
  subjected to the main test cases, to filter out faulty programs early."*
- **Prompt assembly is a first-class component**, including *"rendered
  evaluation results: usually this will include a program, the result of
  executing that program, and the scores assigned by the `evaluate` function."*
- **A deliberate weak/strong ensemble:** *"Gemini 2.0 Flash, with its lower
  latency, enables a higher rate of candidate generation, increasing the number
  of ideas explored per unit of time. Concurrently, Gemini 2.0 Pro … provides
  occasional, higher-quality suggestions."* The pipeline is *"optimized for
  throughput (rather than the speed of any one particular computation), in order
  to maximize the number of ideas that can be proposed and evaluated within a
  specific overall computation budget."*
- The database is *"inspired by a combination of the MAP elites algorithm and
  island-based population models"* — this repository already has the MAP-Elites
  half in `quality_diversity.py`.

AlphaEvolve also does **meta prompt evolution** — the system rewriting its own
prompts. That is exactly the walled-off RSI layer this project excludes during an
active campaign, and it stays excluded.

Two cautions from the follow-up literature. **Fixed-weight ensembling can be
worse than either member**: on AlgoTune, Gemini Flash 2.5 (1.64×) mixed with
Qwen3-Coder (1.41×) scored **1.23×**, attributed to conflicting optimization
strategies thrashing the lineage. And **small models fail at diffs, not at
algorithms**: Gemini Flash Lite scored **0.79× with SEARCH/REPLACE against 1.10×
with full rewrite** — a 39% swing from the *edit format alone* — which
independently matches GigaEvo's report that *"many open-source models struggle to
reliably produce syntactically correct diffs."* **This is a direct
vindication of the typed-HIR lane, which replaces a whole typed component rather
than asking a 9B model to emit a valid diff.**

### 1.4 AIDE: tree search over programs

Jiang et al., *AIDE: AI-Driven Exploration in the Space of Code*
([arXiv:2502.13138](https://arxiv.org/abs/2502.13138)). Tree search over solution
programs, draft/debug/improve operators, greedy-with-debug policy, summarized
execution feedback. **Already implemented here** as `LineageTreeSearch` and
generalized by `QualityDiversitySearch`. This part of the harness is in
reasonable shape and is not where the leverage is.

### 1.5 Reflection works only on external feedback — and barely at all below 10B

Reflexion (Shinn et al., NeurIPS 2023,
[arXiv:2303.11366](https://arxiv.org/abs/2303.11366)) is usually cited as "the
model criticizes itself and improves". Three things are true about it that the
citation usually omits.

- **Its evaluator is never really the model.** ALFWorld uses an environment
  binary signal; HotpotQA uses **exact match against ground truth**; the coding
  results use **self-written unit tests that are executed**. Ablated on the 50
  hardest Rust problems: base 60%, without test generation **52%**, full 68% —
  *without an executable check the agent cannot tell whether it is correct and
  drops below its own baseline.*
- **The open-model result is flatly negative.** starchat-beta (~16B) went
  **26% → 26%** on HumanEval, and the authors conclude: *"the ability to specify
  self-corrections is an emergent quality of stronger, larger models."* There is
  no sub-10B Reflexion result anywhere.
- Even the executable signal is noisy: **16% false-positive rate** on MBPP
  Python, which is why MBPP Python regresses 80.1 → 77.1 under Reflexion.

Self-Refine (Madaan et al., NeurIPS 2023,
[arXiv:2303.17651](https://arxiv.org/abs/2303.17651)) shows the same shape. Its
large gains are all on subjective/stylistic tasks; on **math reasoning — the one
task with a checkable answer — the gain is 0**, which the paper attributes to
the model's *"inability to accurately identify whether there is any error."*
**Vicuna-13B failed outright**, producing assistant chatter instead of critiques.

The counter-literature is unambiguous. Huang et al., ***Large Language Models
Cannot Self-Correct Reasoning Yet*** (ICLR 2024,
[arXiv:2310.01798](https://arxiv.org/abs/2310.01798)): every cell degrades under
intrinsic self-correction, with CommonSenseQA collapsing **75.8 → 41.8** for
GPT-3.5; the entire benefit reported by prior work comes from oracle labels; and
compute-matched, plain self-consistency beats multi-agent debate at every budget
(88.2 vs 83.0 at nine responses). Stechly et al.
([arXiv:2310.12397](https://arxiv.org/abs/2310.12397)) found GPT-4 self-critique
on graph colouring scoring **1-2% against 16% direct and ~40% with a sound
external verifier**, and — the killer detail — *"the minimal information 'try
again' feedback is nearly as effective as the ones with meaningful
backprompts."* The content of the critique does no work.

### 1.6 The precise form of "the model must never score"

The workstream brief says a 9B model is a terrible judge. That is right, but the
literature supports a *narrower* claim than the slogan, and the narrow version is
the one worth writing down.

Evidence for the strong reading:

- **ProcessBench** ([arXiv:2412.06559](https://arxiv.org/abs/2412.06559)):
  prompted **Llama-3.1-8B-Instruct critic scores 5.1 average F1**; the same
  family at **70B scores 52.7**. Roughly 10× from scale alone.
- **Song et al., *Mind the Gap*** (ICLR 2025,
  [arXiv:2412.02674](https://arxiv.org/abs/2412.02674)): the
  generation-verification gap is **non-positive for Llama-2-7B and the 0.5B
  models** and scales monotonically with log pretraining FLOPs; self-improvement
  saturates in **2-3 rounds** with pass@k *declining* — diversity collapse.
- **Brown et al.** ([arXiv:2407.21787](https://arxiv.org/abs/2407.21787)) give
  the single most load-bearing number for this project: on MATH,
  **Llama-3-8B-Instruct covers 95.3% of problems at 10,000 samples and majority
  voting selects only 39.8%.** *An 8B model can produce the right answer
  95% of the time and identify it 40% of the time.* Reward-model selection
  plateaus around a hundred samples too.
- **Luo et al.** ([arXiv:2310.04815](https://arxiv.org/abs/2310.04815)): *"all
  models of medium size or smaller exhibit poor performance, akin to random
  guessing"* on critique benchmarks, and self-critique is harder than critiquing
  others.
- **SCORE** (ACL 2024 Findings,
  [arXiv:2404.17140](https://arxiv.org/abs/2404.17140)) is titled *Small Language
  Models Need Strong Verifiers to Self-Correct Reasoning* and concludes *"the
  self-correction performance is largely bottlenecked by the verifier rather than
  the refiner."* Small models **can** refine given correct feedback; they cannot
  detect which outputs need correcting.

Evidence against an over-broad reading, which should be stated honestly:

- A **trained** 7-9B verifier scoring **another** model's output is excellent:
  Gemma-2-9B GenRM-CoT reaches **92.8%** best-of-N on GSM8K
  ([arXiv:2408.15240](https://arxiv.org/abs/2408.15240)); Qwen2.5-Math-7B-PRM800K
  scores 56.5 on ProcessBench, **above prompted Llama-3.1-70B at 52.7**;
  ArmoRM-Llama3-8B led RewardBench. Cobbe et al.
  ([arXiv:2110.14168](https://arxiv.org/abs/2110.14168)) found a 6B verifier over
  100 samples worth *"approximately a 30x model size increase."*
- The small-model failure is **incompetence, not narcissism**: Panickssery et al.
  ([arXiv:2404.13076](https://arxiv.org/abs/2404.13076)) measured Llama-2-7b-chat
  self-recognition at ~51.4%, i.e. chance, so a 7B shows *less* self-preference
  than GPT-4. Do not argue this case on self-preference grounds.
- No paper isolates 9B for self-scoring. Everything is 7B, 8B or 13B, and
  Gemma-2-9B appears only as a **trained** verifier.

**The claim this design actually relies on:**

> A 9B model must never be the sole, prompted, reference-free scorer of its own
> output, and must never be optimized against its own score. Where a checkable
> measurement exists, use the measurement.

AlgoFinder has a checkable measurement for every candidate. The narrow claim is
sufficient and the strong one is unnecessary.

### 1.7 Generator/verifier asymmetry — and why we hold the good half

- **Brown et al. 2024**: coverage scales log-linearly over **four orders of
  magnitude**. Gemma-2B on CodeContests **0.02% → 7.1%**; DeepSeek-Coder-V2 on
  SWE-bench Lite **15.9% → 56%** at 250 samples, against a 43% single-sample
  SOTA. But *"common methods for picking from a sample collection … plateau
  beyond several hundred samples."* **Coverage is cheap; selection is the
  bottleneck.**
- **Snell et al. 2024** ([arXiv:2408.03314](https://arxiv.org/abs/2408.03314)):
  test-time compute beats a **14× larger model** on easy and intermediate
  problems at low inference-to-pretraining ratio, and loses on the hardest. Also:
  beam search against a learned PRM *degrades* on easy questions — *"signs of
  exploitation of the PRM signal"* — while plain best-of-N does not.
- **Yu, Li & Wang** ([arXiv:2502.00271](https://arxiv.org/abs/2502.00271)), at
  7B: verifier-guided search beats repeated sampling **only at limited sample
  size**; at larger budgets it *underperforms*, because *"imperfect verifiers
  misrank candidates and erroneously prune all valid paths."*
- **Stroebl, Kapoor & Narayanan, *Inference Scaling fLaws***
  ([arXiv:2411.17501](https://arxiv.org/abs/2411.17501)): *"there is no free
  lunch for inference scaling: indefinite accuracy improvement through
  resampling can only be realized if the verifier is perfect."* They fit
  **verifier soundness 0.75** for Llama-3.1-8B on HumanEval+ and derive optimal
  K ≤ 5, sometimes 0 — and **explicitly exempt oracle verifiers**.
- **Weaver** ([arXiv:2506.18203](https://arxiv.org/abs/2506.18203)) prices the
  gap: **8.6-33.6 percentage points** under majority voting (MATH500 oracle
  98.6% vs voting 83.0%). An ensemble of ~33 open reward models recovers 55-79%
  of it. A ground-truth verifier recovers **100%**, by definition.

**This is the load-bearing paragraph. AlgoFinder owns a ground-truth verifier.**
`EvaluationAuthority` runs the real benchmark on real instances and records a
real measured metric. Verifier soundness is 1.0, the false-positive term
vanishes, best-of-N *is* pass@N, and the pessimistic results above are explicitly
out of scope. The sceptics state the exemption themselves. What remains,
unanimously: **sample many, verify hard, never let the model select.** It also
settles the *shape*: with a terminal ground-truth measurement rather than a
per-step learned value, plain best-of-N is the right search, not beam search.

Two caveats survive. A measurement harness that generated code can reach is not
ground truth — this project fails closed without an isolated sandbox, keeps
challenge suite paths out of agent-visible snapshots, and compiles typed genomes
rather than accepting source, so the surface is small by construction. And
pass@N is still a ceiling: if the model never emits a good edit, verification
cannot invent one.

### 1.8 The closest published analogue to this project

**PIE — *Learning Performance-Improving Code Edits*** (Shypula et al., ICLR 2024
Spotlight, [arXiv:2302.07867](https://arxiv.org/abs/2302.07867)) is the same
problem shape: propose a code edit, let **measured execution time** (under gem5,
chosen to avoid hardware noise) plus unit tests be the verifier.

| Model | Best@1 %OPT / speedup | Best@8 %OPT / speedup |
| --- | --- | --- |
| CodeLlama-7B (performance-conditioned) | 25.15% / 2.45× | **56.95% / 4.86×** |
| CodeLlama-13B (performance-conditioned) | 32.00% / 2.95× | 66.56% / 5.65× |
| *human expert reference* | — | *3.66×* |

**One measured sample to eight measured-and-selected samples more than doubles
the success rate at 7B.** That is the best-of-N curve, on this kind of verifier,
at this model size, and it is the most predictive number in this document for
what pooling should buy here.

### 1.9 Skill libraries and accumulated memory

Voyager (Wang et al., [arXiv:2305.16291](https://arxiv.org/abs/2305.16291)) is
the reference: skills are executable programs keyed by the **embedding of a
generated natural-language description**, retrieved top-5, composed into later
programs. Its ablations put the automatic curriculum at **−93%** and
self-verification at **−73%** of discovered items; **the skill-library ablation
is reported qualitatively** — the agent *"exhibits a tendency to plateau in the
later stages"* — so there is no number to quote for it. Substituting GPT-3.5 for
GPT-4 in code generation cost **5.7× fewer unique items**.

The finding that matters most for a weak-model harness comes from the memory
literature, and it is an **asymmetry**:

- **ExpeL** (AAAI 2024, [arXiv:2308.10144](https://arxiv.org/abs/2308.10144)):
  with an identical GPT-3.5 policy at test time, insights extracted by GPT-3.5
  scored **32.0** and insights extracted by GPT-4 scored **39.0** on HotpotQA.
  *The extractor's capability is the bottleneck, not the policy's.* Its retrieval
  ablation is equally sharp: random 42.5, reasoning-similarity 48.5,
  **task-similarity 59.0** — almost all the benefit is in the key.
- **AutoManual** (NeurIPS 2024,
  [arXiv:2405.16247](https://arxiv.org/abs/2405.16247)): GPT-3.5 reading a
  GPT-4-authored structured manual reaches **86.2%** on ALFWorld against 41.9%
  for GPT-3.5 ReAct — and dropping the rule *Type* field alone costs 5.9 points,
  so structure inside the memory item is worth points on its own.
- **Form matters more than volume.** Abstracted items transfer; raw trajectories
  do not. AWM ([arXiv:2409.07429](https://arxiv.org/abs/2409.07429)) gains
  **+16.9** cross-domain on Mind2Web with variable-abstracted workflows where
  Synapse's raw trajectories give **−0.2**.

**Big model writes the memory, small model reads it, and neither scores itself.**
That is the architecture this literature actually supports, and it is the right
shape for a future skill library here — not for this change.

### 1.10 Rejection-sampling and preference fine-tuning

- **STaR** ([arXiv:2203.14465](https://arxiv.org/abs/2203.14465)): keep rationales
  reaching the right answer, fine-tune **from the original pretrained model each
  round**, repeat.
- **RFT** ([arXiv:2308.01825](https://arxiv.org/abs/2308.01825)): sample k paths,
  filter by correctness, **deduplicate by the extracted equation list**. At
  k = 100 a 7B yields only **~5.25 distinct** surviving paths per problem; gains
  are sub-linear in k but log-linear in the number of distinct problems, and
  pooling across several small models (**+13.4** vs +5.8) beats raising k on one.
- **ReST-EM** ([arXiv:2312.06585](https://arxiv.org/abs/2312.06585)): *"Exceeding
  a couple of iterations of ReST-EM leads to diminishing improvement."* **Plan
  2-4 rounds, not 30.** rStar-Math used 4 to take Qwen2.5-Math-7B from 58.8% to
  90.0% on MATH.
- **The most directly applicable result: DPO-AAD**
  ([arXiv:2507.10614](https://arxiv.org/abs/2507.10614)) builds DPO preference
  pairs *from its own FunSearch/EoH search logs* (~60,000 harvested algorithms,
  driven by Llama-3.1-8B-Instruct). On Admissible Set with EoH: base Llama-1B
  17.02 ±8.88 → fine-tuned **8.52 ±0.56**, which **beats base Llama-8B at
  8.99 ±0.62**. LoRA r=64, β=0.4; *"full fine-tuning failed to converge."*
  **The preference corpus is a free byproduct of running the search, and the
  intervention collapses variance by more than an order of magnitude** — which,
  per §1.1, is the actual small-model tax.
- Practical floors: FireAct ([arXiv:2310.05915](https://arxiv.org/abs/2310.05915))
  found a Llama-2-7B *cannot* learn a new agentic output format from 100 or 200
  verified trajectories, with non-trivial ability emerging at **~500**. PIE's
  self-play yield was ~15% of raw generations. QLoRA
  ([arXiv:2305.14314](https://arxiv.org/abs/2305.14314)) makes this comfortable
  on one consumer GPU, at a ~15% relative cost versus full fine-tuning, larger
  on code ([arXiv:2405.09673](https://arxiv.org/abs/2405.09673)).

### 1.11 Compute-optimal sampling from the weaker model

**Bansal et al., *Smaller, Weaker, Yet Better***
([arXiv:2408.16737](https://arxiv.org/abs/2408.16737)). At matched compute, data
from a weak-cheap model beats data from a strong-expensive one: **coverage +6 to
+11%, diversity +86 to +158%**, at a cost of **+2 to +7% false-positive rate**.
Fine-tuning gains run +1.2% to +6.0%, largest for the smallest student.

**The only cost of weak-model data is its false-positive rate — exactly what a
ground-truth verifier eliminates.** This project can take the coverage and
diversity advantage with no false-positive tax, which strictly dominates the
frontier that paper measured. It is the strongest single argument for the
thesis's premise.

### 1.12 Structured decoding: constrain the action, not the thinking

- **Against:** Tam et al., *Let Me Speak Freely?* (EMNLP 2024 Industry,
  [arXiv:2408.02442](https://arxiv.org/abs/2408.02442)) measured Llama-3-8B
  dropping 74.7% → 48.9% on GSM8K under format restriction. **But the paper
  diagnoses its own cause:** *"100% of GPT-3.5 Turbo JSON-mode responses placed
  the 'answer' key before the 'reason' key, resulting in zero-shot direct
  answering instead of zero-shot chain-of-thought."* A **key-ordering artifact**.
  Their own test against a real JSON-Schema API showed only −2.9 points, with
  variance *reduced*.
- **For:** JSONSchemaBench
  ([arXiv:2501.10868](https://arxiv.org/abs/2501.10868)), with a
  `{"reasoning", "answer"}` schema on Llama-3.1-8B-Instruct, found *"constrained
  decoding, regardless of the framework, achieves higher performance than the
  unconstrained setting."* Grammar-constrained decoding
  ([arXiv:2305.13971](https://arxiv.org/abs/2305.13971)) let a constrained
  LLaMA-7B beat an unconstrained 33B on three structured tasks. CRANE
  ([arXiv:2502.09061](https://arxiv.org/abs/2502.09061)) lifted Qwen2.5-7B on
  FOLIO from 36.95 to 42.36 by admitting reasoning inside the grammar.

**Reconciliation: constrain the action, leave the reasoning free, and put the
reasoning field first.** Property order in a structured-output schema is a real
computation, not cosmetics.

One further constraint, on context rather than format: RULER
([arXiv:2404.06654](https://arxiv.org/abs/2404.06654)) puts Llama-3.1-8B's
*effective* context at 32K against a claimed 128K, and NoLiMa
([arXiv:2502.05167](https://arxiv.org/abs/2502.05167)) puts its effective
*non-lexical* context at about **1K tokens**. Short, dense prompts and external
state — which is what `_template_research_evidence` and a 4096-token window
already do here.

### 1.13 Two audits that should keep everyone honest

- **Sim, Renau & Hart, *Beyond the Hype***
  ([arXiv:2501.11411](https://arxiv.org/abs/2501.11411), EvoStar 2025) tested five
  LLM-evolved bin-packing heuristics against five hand-designed ones on **6,064
  instances**. **Best Fit ranked first overall.** FunSearch's Weibull-trained
  heuristic was **worst of all ten on every dataset** — average excess bins
  113.21 against Best Fit's 5.85, roughly 20× — winning one instance in 6,064.
  Their instance-space analysis: *"These LLM heuristics therefore appear to
  generalise within this distribution but not across distributions."*
- **Herrmann & Pallez** ([arXiv:2510.27353](https://arxiv.org/abs/2510.27353), ACM
  TELO 2026) reverse-engineered the celebrated bin-packing heuristics into a
  two-parameter algorithm and concluded their *"apparent novelty stems primarily
  from reparameterizing familiar strategies rather than introducing new
  algorithmic concepts."*

Read those two sentences next to the thesis document. **The criticism levelled at
FunSearch — generalizes within a distribution, not across; reparameterizes rather
than invents — is a precise statement of what AlgoFinder is deliberately trying
to do.** What is a negative result there is the product here. That is worth
saying out loud, because it means this project's success criterion is exactly the
thing that literature has already demonstrated is achievable at small scale.

It also supplies a control worth adopting: ReEvo's **black-box protocol**, which
renames domain-revealing identifiers so the model *"design[s] effective
heuristics for novel and complex problems, rather than merely retrieving code
tailored for prominent COPs from their parameterized knowledge."* Every effect
size in ReEvo's ablation is substantially larger under obfuscation. And ReEvo's
measurement discipline: **benchmark by heuristic evaluations, not LLM queries**,
because evaluation is the scarce resource and *"the performance of different LLM
methods becomes nearly indistinguishable when a large number of heuristic
evaluations are allowed."*

---

## 2. The harness measured against that

| Mechanism | Status in `algofinder/agents/` |
| --- | --- |
| Constrained action space, no diffs | **Strong.** `tsp_hir.py`; the authority compiles the genome. §1.3 says this is the right call for open models specifically. |
| Ground-truth verifier | **Strong.** `EvaluationAuthority`; no agent API sets a score. |
| Diversity-preserving search | **Strong.** `QualityDiversitySearch` (MAP-Elites + UCB) — §1.1's answer to weak-model variance. |
| Short, dense, structured prompt | **Strong.** `_template_research_evidence`; 4096-token window. |
| Prior programs with scores in the prompt | **Partial.** Parent's exact state, six scored exemplars, last four analyses. |
| Grounded failure feedback | **Partial.** `prior_validation_failure` covers only the retry inside one step. |
| Reflection on external feedback | **Present but questionable at 9B.** §1.5. |
| Case memory across campaigns | **Present.** `learning/memory.py` BM25 cases, surfaced as `retrieved_cases`. |
| **Repeated sampling** | **Absent.** One proposal per step. |
| **Verifier-guided selection** | **Absent, and inverted.** |
| **Evaluation cascade** | **Absent.** gate_0, then full gate_1. |

The three bold rows are the gap, and the middle one is worse than absent. In the
formula lane, `_propose_tsp_formula` asked the model for six to eight ranked
expressions and kept **the first valid, novel one in the model's own ranking**,
discarding the rest. The HIR lane asked for exactly one edit.

So before this change the harness:

1. paid for six to eight samples and used one;
2. selected among them with the 9B model's own ranking — the one thing §1.6 says
   a weak model must not be asked to do;
3. spent an entire evaluator step whenever that sample turned out malformed,
   type-invalid, a no-op, or a duplicate of something already measured — all
   detectable **for free**, without running anything, precisely because the
   action space is typed.

## 3. The principles, tested rather than assumed

1. **Constrain the action space.** Confirmed, and more strongly than expected:
   §1.3's diff-versus-rewrite result says small models fail at *edit format*
   before they fail at algorithms. *Amendment:* constrain the action, not the
   prose, and order the schema reasoning-first (§1.12).
2. **Exploit generator/verifier asymmetry.** Confirmed and sharpened. Brown et
   al.'s 95.3%-coverage / 39.8%-selection split at 8B is the number; Stroebl et
   al. exempt oracle verifiers explicitly; PIE shows 25% → 57% from Best@1 to
   Best@8 at 7B on a measurement verifier. *Sharpened:* the claim to rely on is
   the narrow one in §1.6, not the slogan.
3. **Evaluation cascade.** Confirmed (AlphaEvolve). *Sharpening:* it has two
   distinct rungs this codebase conflates. A **static** rung costs nothing and
   belongs in the research layer. A **fidelity** rung costs real seconds and must
   live in the authority. Only the first can be built without touching the
   trusted evaluator.
4. **Context assembly is the bottleneck.** Plausible, partly done, and *not
   first*. A better prompt that still yields one model-self-ranked sample per
   step is dominated by an unchanged prompt yielding six verifier-ranked ones.
5. **A skill library.** Confirmed (Voyager, ExpeL, AutoManual), half-present as
   `learning/memory.py`, and also not first — a library of verified primitives
   needs a *stream* of verified primitives. §1.9 further says the authoring step
   is where capability is needed, which makes it a different workstream.
6. **New, from §1.1:** prefer diversity-preserving selection over greedy, because
   greedy amplifies weak-model variance and variance is the real small-model tax.
   This one was already satisfied and should stay that way.

## 4. The choice

**One research step now draws a pool of typed proposals, discards for free every
proposal that cannot be informative, evaluates the survivors through the
unchanged authority path, and keeps whichever the authority measured best.**

Why this over the alternatives:

- **It is the only candidate that removes an active harm.** The others add
  something missing. This one deletes a mechanism §1.5-1.6 identify as
  destructive: a 9B model picking its own winner.
- **It is nearly free in tokens.** The formula lane already generated the pool
  and discarded it — using all of it costs zero extra model calls. The HIR lane
  gains a pooled schema: one call for n edits instead of n calls. AlphaEvolve's
  throughput argument on a one-GPU budget.
- **It multiplies effective samples per evaluator second.** The static screen
  catches malformed JSON, type-invalid edits, no-ops and behavioral duplicates
  before a worktree exists. Those are the dominant weak-model failure modes and
  were consuming whole steps.
- **It is the enabling piece for everything downstream.** A fidelity cascade
  needs a population to cascade. A skill library needs verified primitives. The
  DPO pass in §1.10 — the highest-value small-model intervention in the whole
  review, and the one that collapses variance — needs **several actions from one
  state with measured outcomes**, which is precisely what a pooled step produces
  and what a one-proposal-per-step loop structurally cannot.
- **It respects both hard constraints.** The screen is pure data manipulation
  over an already-bounded `ResearchContext`; the authority owns every
  measurement; nothing adapts its own configuration during a campaign.

What is *not* claimed: this does not make the model smarter. It stops the loop
discarding the model's good samples and stops it paying full price for the bad
ones. PIE (§1.8) says that is worth roughly a doubling.

## 5. What was built

### 5.1 `algofinder/agents/screening.py`

- **`TemplateProposalScreen`** — a **zero-execution** filter for the two typed
  lanes. For HIR it parses the edit, applies it to the selected parent's exact
  genome via `tsp_hir.apply_edit`, and rejects `malformed_edit`, `type_rejected`,
  `no_op_edit` or `duplicate_behavior`. For the formula lane it validates and
  normalizes the expression and additionally rejects `control_equivalent` —
  expressions that are the distance-ranked control in different syntax, which the
  probe-based normalizer in `learning/normalization.py` sees through. Rejection
  reasons are stable strings so they can be counted across campaigns and used to
  stratify negatives for a later trainer.

  Duplicate detection is **exact**, not heuristic — a dividend of the constrained
  action space, since the HIR compiler is deterministic and two equal canonical
  genomes compile to byte-identical source. This is RFT's dedup-before-training
  discipline (§1.10) applied one stage earlier and without approximation.

- **`draw_pool`** — draws n proposals, preferring one pooled model call, falling
  back to repeated `propose`. One malformed draw never discards its siblings.

- **`ScreenedResearchAgent`** — subclasses `AIDETreeResearchAgent`, keeps its
  parent-selection policy and its evaluator port, and changes only what happens
  between them:

      directive -> pool of n -> static screen (free) -> up to k survivors
                -> authority gate_0 + gate_1 each -> rank by the
                   authority-recorded primary metric -> nominate all passing

  `ScreeningConfig` separates the **sampling width** (`pool_size`) from the
  **cascade width** (`max_evaluated`). Selection uses
  `research.primary_metric_value` against the `Evaluation` records the authority
  wrote, direction from `research.campaign_objective`. Model-emitted order is an
  arbitrary sampling order and is never consulted. This is plain best-of-N over a
  terminal ground-truth measurement — the shape §1.7 says is correct when
  verification is terminal rather than per-step, and the one that does not
  degrade at large budgets.

  When a whole pool is rejected, the concrete verdicts feed the next generation
  round as grounded failure text: Reflexion's mechanism with an external,
  non-negotiable signal instead of self-criticism (§1.5).

### 5.2 Pooled generation in the model adapters

- `OllamaResearchModel.propose_pool` dispatches per lane. The formula lane's
  existing 6-8 expression schema is now returned in full (`_formula_pool`)
  instead of truncated to its first survivor; `_formula_pool(..., limit=1)`
  preserves the old single-proposal path exactly. The HIR lane gains
  `_TSP_HIR_EDIT_POOL_SCHEMA` and a pooled prompt (`_hir_pool`), sharing the
  typed-edit contract with the single-edit prompt through `_hir_rules`. The
  unconstrained full-code lane has no pooled schema and returns one proposal.
- **The pooled HIR item schema declares `hypothesis` first**, before `operator`,
  `target` and `value`, on §1.12's finding that structured-output key order is a
  real computation. The historical single-edit schema keeps its order so pinned
  campaigns do not change behaviour silently.
- `_pool_tokens` scales the completion budget with pool width, capped at half the
  context window, so a truncated response cannot silently bias the pool toward
  whatever was emitted first.
- `EvolutionaryHIRModel.propose_pool` gives the matched **non-LLM control** the
  same sampling width. Without it, a pooled model arm against a single-draw
  evolution arm would measure sampling budget rather than model guidance, and the
  `ablation.py` comparison would be invalid.
- **Model analysis is off** in the screened pilot branch. §1.5's open-model
  Reflexion result (starchat-beta 26% → 26%, and *"an emergent quality of
  stronger, larger models"*) says a 9B narrating its own results is unlikely to
  pay for itself, and a pooled step produces several measured siblings rather
  than one narrative anyway.

### 5.3 The learning-data side effect

Each pooled sibling is recorded as its own attempt through the existing
`EpisodeRecorder`, and a fully screen-rejected pool is recorded with
`rejection_code="static_screen_rejected"`.

Because all siblings in a step are generated from one identical
`ResearchContext`, they share a `state_before_digest`. An offline trainer can
therefore group attempts by that digest and read off **(better, worse) pairs
separated by authority-measured reward** — the exact shape DPO-AAD (§1.10) used
to make a fine-tuned 1B beat a base 8B and to collapse run variance from ±8.88 to
±0.56. This is asserted by a test rather than hoped for. The one-proposal-per-step
loop could produce STaR-style positives but never a preference *pair* from the
same state.

### 5.4 Wiring

`pilot.py` gains `--pool-size` and `--max-evaluated-per-step`, both defaulting to
`1`, so existing runs are unchanged. Any value above 1 selects the screened
agent, requires a typed representation, and switches budget accounting from steps
to **authority evaluations** — which is also ReEvo's measurement discipline
(§1.13): count evaluations, not model calls.

### 5.5 Verification

`tests/test_agents_screening.py` (31 tests) covers every screen rejection reason;
that a rejected pool costs zero evaluator calls and feeds its reasons into the
next round; that the step selects the sibling the **authority** measured best
rather than the one the model emitted first; that pool siblings must be mutually
distinct; that the cascade width caps evaluations per step; that descriptors and
proposal ordinals survive pooling; that each sibling becomes its own recorded
attempt and that siblings share one `state_before` digest with
authority-authored rewards; that rejected pools become negative evidence; that
the pooled non-LLM control composes end-to-end with the real screen; the
reasoning-first schema ordering and the pool token budget; and a structural guard
that `screening.py` imports no execution surface. Full suite: **60 tests,
passing, and passing again with all network syscalls blocked** — no test in this
workstream contacts a model.

## 6. What was deliberately not built

**The fidelity rung of the cascade.** The right shape is AlphaEvolve's: a cheap
public screening stage on a small manifest subset with one seed, then the full
paired public suite for the top-k. It cannot be added from the research layer —
it needs a new `SuiteBinding` stage, a subset manifest under `algofinder/data/`,
and a new method on `EvaluationAuthority`. Worse, stage naming is positional
(`gate_0`/`gate_1`/`gate_2`, parsed by trailing integer, with `gate_1_public` and
`gate_2_validation` hard-coded on the authority), so inserting a rung means
renumbering the trusted evaluator. That is a campaign-boundary change and belongs
to whoever owns the evaluator. Until then `max_evaluated` is the honest cost
control: the static rung is free, every survivor pays full price.

**Context-assembly rework.** Two cheap, specific improvements come next.
(a) `_template_research_evidence` sorts its scored exemplars **best-first**;
FunSearch sorts **ascending** so the best sits nearest the completion point, and
reports **k = 2** as the sweet spot against the current six. A small change with
a published rationale, deferred because it changes prompt content for pinned
campaigns and deserves its own review. (b) A durable per-campaign record of
rejected directions rather than only the immediately preceding failure.

**A skill library.** `learning/memory.py` already stores verified cases with BM25
retrieval. The move is to feed it from the pooled verified stream, not build a
second one — and §1.9 says the *authoring* step is where capability is needed
(ExpeL: 32.0 vs 39.0 with an identical policy), so a skill library here probably
wants a stronger model writing entries that the 9B only reads. That is a
different workstream and a different budget conversation.

**Model ensembling.** AlphaEvolve's Flash/Pro split is attractive, but
`ablation.py` deliberately gates the strong-model arm behind `--strong-model`,
and quietly adding a second model would contaminate the comparison the thesis
depends on. §1.3's AlgoTune result — a fixed-weight two-model ensemble scoring
*below both members* — is a further reason not to do it naively. The cheaper,
non-contaminating variant that RFT supports (§1.10) is pooling across several
*small* models, all "weak-cheap" in Bansal et al.'s sense.

**A DPO/rejection-sampling pass.** §1.10 makes this the highest-value follow-up,
and §5.3 makes the data available, but training a model is a different
workstream. What was done here is to guarantee the data has the right shape.

**Anything resembling self-optimization.** No component reads or writes its own
prompt, threshold or hyperparameter during a campaign. `ScreeningConfig` is fixed
at construction. The RSI layer stays walled off — which is precisely the one
AlphaEvolve mechanism (meta prompt evolution) deliberately not copied.

## 7. What would falsify this design

- **Pooling buys no throughput.** Authority-verified, behaviorally novel
  candidates per unit of evaluator budget do not rise against the single-draw arm
  at matched budget. Instrument: `screen_report` on each step's JSON row —
  `drawn`, `admitted`, `reason_counts`.
- **The model is a competent judge after all.** The authority-best sibling and
  the model's first-emitted sibling agree far more often than chance, meaning
  §1.6 does not bind at this task and the inversion was harmless.
- **The free rung buys nothing.** Screen rejection rates are near zero.
- **Coverage, not selection, is the binding constraint.** Pool width rises but
  the best-of-pool metric does not — the pass@N ceiling of §1.7, which no amount
  of verification can lift. This is the outcome that would point back at model
  capability, and it is the falsifier the thesis names for itself.

Two controls worth adopting before any of these is believed, both from §1.13:
**hold out distributions, not just instances** (Sim et al.'s instance-space
analysis shows LLM-evolved heuristics occupying disjoint regions), and **run a
black-box variant** with domain-revealing identifiers renamed, to separate
genuine search from retrieval of memorized TSP code.

## 8. What could not be validated without a live model

Per the standing constraint, nothing in this workstream invoked an LLM. The test
suite passes with all network syscalls blocked, using a scripted fake
`ResearchModel` and the real non-LLM `EvolutionaryHIRModel`. That leaves the
following genuinely unverified, and they are the first things to check when
models are turned on:

1. **Whether the local model honours the pooled HIR schema at all.** The
   `edits` array with `minItems: 2` has never been sent to Ollama. Watch for
   fewer items than requested, duplicated items, and truncation — `_pool_tokens`
   is a calculated guess at the budget, not a measured one.
2. **The real screen rejection rate and its mix.** Every claim about the static
   rung "catching the dominant failure modes" rests on the literature, not on
   this model. `reason_counts` per step is the measurement; if
   `duplicate_behavior` dominates the model is repetitive, if `type_rejected`
   dominates the prompt needs work, and if `admitted` is already near 100% the
   free rung is buying nothing.
3. **Whether pooled sampling actually widens behavioral coverage.** A 9B asked
   for six edits may emit six near-identical ones. The within-pool distinctness
   filter will report this as `duplicate_behavior`, but the *effective* pool
   width is an empirical unknown.
4. **The agreement rate between the model's emitted order and the authority's
   ranking** — falsifier #2 above. Cheap to compute once real evaluations exist.
5. **Whether the reasoning-first pooled schema helps this model.** §1.12's
   evidence is from Llama-3.1-8B and Qwen-family models on math, not from
   qwen2.5-coder on typed genome edits. Model-family effects in this literature
   exceed scale effects.
6. **Token and wall-clock cost of a pooled call versus n single calls.** The
   "nearly free" claim is arithmetic about call counts; local inference is not
   free in wall clock (§1.1's runs took days on a V100), and a longer completion
   may not amortize as cleanly as expected.
7. **Whether disabling model analysis costs anything.** §1.5 predicts not, at
   this scale, but that is an inference from starchat-beta and Vicuna-13B.
8. **End-to-end pilot behaviour.** `--pool-size > 1` has been exercised only
   against fakes. The authority path, worktree churn from k candidates per step,
   and budget reservation under pooled evaluation are all untested against a real
   campaign.

None of these affects the campaign boundary, which is enforced structurally and
tested independently of any model.
