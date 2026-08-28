"""Fine-tune a small local model on this system's own verified history.

The pipeline is four stages, and each one is a separate, inspectable artifact
rather than a step inside a training script:

1. **Eligibility** — :mod:`algofinder.agents.learning.finetune_eligibility`
   decides which campaigns may train weights at all.  Stricter than dataset
   eligibility, because a contaminated table can be rebuilt and a contaminated
   checkpoint cannot.
2. **Corpus** — :mod:`algofinder.finetune.corpus` turns admitted evidence into
   rejection-sampled SFT examples or authority-ranked preference pairs, both
   labelled only by the evaluation authority, and writes them with per-shard
   digests under a manifest that carries the eligibility report.
3. **Training** — :mod:`algofinder.finetune.interface` freezes a LoRA/QLoRA
   plan, materializes the exact provider arguments, and gives the resulting
   adapter a :class:`CheckpointIdentity` that folds base weights, adapter,
   corpus, plan and code into one digest.
4. **Evaluation** — :mod:`algofinder.finetune.evaluation` runs a paired,
   preregistered, contamination-checked comparison of the tuned checkpoint
   against the base one.

Nothing here starts a model, and the training step will not execute without an
explicit opt-in.
"""

from algofinder.finetune.contracts import (
    CheckpointComparison,
    CheckpointIdentity,
    CorpusManifest,
    FORBIDDEN_ROLES,
    TRAINABLE_ROLES,
    TrainingPlan,
)
from algofinder.finetune.corpus import (
    AttemptRecord,
    CorpusError,
    build_preference_pairs,
    build_sft_examples,
    collect_attempts,
    read_examples,
    verify_corpus,
    write_corpus,
)
from algofinder.finetune.evaluation import (
    EvaluationError,
    assert_uncontaminated,
    default_decision_rule,
    finalize_comparison,
    plan_comparison,
)
from algofinder.finetune.interface import (
    AdapterConfig,
    CheckpointArtifact,
    DecodingConfig,
    FineTuneError,
    FineTuner,
    FineTunerUnavailable,
    OptimizerConfig,
    PeftFineTuner,
    StubFineTuner,
    TunedResearchModel,
    base_checkpoint,
    build_training_plan,
    code_digest,
    register_external_checkpoint,
)
from algofinder.finetune.pipeline import build_corpus_from_campaigns, training_census

__all__ = [
    "AdapterConfig",
    "AttemptRecord",
    "CheckpointArtifact",
    "CheckpointComparison",
    "CheckpointIdentity",
    "CorpusError",
    "CorpusManifest",
    "DecodingConfig",
    "EvaluationError",
    "FORBIDDEN_ROLES",
    "FineTuneError",
    "FineTuner",
    "FineTunerUnavailable",
    "OptimizerConfig",
    "PeftFineTuner",
    "StubFineTuner",
    "TRAINABLE_ROLES",
    "TrainingPlan",
    "TunedResearchModel",
    "assert_uncontaminated",
    "base_checkpoint",
    "build_corpus_from_campaigns",
    "build_preference_pairs",
    "build_sft_examples",
    "build_training_plan",
    "code_digest",
    "collect_attempts",
    "default_decision_rule",
    "finalize_comparison",
    "plan_comparison",
    "read_examples",
    "register_external_checkpoint",
    "training_census",
    "verify_corpus",
    "write_corpus",
]
