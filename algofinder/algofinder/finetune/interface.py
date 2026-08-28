"""The training interface: LoRA-shaped, provider-neutral, execution-gated.

Three things live here and they are deliberately separate.

**A plan.**  :func:`build_training_plan` produces a fully specified,
serializable :class:`~algofinder.finetune.contracts.TrainingPlan` — adapter
rank, target modules, optimizer, decoding, seed, base-model identity, corpus
digest.  A plan can be written, reviewed, diffed and digested with no GPU, no
provider library and no model present, and its digest is part of checkpoint
identity.  Everything expensive happens after a plan exists.

**A tuner.**  :class:`FineTuner` is the port.  :class:`PeftFineTuner` is the
real adapter and is *gated*: it will not run unless its dependencies are
importable **and** the caller explicitly passed ``allow_execution=True``.  Its
default useful output is :meth:`PeftFineTuner.materialize`, which writes the
exact arguments and a runnable script to disk for a human to launch.
:class:`StubFineTuner` is a deterministic fake that produces a real, digested
checkpoint identity from a real corpus without touching any weights, which is
how the rest of the pipeline is tested end to end.

**A seam.**  :class:`TunedResearchModel` wraps any object satisfying the
existing ``ResearchModel`` protocol (and forwards ``propose_pool`` when it is
present) and attaches a :class:`CheckpointIdentity` to it.  The campaign then
records *which weights* produced each proposal, not merely a model name, so a
corpus built from a tuned model's own output can be told apart from one built
from the base model's.  That distinction is what keeps a second round of
STaR from quietly training on its own previous round's unverified output.

Defaults follow the one published result that matches this setup most closely:
DPO-AAD built preference pairs from its own search logs and reported LoRA
r=64, beta=0.4, and that *full fine-tuning failed to converge*.  QLoRA's 4-bit
base is the default because the deployment target is a local quantized model
on one consumer GPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence, runtime_checkable

from algofinder.agents.contracts import new_id
from algofinder.finetune.contracts import CheckpointIdentity, TrainingPlan
from algofinder.trace.serialize import canonical_dumps


class FineTuneError(RuntimeError):
    """Raised when a training request cannot be honoured as specified."""


class FineTunerUnavailable(FineTuneError):
    """Raised when a provider's dependencies or permissions are absent."""


#: Attention and MLP projections for the Llama/Qwen-family locals this project
#: targets.  Named explicitly rather than resolved by regex so the plan digest
#: changes whenever the trained surface changes.
DEFAULT_TARGET_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
)


@dataclass(frozen=True)
class AdapterConfig:
    """LoRA/QLoRA shape. Rank and alpha are the two numbers worth arguing about."""

    r: int = 64
    alpha: int = 128
    dropout: float = 0.05
    target_modules: tuple[str, ...] = DEFAULT_TARGET_MODULES
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    load_in_4bit: bool = True
    quant_type: str = "nf4"
    double_quant: bool = True
    compute_dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if self.r < 1 or self.alpha < 1:
            raise FineTuneError("LoRA rank and alpha must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise FineTuneError("LoRA dropout must be in [0, 1)")
        if not self.target_modules:
            raise FineTuneError("an adapter that targets no modules trains nothing")
        if self.quant_type not in ("nf4", "fp4") or self.bias not in ("none", "all", "lora_only"):
            raise FineTuneError("invalid quantization or bias setting")

    def to_mapping(self) -> dict[str, Any]:
        return {
            "r": self.r,
            "alpha": self.alpha,
            "dropout": self.dropout,
            "target_modules": list(self.target_modules),
            "bias": self.bias,
            "task_type": self.task_type,
            "load_in_4bit": self.load_in_4bit,
            "quant_type": self.quant_type,
            "double_quant": self.double_quant,
            "compute_dtype": self.compute_dtype,
        }


@dataclass(frozen=True)
class OptimizerConfig:
    """Everything about the optimization that is not the adapter's shape."""

    learning_rate: float = 1e-4
    epochs: float = 2.0
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    max_sequence_tokens: int = 4_096
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    lr_scheduler: str = "cosine"
    max_grad_norm: float = 0.3
    gradient_checkpointing: bool = True
    #: DPO's temperature. DPO-AAD used 0.4, well above the 0.1 default, on
    #: pairs harvested from its own search logs.
    beta: float = 0.4
    loss: str = "sigmoid"

    def __post_init__(self) -> None:
        if self.learning_rate <= 0 or self.epochs <= 0:
            raise FineTuneError("learning rate and epochs must be positive")
        if self.per_device_batch_size < 1 or self.gradient_accumulation_steps < 1:
            raise FineTuneError("batch size and accumulation steps must be positive")
        if self.max_sequence_tokens < 256:
            raise FineTuneError("max_sequence_tokens is too small to hold a proposal prompt")
        if not 0.0 < self.beta <= 1.0:
            raise FineTuneError("DPO beta must be in (0, 1]")

    def to_mapping(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class DecodingConfig:
    """Decode settings frozen with the plan.

    A checkpoint compared at one temperature and deployed at another has not
    been compared.  These travel with the plan so the evaluation harness can
    assert that both arms of a comparison decoded identically.
    """

    temperature: float = 0.7
    top_p: float = 0.95
    seed: int = 0
    context_tokens: int = 4_096
    completion_tokens: int = 1_200
    structured_output: bool = True

    def to_mapping(self) -> dict[str, Any]:
        return dict(self.__dict__)


def require_base_model_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    """Refuse a base-model identity that is only a name.

    ``qwen2.5-coder:7b`` names a tag, not a set of weights; the tag can be
    repointed and every checkpoint identity built on it becomes a lie.
    :func:`algofinder.agents.ollama_model.ollama_model_identity` resolves the
    immutable blob digest and is the intended source, but it makes a network
    call, so this layer takes the resolved identity as an input instead.
    """
    if not isinstance(identity, Mapping) or not identity:
        raise FineTuneError("base model identity is required")
    immutable = ("digest", "sha256", "revision", "commit", "blob_digest")
    if not any(str(identity.get(key, "")).strip() for key in immutable):
        raise FineTuneError(
            "base model identity must carry an immutable reference "
            f"(one of {immutable}); a model name alone does not identify weights"
        )
    return dict(identity)


def code_digest() -> str:
    """Digest of the code that turns evidence into a checkpoint."""
    root = Path(__file__).parent
    names = ("contracts.py", "corpus.py", "interface.py", "evaluation.py")
    payload = {
        name: sha256((root / name).read_bytes()).hexdigest()
        for name in names
        if (root / name).exists()
    }
    eligibility = Path(__file__).parent.parent / "agents" / "learning" / "finetune_eligibility.py"
    if eligibility.exists():
        payload["agents/learning/finetune_eligibility.py"] = sha256(eligibility.read_bytes()).hexdigest()
    return sha256(canonical_dumps(payload).encode("utf-8")).hexdigest()


def build_training_plan(
    *,
    method: str,
    base_model: str,
    base_model_identity: Mapping[str, Any],
    corpus_digest: str,
    adapter: AdapterConfig | None = None,
    optimizer: OptimizerConfig | None = None,
    decoding: DecodingConfig | None = None,
    seed: int = 75348,
    provider: str = "peft",
    notes: Iterable[str] = (),
    plan_id: str | None = None,
) -> TrainingPlan:
    """Freeze a complete training configuration before anything is spent."""
    if method not in ("sft", "dpo"):
        raise FineTuneError("method must be 'sft' or 'dpo'")
    adapter = adapter or AdapterConfig()
    optimizer = optimizer or OptimizerConfig()
    decoding = decoding or DecodingConfig()
    resolved_notes = list(notes)
    if method == "dpo":
        resolved_notes.append(
            "full fine-tuning is not offered: the closest published analogue on "
            "search-log preference pairs reported that it failed to converge while LoRA r=64 did"
        )
    return TrainingPlan(
        plan_id=plan_id or new_id("plan"),
        method=method,  # type: ignore[arg-type]
        base_model=base_model,
        base_model_identity=require_base_model_identity(base_model_identity),
        corpus_digest=corpus_digest,
        adapter=adapter.to_mapping(),
        optimizer=optimizer.to_mapping(),
        decoding=decoding.to_mapping(),
        seed=seed,
        provider=provider,
        notes=tuple(resolved_notes),
    )


@dataclass(frozen=True)
class CheckpointArtifact:
    """A produced checkpoint: where its adapter lives and what it is."""

    identity: CheckpointIdentity
    adapter_dir: Path | None
    training_metrics: dict[str, Any] = field(default_factory=dict)

    def to_mapping(self) -> dict[str, Any]:
        payload = self.identity.to_mapping()
        payload["content_digest"] = self.identity.digest
        payload["adapter_dir"] = str(self.adapter_dir) if self.adapter_dir else None
        payload["training_metrics"] = dict(self.training_metrics)
        return payload


def adapter_directory_digest(path: str | Path) -> str:
    """A stable ``sha256:`` digest over an adapter directory's contents.

    Hashing the tree rather than one file means a PEFT adapter's weights and
    its ``adapter_config.json`` are both covered: swapping either produces a
    different checkpoint identity.
    """
    root = Path(path)
    if not root.is_dir():
        raise FineTuneError(f"adapter directory does not exist: {root}")
    entries = {
        str(item.relative_to(root)).replace("\\", "/"): sha256(item.read_bytes()).hexdigest()
        for item in sorted(root.rglob("*"))
        if item.is_file()
    }
    if not entries:
        raise FineTuneError(f"adapter directory is empty: {root}")
    return "sha256:" + sha256(canonical_dumps(entries).encode("utf-8")).hexdigest()


@runtime_checkable
class FineTuner(Protocol):
    """The provider port. One method that trains, one that says what it is."""

    def describe(self) -> dict[str, Any]: ...

    def train(
        self,
        plan: TrainingPlan,
        *,
        corpus_dir: str | Path,
        out_dir: str | Path,
        training_campaign_ids: tuple[str, ...],
        training_profile_ids: tuple[str, ...],
        training_role_census: Mapping[str, int],
    ) -> CheckpointArtifact: ...


def base_checkpoint(
    *,
    base_model: str,
    base_model_identity: Mapping[str, Any],
    checkpoint_id: str | None = None,
) -> CheckpointIdentity:
    """The untuned arm of every comparison, identified the same way."""
    return CheckpointIdentity(
        checkpoint_id=checkpoint_id or new_id("checkpoint-base"),
        role="base",
        base_model=base_model,
        base_model_identity=require_base_model_identity(base_model_identity),
        adapter_blob_digest=None,
        plan_digest=None,
        corpus_digest=None,
        code_digest=code_digest(),
    )


class PeftFineTuner:
    """The real adapter, which refuses to run unless told twice.

    ``materialize`` writes the exact ``peft``/``trl`` arguments and a runnable
    script beside the corpus.  ``train`` raises unless the dependencies import
    *and* ``allow_execution=True`` was passed at construction.  The gate is not
    ceremony: a training run is the one step in this pipeline that costs real
    money and produces an artifact nothing downstream can audit after the
    fact, so it should never happen as a side effect of building a dataset.
    """

    provider = "peft"

    def __init__(self, *, allow_execution: bool = False) -> None:
        self.allow_execution = allow_execution

    @staticmethod
    def missing_dependencies() -> tuple[str, ...]:
        import importlib.util

        return tuple(
            name for name in ("torch", "transformers", "peft", "trl", "datasets")
            if importlib.util.find_spec(name) is None
        )

    def describe(self) -> dict[str, Any]:
        missing = self.missing_dependencies()
        return {
            "provider": self.provider,
            "allow_execution": self.allow_execution,
            "missing_dependencies": list(missing),
            "available": not missing and self.allow_execution,
        }

    def arguments(self, plan: TrainingPlan, *, corpus_dir: str | Path, out_dir: str | Path) -> dict[str, Any]:
        """The complete provider-specific argument set implied by the plan."""
        adapter = dict(plan.adapter)
        optimizer = dict(plan.optimizer)
        trainer = "DPOTrainer" if plan.method == "dpo" else "SFTTrainer"
        arguments: dict[str, Any] = {
            "trainer": trainer,
            "model_name_or_path": plan.base_model,
            "base_model_identity": dict(plan.base_model_identity),
            "dataset": {
                "path": str(Path(corpus_dir).resolve()),
                "format": "jsonl",
                "files": "examples-*.jsonl",
                "columns": (
                    ["messages", "chosen", "rejected"] if plan.method == "dpo" else ["messages", "completion"]
                ),
            },
            "output_dir": str(Path(out_dir).resolve()),
            "quantization": {
                "load_in_4bit": adapter["load_in_4bit"],
                "bnb_4bit_quant_type": adapter["quant_type"],
                "bnb_4bit_use_double_quant": adapter["double_quant"],
                "bnb_4bit_compute_dtype": adapter["compute_dtype"],
            },
            "lora": {
                "r": adapter["r"],
                "lora_alpha": adapter["alpha"],
                "lora_dropout": adapter["dropout"],
                "target_modules": list(adapter["target_modules"]),
                "bias": adapter["bias"],
                "task_type": adapter["task_type"],
            },
            "training_arguments": {
                "learning_rate": optimizer["learning_rate"],
                "num_train_epochs": optimizer["epochs"],
                "per_device_train_batch_size": optimizer["per_device_batch_size"],
                "gradient_accumulation_steps": optimizer["gradient_accumulation_steps"],
                "warmup_ratio": optimizer["warmup_ratio"],
                "weight_decay": optimizer["weight_decay"],
                "lr_scheduler_type": optimizer["lr_scheduler"],
                "max_grad_norm": optimizer["max_grad_norm"],
                "gradient_checkpointing": optimizer["gradient_checkpointing"],
                "max_length": optimizer["max_sequence_tokens"],
                "seed": plan.seed,
                "report_to": [],
            },
            "plan_digest": plan.digest,
            "corpus_digest": plan.corpus_digest,
        }
        if plan.method == "dpo":
            arguments["training_arguments"]["beta"] = optimizer["beta"]
            arguments["training_arguments"]["loss_type"] = optimizer["loss"]
        return arguments

    def materialize(
        self, plan: TrainingPlan, *, corpus_dir: str | Path, out_dir: str | Path
    ) -> dict[str, Any]:
        """Write the arguments and a launcher; run nothing."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        arguments = self.arguments(plan, corpus_dir=corpus_dir, out_dir=out)
        (out / "plan.json").write_text(
            json.dumps({**plan.to_mapping(), "content_digest": plan.digest}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (out / "training-arguments.json").write_text(
            json.dumps(arguments, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (out / "train.py").write_text(_LAUNCHER, encoding="utf-8")
        return {
            "plan_digest": plan.digest,
            "arguments_path": str(out / "training-arguments.json"),
            "launcher_path": str(out / "train.py"),
            "missing_dependencies": list(self.missing_dependencies()),
            "executed": False,
        }

    def train(
        self,
        plan: TrainingPlan,
        *,
        corpus_dir: str | Path,
        out_dir: str | Path,
        training_campaign_ids: tuple[str, ...],
        training_profile_ids: tuple[str, ...],
        training_role_census: Mapping[str, int],
    ) -> CheckpointArtifact:
        missing = self.missing_dependencies()
        if missing:
            raise FineTunerUnavailable(
                f"training requires {', '.join(missing)}; the plan and launcher were "
                "written by materialize() and can be run where those are installed"
            )
        if not self.allow_execution:
            raise FineTunerUnavailable(
                "PeftFineTuner refuses to train without allow_execution=True; "
                "a training run must be an explicit decision, never a side effect"
            )
        raise FineTunerUnavailable(  # pragma: no cover - unreachable in this repo
            "in-process training is not implemented here on purpose: run the "
            "materialized launcher, then register the resulting adapter with "
            "register_external_checkpoint()"
        )


_LAUNCHER = '''"""Launcher written by algofinder.finetune.interface.PeftFineTuner.materialize.

Reads training-arguments.json beside it. Nothing in AlgoFinder runs this; it
exists so that a training run is a deliberate, reviewable, human-launched act
whose inputs were frozen and digested beforehand.

    python train.py

Afterwards register the adapter so it acquires a checkpoint identity:

    python -m algofinder.finetune register --adapter ./adapter --plan ./plan.json ...
"""

import json
from pathlib import Path

ARGS = json.loads((Path(__file__).parent / "training-arguments.json").read_text())


def main() -> int:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    quant = BitsAndBytesConfig(
        load_in_4bit=ARGS["quantization"]["load_in_4bit"],
        bnb_4bit_quant_type=ARGS["quantization"]["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=ARGS["quantization"]["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=getattr(torch, ARGS["quantization"]["bnb_4bit_compute_dtype"]),
    )
    tokenizer = AutoTokenizer.from_pretrained(ARGS["model_name_or_path"])
    model = AutoModelForCausalLM.from_pretrained(
        ARGS["model_name_or_path"], quantization_config=quant, device_map="auto"
    )
    peft_config = LoraConfig(**ARGS["lora"])
    dataset = load_dataset(
        "json", data_files=str(Path(ARGS["dataset"]["path"]) / ARGS["dataset"]["files"]), split="train"
    )

    if ARGS["trainer"] == "DPOTrainer":
        from trl import DPOConfig, DPOTrainer

        config = DPOConfig(output_dir=ARGS["output_dir"], **ARGS["training_arguments"])
        trainer = DPOTrainer(
            model=model, args=config, train_dataset=dataset,
            processing_class=tokenizer, peft_config=peft_config,
        )
    else:
        from trl import SFTConfig, SFTTrainer

        config = SFTConfig(output_dir=ARGS["output_dir"], **ARGS["training_arguments"])
        trainer = SFTTrainer(
            model=model, args=config, train_dataset=dataset,
            processing_class=tokenizer, peft_config=peft_config,
        )
    trainer.train()
    trainer.save_model(ARGS["output_dir"] + "/adapter")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


class StubFineTuner:
    """A deterministic tuner that produces a real identity and no real weights.

    It writes an adapter directory whose contents are a function of the plan
    and the corpus, so the resulting ``adapter_blob_digest`` changes exactly
    when the inputs change.  That is enough to exercise identity, provenance,
    contamination and comparison end to end without a model.  Every artifact
    it writes is marked ``"stub": true``; nothing downstream treats a stub
    checkpoint as evidence about a model.
    """

    provider = "stub"

    def describe(self) -> dict[str, Any]:
        return {"provider": self.provider, "available": True, "produces_real_weights": False}

    def train(
        self,
        plan: TrainingPlan,
        *,
        corpus_dir: str | Path,
        out_dir: str | Path,
        training_campaign_ids: tuple[str, ...],
        training_profile_ids: tuple[str, ...],
        training_role_census: Mapping[str, int],
    ) -> CheckpointArtifact:
        from algofinder.finetune.corpus import read_manifest

        manifest = read_manifest(corpus_dir)
        if manifest.get("content_digest") != plan.corpus_digest:
            raise FineTuneError(
                "the corpus on disk is not the corpus this plan was built for: "
                f"plan={plan.corpus_digest} corpus={manifest.get('content_digest')}"
            )
        adapter_dir = Path(out_dir) / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps({"stub": True, **plan.adapter}, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (adapter_dir / "adapter_model.stub").write_text(
            canonical_dumps({
                "stub": True,
                "plan_digest": plan.digest,
                "corpus_digest": plan.corpus_digest,
                "example_count": manifest.get("example_count"),
            }) + "\n",
            encoding="utf-8",
        )
        identity = CheckpointIdentity(
            checkpoint_id=new_id("checkpoint-tuned"),
            role="tuned",
            base_model=plan.base_model,
            base_model_identity=dict(plan.base_model_identity),
            adapter_blob_digest=adapter_directory_digest(adapter_dir),
            plan_digest=plan.digest,
            corpus_digest=plan.corpus_digest,
            code_digest=code_digest(),
            training_profile_ids=tuple(sorted(set(training_profile_ids))),
            training_campaign_ids=tuple(sorted(set(training_campaign_ids))),
            training_role_census=dict(training_role_census),
            metrics={"stub": True, "examples": manifest.get("example_count")},
        )
        return CheckpointArtifact(
            identity=identity,
            adapter_dir=adapter_dir,
            training_metrics={"stub": True, "steps": 0},
        )


def register_external_checkpoint(
    *,
    plan: TrainingPlan,
    adapter_dir: str | Path,
    training_campaign_ids: Sequence[str],
    training_profile_ids: Sequence[str],
    training_role_census: Mapping[str, int],
    metrics: Mapping[str, Any] | None = None,
    checkpoint_id: str | None = None,
) -> CheckpointArtifact:
    """Give a human-launched training run a checkpoint identity after the fact.

    This is how the materialized launcher's output rejoins the pipeline: the
    adapter directory is hashed, the plan and corpus digests are carried over
    unchanged, and the training evidence census is recorded so the evaluation
    harness can run its contamination check.
    """
    if not training_campaign_ids:
        raise FineTuneError("a tuned checkpoint must name the campaigns it was trained on")
    identity = CheckpointIdentity(
        checkpoint_id=checkpoint_id or new_id("checkpoint-tuned"),
        role="tuned",
        base_model=plan.base_model,
        base_model_identity=dict(plan.base_model_identity),
        adapter_blob_digest=adapter_directory_digest(adapter_dir),
        plan_digest=plan.digest,
        corpus_digest=plan.corpus_digest,
        code_digest=code_digest(),
        training_profile_ids=tuple(sorted(set(training_profile_ids))),
        training_campaign_ids=tuple(sorted(set(training_campaign_ids))),
        training_role_census=dict(training_role_census),
        metrics=dict(metrics or {}),
    )
    return CheckpointArtifact(identity=identity, adapter_dir=Path(adapter_dir), training_metrics=dict(metrics or {}))


class TunedResearchModel:
    """Attach a checkpoint identity to any ``ResearchModel``.

    The wrapper is intentionally thin.  It does not change a single decision;
    it changes what the campaign *records* about the model that made them, so
    that evidence produced by a tuned checkpoint is distinguishable from
    evidence produced by the base model.  Without that, a second round of
    rejection-sampling silently trains on its own first round.
    """

    def __init__(self, inner: Any, identity: CheckpointIdentity) -> None:
        if not hasattr(inner, "propose"):
            raise FineTuneError("the wrapped object does not satisfy ResearchModel.propose")
        self.inner = inner
        self.checkpoint_identity = identity

    # -- ResearchModel ----------------------------------------------------

    def propose(self, context: Any, directive: Any) -> Any:
        return self.inner.propose(context, directive)

    def analyze(self, context: Any, directive: Any, proposal: Any, feedback: Any) -> Any:
        return self.inner.analyze(context, directive, proposal, feedback)

    # -- PoolingResearchModel, forwarded only when the inner model has it ---

    def propose_pool(self, context: Any, directive: Any, *, count: int) -> Any:
        pool = getattr(self.inner, "propose_pool", None)
        if pool is None:
            return (self.inner.propose(context, directive),)
        return pool(context, directive, count=count)

    # -- provenance surfaces the recorder reads ---------------------------

    @property
    def last_exchange(self) -> Any:
        return getattr(self.inner, "last_exchange", None)

    @property
    def usage(self) -> Any:
        return getattr(self.inner, "usage", [])

    def model_identity(self) -> dict[str, Any]:
        """What the campaign should record as the generating model."""
        inner = getattr(self.inner, "identity", None)
        return {
            "checkpoint_id": self.checkpoint_identity.checkpoint_id,
            "checkpoint_digest": self.checkpoint_identity.digest,
            "checkpoint_role": self.checkpoint_identity.role,
            "base_model": self.checkpoint_identity.base_model,
            "base_model_identity": dict(self.checkpoint_identity.base_model_identity),
            "adapter_blob_digest": self.checkpoint_identity.adapter_blob_digest,
            "inner_identity": dict(inner) if isinstance(inner, Mapping) else None,
        }


__all__ = [
    "AdapterConfig",
    "CheckpointArtifact",
    "DEFAULT_TARGET_MODULES",
    "DecodingConfig",
    "FineTuneError",
    "FineTuner",
    "FineTunerUnavailable",
    "OptimizerConfig",
    "PeftFineTuner",
    "StubFineTuner",
    "TunedResearchModel",
    "adapter_directory_digest",
    "base_checkpoint",
    "build_training_plan",
    "code_digest",
    "register_external_checkpoint",
    "require_base_model_identity",
]
