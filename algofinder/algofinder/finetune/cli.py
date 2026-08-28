"""``python -m algofinder.finetune`` — the offline half of the pipeline.

Every subcommand here reads recorded evidence and writes an artifact.  None of
them starts a model, opens a socket, or trains anything: ``plan`` writes the
launcher that a human runs, and ``register`` takes that run's adapter back in.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from algofinder.agents.learning.contracts import learning_digest
from algofinder.finetune.contracts import CheckpointComparison, CheckpointIdentity, TrainingPlan
from algofinder.finetune.corpus import read_manifest, verify_corpus
from algofinder.finetune.evaluation import finalize_comparison, plan_comparison
from algofinder.finetune.interface import (
    AdapterConfig,
    DecodingConfig,
    OptimizerConfig,
    PeftFineTuner,
    base_checkpoint,
    build_training_plan,
    register_external_checkpoint,
)
from algofinder.finetune.pipeline import build_corpus_from_campaigns, training_census


class CliError(RuntimeError):
    """Raised for a malformed or tampered artifact on the command line."""


def write_record(path: str | Path, mapping: dict[str, Any]) -> str:
    """Write a record with its own content digest beside it."""
    body = {key: value for key, value in mapping.items() if key != "content_digest"}
    digest = learning_digest(body)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps({**body, "content_digest": digest}, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return digest


def read_record(path: str | Path, *, kind: str) -> dict[str, Any]:
    """Read a record and refuse it if its digest does not match its body."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("kind") != kind:
        raise CliError(f"{path} is not a {kind} record")
    recorded = payload.pop("content_digest", None)
    if learning_digest(payload) != recorded:
        raise CliError(f"{path} has been modified since it was written: content digest mismatch")
    payload["content_digest"] = recorded
    return payload


def _checkpoint_from_record(payload: dict[str, Any]) -> CheckpointIdentity:
    identity = CheckpointIdentity(
        checkpoint_id=str(payload["id"]),
        role=payload["role"],
        base_model=str(payload["base_model"]),
        base_model_identity=dict(payload["base_model_identity"]),
        adapter_blob_digest=payload.get("adapter_blob_digest"),
        plan_digest=payload.get("plan_digest"),
        corpus_digest=payload.get("corpus_digest"),
        code_digest=str(payload["code_digest"]),
        training_profile_ids=tuple(payload.get("training_profile_ids", ())),
        training_campaign_ids=tuple(payload.get("training_campaign_ids", ())),
        training_role_census=dict(payload.get("training_role_census", {})),
        metrics=dict(payload.get("metrics", {})),
        created_at=str(payload["created_at"]),
    )
    if identity.digest != payload.get("content_digest"):
        raise CliError("checkpoint record does not round-trip to its recorded digest")
    return identity


def _plan_from_record(payload: dict[str, Any]) -> TrainingPlan:
    return TrainingPlan(
        plan_id=str(payload["id"]),
        method=payload["method"],
        base_model=str(payload["base_model"]),
        base_model_identity=dict(payload["base_model_identity"]),
        corpus_digest=str(payload["corpus_digest"]),
        adapter=dict(payload["adapter"]),
        optimizer=dict(payload["optimizer"]),
        decoding=dict(payload["decoding"]),
        seed=int(payload["seed"]),
        provider=str(payload.get("provider", "peft")),
        notes=tuple(payload.get("notes", ())),
        created_at=str(payload["created_at"]),
    )


def _comparison_from_record(payload: dict[str, Any]) -> CheckpointComparison:
    return CheckpointComparison(
        comparison_id=str(payload["id"]),
        phase=payload["phase"],
        base_checkpoint_id=str(payload["base_checkpoint_id"]),
        tuned_checkpoint_id=str(payload["tuned_checkpoint_id"]),
        base_checkpoint_digest=str(payload["base_checkpoint_digest"]),
        tuned_checkpoint_digest=str(payload["tuned_checkpoint_digest"]),
        profile_ids=tuple(payload["profile_ids"]),
        primary_metric=str(payload["primary_metric"]),
        lower_is_better=bool(payload["lower_is_better"]),
        pairing_unit=str(payload["pairing_unit"]),
        arms=tuple(dict(item) for item in payload["arms"]),
        decision_rule=dict(payload["decision_rule"]),
        integrity=dict(payload["integrity"]),
        outcomes=tuple(dict(item) for item in payload.get("outcomes", ())),
        statistics=dict(payload.get("statistics", {})),
        decision=dict(payload.get("decision", {})),
        created_at=str(payload["created_at"]),
    )


def _emit(payload: Any) -> int:
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="algofinder.finetune", description="offline fine-tuning pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    corpus = sub.add_parser("corpus", help="build a training corpus from campaign evidence")
    corpus.add_argument("--campaigns-root", required=True)
    corpus.add_argument("--campaign", action="append", default=[], required=True)
    corpus.add_argument("--out", required=True)
    corpus.add_argument("--kind", choices=("sft", "preference"), default="sft")
    corpus.add_argument("--registered", action="append", default=[])
    corpus.add_argument("--require-registered", action="store_true")
    corpus.add_argument("--primary-metric", default=None)
    corpus.add_argument("--min-margin", type=float, default=0.0)
    corpus.add_argument("--max-pairs-per-group", type=int, default=4)
    corpus.add_argument("--no-verdict-pairs", action="store_true")
    corpus.add_argument("--no-dedup", action="store_true")
    corpus.add_argument("--allow-empty", action="store_true")

    verify = sub.add_parser("verify", help="recompute a corpus's shard and manifest digests")
    verify.add_argument("--corpus", required=True)

    plan = sub.add_parser("plan", help="freeze a training plan and write a launcher; runs nothing")
    plan.add_argument("--corpus", required=True)
    plan.add_argument("--base-model", required=True)
    plan.add_argument("--base-model-identity", required=True, help="JSON file with the resolved immutable identity")
    plan.add_argument("--method", choices=("sft", "dpo"), default="sft")
    plan.add_argument("--out", required=True)
    plan.add_argument("--rank", type=int, default=64)
    plan.add_argument("--beta", type=float, default=0.4)
    plan.add_argument("--epochs", type=float, default=2.0)
    plan.add_argument("--learning-rate", type=float, default=1e-4)
    plan.add_argument("--seed", type=int, default=75348)

    register = sub.add_parser("register", help="give a completed training run a checkpoint identity")
    register.add_argument("--plan", required=True)
    register.add_argument("--adapter", required=True)
    register.add_argument("--corpus", required=True)
    register.add_argument("--campaigns-root", required=True)
    register.add_argument("--out", required=True)

    base = sub.add_parser("base-checkpoint", help="record the untuned control arm's identity")
    base.add_argument("--base-model", required=True)
    base.add_argument("--base-model-identity", required=True)
    base.add_argument("--out", required=True)

    compare = sub.add_parser("compare-plan", help="preregister a paired base-vs-tuned comparison")
    compare.add_argument("--base-checkpoint", required=True)
    compare.add_argument("--tuned-checkpoint", required=True)
    compare.add_argument("--profile", action="append", default=[], required=True)
    compare.add_argument("--diagnostic-profile", action="append", default=[])
    compare.add_argument("--seed", action="append", type=int, default=[])
    compare.add_argument("--primary-metric", default="mean_gap_percent")
    compare.add_argument("--higher-is-better", action="store_true")
    compare.add_argument("--decoding", default=None, help="JSON file; defaults to DecodingConfig()")
    compare.add_argument("--budget", default=None, help="JSON file describing the per-arm budget")
    compare.add_argument("--out", required=True)

    finalize = sub.add_parser("compare-finalize", help="apply the preregistered rule to measured outcomes")
    finalize.add_argument("--plan", required=True)
    finalize.add_argument("--outcomes", required=True, help="JSON array or JSONL of arm outcomes")
    finalize.add_argument("--specialist-values", default=None, help="JSON object mapping unit_key -> metric")
    finalize.add_argument("--out", required=True)

    args = parser.parse_args(argv)

    if args.command == "corpus":
        result = build_corpus_from_campaigns(
            campaigns_root=args.campaigns_root,
            campaign_ids=args.campaign,
            out_dir=args.out,
            kind=args.kind,
            registered_final_campaign_ids=args.registered,
            require_registered=args.require_registered,
            primary_metric=args.primary_metric,
            deduplicate=not args.no_dedup,
            min_margin=args.min_margin,
            max_pairs_per_group=args.max_pairs_per_group,
            include_verdict_pairs=not args.no_verdict_pairs,
            allow_empty=args.allow_empty,
        )
        census = training_census(result["records"])
        (Path(args.out) / "training-census.json").write_text(
            json.dumps({key: list(value) if isinstance(value, tuple) else value for key, value in census.items()},
                       indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return _emit({
            "corpus_id": result["manifest"].corpus_id,
            "corpus_digest": result["corpus_digest"],
            "evidence_digest": result["manifest"].evidence_digest,
            "examples": result["manifest"].example_count,
            "out_dir": result["out_dir"],
            "collection": result["collection"],
            "selection_counts": result["selection_counts"],
            "warnings": list(result["manifest"].warnings),
            "training_census": {key: list(value) if isinstance(value, tuple) else value for key, value in census.items()},
        })

    if args.command == "verify":
        report = verify_corpus(args.corpus)
        return _emit(report) if report["ok"] else (_emit(report) or 1)

    if args.command == "plan":
        manifest = read_manifest(args.corpus)
        identity = json.loads(Path(args.base_model_identity).read_text(encoding="utf-8"))
        training_plan = build_training_plan(
            method=args.method,
            base_model=args.base_model,
            base_model_identity=identity,
            corpus_digest=str(manifest["content_digest"]),
            adapter=AdapterConfig(r=args.rank, alpha=2 * args.rank),
            optimizer=OptimizerConfig(learning_rate=args.learning_rate, epochs=args.epochs, beta=args.beta),
            decoding=DecodingConfig(),
            seed=args.seed,
        )
        tuner = PeftFineTuner()
        materialized = tuner.materialize(training_plan, corpus_dir=args.corpus, out_dir=args.out)
        return _emit({**materialized, "plan_id": training_plan.plan_id, "note": "nothing was trained; run the launcher yourself"})

    if args.command == "register":
        plan_payload = read_record(Path(args.plan) / "plan.json" if Path(args.plan).is_dir() else args.plan, kind="finetune_plan")
        training_plan = _plan_from_record(plan_payload)
        # The census is what the contamination check later reads, and it is
        # read from --corpus while corpus_digest comes from --plan.  If those
        # are two different corpora the checkpoint ends up claiming the wide
        # corpus's identity while carrying the narrow corpus's census, and
        # `compare-plan` then happily evaluates it on a profile it trained on.
        corpus_manifest = read_manifest(args.corpus)
        if corpus_manifest.get("content_digest") != training_plan.corpus_digest:
            raise CliError(
                "--corpus is not the corpus this plan was built for: "
                f"plan={training_plan.corpus_digest} corpus={corpus_manifest.get('content_digest')}. "
                "Registering across two corpora would give the checkpoint one corpus's "
                "identity and the other's training census, which defeats the contamination check."
            )
        census_path = Path(args.corpus) / "training-census.json"
        if not census_path.exists():
            raise CliError(
                "the corpus has no training-census.json; a checkpoint cannot be registered "
                "without the campaigns and profiles it was trained on"
            )
        census = json.loads(census_path.read_text(encoding="utf-8"))
        artifact = register_external_checkpoint(
            plan=training_plan,
            adapter_dir=args.adapter,
            training_campaign_ids=tuple(census["training_campaign_ids"]),
            training_profile_ids=tuple(census["training_profile_ids"]),
            training_role_census=dict(census["training_role_census"]),
        )
        digest = write_record(args.out, artifact.identity.to_mapping())
        return _emit({"checkpoint_id": artifact.identity.checkpoint_id, "checkpoint_digest": digest, "path": args.out})

    if args.command == "base-checkpoint":
        identity = base_checkpoint(
            base_model=args.base_model,
            base_model_identity=json.loads(Path(args.base_model_identity).read_text(encoding="utf-8")),
        )
        digest = write_record(args.out, identity.to_mapping())
        return _emit({"checkpoint_id": identity.checkpoint_id, "checkpoint_digest": digest, "path": args.out})

    if args.command == "compare-plan":
        base_identity = _checkpoint_from_record(read_record(args.base_checkpoint, kind="finetune_checkpoint"))
        tuned_identity = _checkpoint_from_record(read_record(args.tuned_checkpoint, kind="finetune_checkpoint"))
        decoding = (
            json.loads(Path(args.decoding).read_text(encoding="utf-8"))
            if args.decoding else asdict(DecodingConfig())
        )
        budget = json.loads(Path(args.budget).read_text(encoding="utf-8")) if args.budget else {"pool_size": 1, "max_evaluated": 1}
        comparison = plan_comparison(
            base=base_identity,
            tuned=tuned_identity,
            profile_ids=tuple(args.profile),
            seeds=tuple(args.seed) or (1, 2, 3, 4),
            primary_metric=args.primary_metric,
            lower_is_better=not args.higher_is_better,
            decoding=decoding,
            budget=budget,
            diagnostic_profile_ids=tuple(args.diagnostic_profile),
        )
        digest = write_record(args.out, comparison.to_mapping())
        return _emit({
            "comparison_id": comparison.comparison_id,
            "comparison_digest": digest,
            "arms": len(comparison.arms),
            "path": args.out,
        })

    if args.command == "compare-finalize":
        plan_record = _comparison_from_record(read_record(args.plan, kind="finetune_comparison"))
        raw = Path(args.outcomes).read_text(encoding="utf-8").strip()
        outcomes = (
            json.loads(raw) if raw.startswith("[")
            else [json.loads(line) for line in raw.splitlines() if line.strip()]
        )
        specialists = (
            json.loads(Path(args.specialist_values).read_text(encoding="utf-8"))
            if args.specialist_values else None
        )
        result = finalize_comparison(plan_record, outcomes, specialist_values=specialists)
        digest = write_record(args.out, result.to_mapping())
        return _emit({
            "comparison_id": result.comparison_id,
            "comparison_digest": digest,
            "decision": result.decision,
            "statistics": {
                key: value for key, value in result.statistics.items()
                if key not in ("per_unit", "diagnostic")
            },
            "path": args.out,
        })

    raise CliError(f"unhandled command {args.command!r}")  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["CliError", "main", "read_record", "write_record"]
