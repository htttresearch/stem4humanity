"""Evaluator-selected evolutionary proposal backend for any typed genome lane.

The backend is problem-agnostic: it asks a
:class:`~algofinder.agents.genome.GenomeDialect` for the variation operators and
therefore serves the TSP HIR lane, the VRP HIR lane, or any dialect registered
later without a new branch.  ``EvolutionaryHIRModel`` keeps its name and its
Euclidean-TSP binding so existing campaigns are unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import random
from typing import Any, Iterable

from algofinder.agents.genome import GenomeDialect, TypedGenome
from algofinder.agents.research import (
    AnalysisDraft,
    CandidateProposal,
    ResearchContext,
    SearchDirective,
)
from algofinder.agents.tsp_hir import TSP_HIR_DIALECT


@dataclass
class EvolutionaryGenomeModel:
    """Matched non-LLM variation whose parents come from evaluator fitness.

    Population selection belongs to the shared MAP-Elites/UCB policy. This
    backend is intentionally stateless apart from its seeded proposal stream:
    it mutates the exact selected parent from ``ResearchContext`` and emits the
    component that actually changed. Rejected or inferior candidates therefore
    cannot silently enter a private, unevaluated population.
    """

    seed: int = 75348
    dialect: GenomeDialect = TSP_HIR_DIALECT

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        self._turn = 0

    @property
    def proposal_draws(self) -> int:
        """Proposals emitted so far -- the proposal-side cost of this backend.

        A pooled arm buys coverage by drawing more per evaluation.  That is the
        hypothesis, so it has to be counted and reported as a cost rather than
        inferred from a token bill this backend does not have.
        """
        return self._turn

    @property
    def backend_calls(self) -> int:
        """One RNG draw is one backend call; there is no batching to amortize."""
        return self._turn

    def propose(self, context: ResearchContext, directive: SearchDirective) -> CandidateProposal:
        self._turn += 1
        dialect = self.dialect
        parents = tuple(
            genome
            for parent_id in directive.parent_ids
            if (genome := _context_genome(dialect, context, parent_id)) is not None
        )
        base = parents[0] if parents else dialect.default_genome()
        if directive.operator == "recombine" and len(parents) >= 2:
            child, donor_component = dialect.crossover_one_component(base, parents[1], self._rng)
            mechanism = f"copy evaluator-selected donor component {donor_component} into the first elite"
        elif directive.operator == "tune":
            child, tuned = dialect.tune_one_parameter(base, self._rng)
            mechanism = f"tune evaluator-selected HIR parameter {tuned}"
        elif directive.operator == "distill":
            child, simplified = dialect.distill_one_component(base)
            mechanism = f"distill evaluator-selected HIR component {simplified}"
        else:
            child = dialect.mutate(base, seed=self._rng.randrange(2**31))
            mechanism = "type-safe mutation of the evaluator-selected HIR elite"
        edit = dialect.edit_between(base, child, hypothesis=mechanism)
        return CandidateProposal(
            mechanism=mechanism,
            affected_strata=dialect.strata,
            predicted_tradeoffs="one structural change under the shared fixed HIR compiler and evaluator budget",
            falsification_test="reject when authority-measured public fitness does not improve its archive niche",
            expected_result=dialect.solution_description,
            template_values={"edit_json": edit.to_json()},
            descriptors={
                "algorithm_family": dialect.algorithm_family,
                "runtime_class": dialect.runtime_class,
                "generation_backend": "evolution",
                "hir_operator": edit.operator,
                "hir_target": edit.target,
            },
            confidence=0.5,
        )

    def propose_pool(
        self,
        context: ResearchContext,
        directive: SearchDirective,
        *,
        count: int,
    ) -> tuple[CandidateProposal, ...]:
        """Draw several independent variations of the same evaluator-selected parent.

        The matched control must sample at the same width as the model arm, or a
        screened-pool comparison measures sampling budget rather than the value
        of model guidance.  Duplicates are dropped so the pool width is a count
        of distinct typed edits, exactly as it is on the model side.
        """
        if count < 1:
            raise ValueError("pool count must be positive")
        proposals: list[CandidateProposal] = []
        seen: set[str] = set()
        for _ in range(count * 4):
            if len(proposals) >= count:
                break
            proposal = self.propose(context, directive)
            identity = proposal.template_values.get("edit_json", "")
            if identity in seen:
                continue
            seen.add(identity)
            proposals.append(proposal)
        if len(proposals) < count:
            # Some operators are deterministic given a parent -- ``distill``
            # takes no RNG at all -- so dedup starves them at width one while
            # the model arm still samples at ``count``.  A comparison between
            # arms of different sampling width measures the budget, not the
            # guidance, which is precisely what this method exists to rule out.
            # Variation of the same evaluator-selected parent tops the pool up.
            filler = replace(directive, operator="mutate")
            for _ in range(count * 4):
                if len(proposals) >= count:
                    break
                proposal = self.propose(context, filler)
                identity = proposal.template_values.get("edit_json", "")
                if identity in seen:
                    continue
                seen.add(identity)
                proposals.append(proposal)
        return tuple(proposals)

    def analyze(
        self,
        context: ResearchContext,
        directive: SearchDirective,
        proposal: CandidateProposal,
        feedback: tuple[dict[str, Any], ...],
    ) -> AnalysisDraft:
        del context, directive, proposal
        final = feedback[-1] if feedback else {}
        gate = str(final.get("gate", "missing"))
        metrics = final.get("metric_vector", {})
        return AnalysisDraft(
            observation=f"authority gate={gate}; public metrics={metrics}",
            interpretation="the shared QD policy will retain this genotype only if evaluator fitness warrants it",
            confidence=1.0,
            next_test="mutate or recombine an evaluator-selected archive elite under the same budget",
        )


class EvolutionaryHIRModel(EvolutionaryGenomeModel):
    """The Euclidean-TSP binding of :class:`EvolutionaryGenomeModel`."""


def _candidate_records(context: ResearchContext) -> Iterable[dict[str, Any]]:
    yield from context.candidates
    for lineage in context.selected_lineages:
        yield from lineage


def _context_genome(
    dialect: GenomeDialect, context: ResearchContext, candidate_id: str
) -> TypedGenome | None:
    for candidate in _candidate_records(context):
        if candidate.get("id") != candidate_id:
            continue
        descriptors = candidate.get("descriptors", {})
        state = descriptors.get("template_state", {}) if isinstance(descriptors, dict) else {}
        genome = state.get("genome") if isinstance(state, dict) else None
        if isinstance(genome, dict):
            return dialect.genome_from_mapping(genome)
    return None


__all__ = ["EvolutionaryGenomeModel", "EvolutionaryHIRModel"]
