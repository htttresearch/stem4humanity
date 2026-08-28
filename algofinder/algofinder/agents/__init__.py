"""Reproducible campaign infrastructure and evaluator-driven program search."""

from .campaign import Campaign, CampaignError
from .candidate_templates import (
    CandidateTemplate,
    TemplateBackend,
    all_templates,
    get_template,
    register_template,
    template_backend,
    templates_for_problem,
    templates_for_scope,
)
from .contracts import AgentSpec, CampaignSpec
from .genome import GenomeDialect, GenomeError, TypedEdit, TypedGenome, get_dialect, register_dialect
from .hir_evolution import EvolutionaryGenomeModel, EvolutionaryHIRModel
from .ledger import CampaignLedger
from .learning.contracts import AgentEpisode, AgentEvaluation, AgentPolicy, AgentTransition, DistributionProfile, LearningRun, ResearchAttempt
from .learning.recorder import EpisodeRecorder
from .ollama_model import OllamaModelConfig, OllamaResearchModel
from .quality_diversity import QualityDiversitySearch
from .research import AIDETreeResearchAgent, QualityDiversityResearchAgent
from .screening import ScreenedResearchAgent, ScreeningConfig, TemplateProposalScreen
from .tsp_hir import HIREdit, TspGenome, TspHIRDialect
from .vrp_hir import VrpEdit, VrpGenome, VrpHIRDialect

__all__ = [
    "AgentEpisode",
    "AgentEvaluation",
    "AgentPolicy",
    "AgentSpec",
    "AgentTransition",
    "AIDETreeResearchAgent",
    "all_templates",
    "Campaign",
    "CampaignError",
    "CampaignLedger",
    "CampaignSpec",
    "CandidateTemplate",
    "DistributionProfile",
    "EpisodeRecorder",
    "EvolutionaryGenomeModel",
    "EvolutionaryHIRModel",
    "GenomeDialect",
    "GenomeError",
    "get_dialect",
    "get_template",
    "HIREdit",
    "LearningRun",
    "OllamaModelConfig",
    "OllamaResearchModel",
    "QualityDiversityResearchAgent",
    "QualityDiversitySearch",
    "register_dialect",
    "register_template",
    "ResearchAttempt",
    "ScreenedResearchAgent",
    "ScreeningConfig",
    "template_backend",
    "TemplateBackend",
    "TemplateProposalScreen",
    "templates_for_problem",
    "templates_for_scope",
    "TspGenome",
    "TspHIRDialect",
    "TypedEdit",
    "TypedGenome",
    "VrpEdit",
    "VrpGenome",
    "VrpHIRDialect",
]
