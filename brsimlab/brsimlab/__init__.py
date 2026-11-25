"""BR-SimLab: Federated multi-scale Brazil simulation ecosystem and Agentic ML Lab."""

from brsimlab.lab.env import LabEnvironment
from brsimlab.lab.goals import RG01_SPEC
from brsimlab.lab.ladder import ArtifactBundle
from brsimlab.lab.nexus import RG02_SPEC
from brsimlab.lab.tasks import TaskProposalContract

__version__ = "0.2.0"

__all__ = [
    "ArtifactBundle",
    "LabEnvironment",
    "RG01_SPEC",
    "RG02_SPEC",
    "TaskProposalContract",
    "__version__",
]
