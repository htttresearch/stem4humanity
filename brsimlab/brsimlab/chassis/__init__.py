"""Core chassis modules: topology, contracts, invariants, world generator, coupling bus."""

from brsimlab.chassis.contracts import (
    CouplingMode,
    InvariantViolation,
    ObservationPacket,
    RegimeConfig,
    SimulationResult,
    SimulatorModule,
    SlotSpec,
    WorldSample,
)
from brsimlab.chassis.topology import BrazilTopology, build_canonical_topology

__all__ = [
    "BrazilTopology",
    "CouplingMode",
    "InvariantViolation",
    "ObservationPacket",
    "RegimeConfig",
    "SimulationResult",
    "SimulatorModule",
    "SlotSpec",
    "WorldSample",
    "build_canonical_topology",
]
