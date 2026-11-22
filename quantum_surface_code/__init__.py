"""Quantum Surface Code: Fault-Tolerant Quantum Error Correction Decoder Engine.

Implements 2D rotated surface code lattices, stabilizer syndrome measurement,
Minimum-Weight Perfect Matching (MWPM) Blossom decoders, linear-time Union-Find
cluster peeling decoders, and Monte Carlo threshold scaling simulation.
"""

from quantum_surface_code.decoders.mwpm import MinimumWeightPerfectMatchingDecoder
from quantum_surface_code.decoders.union_find import UnionFindDecoder
from quantum_surface_code.lattice import RotatedSurfaceCodeLattice
from quantum_surface_code.models import (
    CorrectionResult,
    PauliError,
    PauliOp,
    SimulationResult,
    Stabilizer,
    StabilizerType,
    SyndromePattern,
)
from quantum_surface_code.noise import PauliNoiseModel
from quantum_surface_code.simulation import SurfaceCodeMonteCarloSimulator
from quantum_surface_code.syndrome import SyndromeMeasurementEngine

__version__ = "0.1.0"
__all__ = [
    "CorrectionResult",
    "MinimumWeightPerfectMatchingDecoder",
    "PauliError",
    "PauliNoiseModel",
    "PauliOp",
    "RotatedSurfaceCodeLattice",
    "SimulationResult",
    "Stabilizer",
    "StabilizerType",
    "SurfaceCodeMonteCarloSimulator",
    "SyndromeMeasurementEngine",
    "SyndromePattern",
    "UnionFindDecoder",
]
