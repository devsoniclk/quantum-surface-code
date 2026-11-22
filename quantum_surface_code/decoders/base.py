"""Abstract base class for quantum surface code decoders."""

from __future__ import annotations

from abc import ABC, abstractmethod

from quantum_surface_code.lattice import RotatedSurfaceCodeLattice
from quantum_surface_code.models import CorrectionResult, SyndromePattern


class BaseDecoder(ABC):
    """Abstract interface for surface code syndrome decoders."""

    def __init__(self, lattice: RotatedSurfaceCodeLattice) -> None:
        self.lattice = lattice

    @abstractmethod
    def decode(self, syndrome: SyndromePattern) -> CorrectionResult:
        """Decode a syndrome pattern into Pauli recovery operators."""
        raise NotImplementedError
