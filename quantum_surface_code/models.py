"""Data models and representations for quantum surface code decoding."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class PauliOp(int, Enum):
    """Single-qubit Pauli operators."""
    I = 0
    X = 1
    Y = 2
    Z = 3

    def commutes_with(self, other: PauliOp) -> bool:
        """Check if two Pauli operators commute."""
        if self == PauliOp.I or other == PauliOp.I:
            return True
        return self == other

    def multiply(self, other: PauliOp) -> PauliOp:
        """Multiply two Pauli operators (ignoring global phase +/- 1 or +/- i)."""
        if self == PauliOp.I:
            return other
        if other == PauliOp.I:
            return self
        if self == other:
            return PauliOp.I
        # Product of two distinct Pauli ops is the third (up to phase)
        remaining = {PauliOp.X, PauliOp.Y, PauliOp.Z} - {self, other}
        return remaining.pop()


# Alias for backwards compatibility
PauliError = PauliOp



class StabilizerType(str, Enum):
    """Type of stabilizer generator in CSS code."""
    X = "X"
    Z = "Z"


class Stabilizer(BaseModel):
    """Stabilizer generator definition on 2D rotated surface code lattice."""
    id: int
    stab_type: StabilizerType
    qubits: list[int] = Field(description="Indices of data qubits in this stabilizer's support")
    center: tuple[float, float] = Field(description="Continuous coordinate (r, c) on lattice")
    is_boundary: bool = Field(default=False, description="True if weight-2 boundary stabilizer")

    @property
    def weight(self) -> int:
        return len(self.qubits)


class SyndromeDefect(BaseModel):
    """A non-trivial syndrome detection event (-1 eigenvalue)."""
    stabilizer_id: int
    stab_type: StabilizerType
    center: tuple[float, float]
    qubits: list[int]


class SyndromePattern(BaseModel):
    """Full syndrome readout across all stabilizer checks."""
    distance: int
    x_defects: list[int] = Field(default_factory=list, description="IDs of X-stabilizers measuring -1")
    z_defects: list[int] = Field(default_factory=list, description="IDs of Z-stabilizers measuring -1")
    raw_syndrome: dict[int, int] = Field(default_factory=dict, description="Map of stab_id -> binary syndrome (0 or 1)")

    @property
    def total_defects(self) -> int:
        return len(self.x_defects) + len(self.z_defects)

    @property
    def has_defects(self) -> bool:
        return self.total_defects > 0


class CorrectionResult(BaseModel):
    """Result of syndrome decoding returning Pauli recovery operators."""
    x_corrections: list[int] = Field(default_factory=list, description="Qubit indices to apply Pauli X")
    z_corrections: list[int] = Field(default_factory=list, description="Qubit indices to apply Pauli Z")
    decoder_type: str = Field(description="Name of decoder (e.g. MWPM, UnionFind)")
    execution_time_ms: float = Field(default=0.0)
    matched_pairs: list[tuple[int, int]] = Field(default_factory=list, description="Matched stabilizer pairs or boundary")


class SimulationResult(BaseModel):
    """Monte Carlo trial results across physical error rates."""
    distance: int
    physical_error_rate: float
    total_trials: int
    logical_errors: int
    logical_error_rate: float
    elapsed_seconds: float
    decoder_type: str

    @property
    def std_error(self) -> float:
        """Standard error of the Monte Carlo estimator."""
        if self.total_trials == 0:
            return 0.0
        p = self.logical_error_rate
        return (p * (1.0 - p) / self.total_trials) ** 0.5
