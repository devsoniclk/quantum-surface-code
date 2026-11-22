"""Stabilizer syndrome measurement and logical error verification."""

from __future__ import annotations

from quantum_surface_code.lattice import RotatedSurfaceCodeLattice
from quantum_surface_code.models import (
    PauliOp,
    Stabilizer,
    StabilizerType,
    SyndromePattern,
)


class SyndromeMeasurementEngine:
    """Calculates syndrome extraction and validates logical state preservation."""

    def __init__(self, lattice: RotatedSurfaceCodeLattice) -> None:
        self.lattice = lattice

    def measure(self, errors: dict[int, PauliOp]) -> SyndromePattern:
        """Measure all X and Z stabilizer checks given a Pauli error configuration.

        - X-stabilizers: Detect Z and Y errors on their data qubits.
        - Z-stabilizers: Detect X and Y errors on their data qubits.
        """
        x_defects: list[int] = []
        z_defects: list[int] = []
        raw_syndrome: dict[int, int] = {}

        for stab in self.lattice.stabilizers.values():
            defect = self._measure_single_stabilizer(stab, errors)
            raw_syndrome[stab.id] = 1 if defect else 0
            if defect:
                if stab.stab_type == StabilizerType.X:
                    x_defects.append(stab.id)
                else:
                    z_defects.append(stab.id)

        return SyndromePattern(
            distance=self.lattice.distance,
            x_defects=sorted(x_defects),
            z_defects=sorted(z_defects),
            raw_syndrome=raw_syndrome,
        )

    def _measure_single_stabilizer(
        self, stab: Stabilizer, errors: dict[int, PauliOp]
    ) -> bool:
        """Check whether Pauli errors flip this stabilizer's eigenvalue (+1 to -1).

        A stabilizer outcome flips if the error anti-commutes with the stabilizer.
        """
        anti_commute_count = 0
        if stab.stab_type == StabilizerType.X:
            # X-check flips for each Z or Y error on its support
            for q in stab.qubits:
                op = errors.get(q, PauliOp.I)
                if op in (PauliOp.Z, PauliOp.Y):
                    anti_commute_count += 1
        else:
            # Z-check flips for each X or Y error on its support
            for q in stab.qubits:
                op = errors.get(q, PauliOp.I)
                if op in (PauliOp.X, PauliOp.Y):
                    anti_commute_count += 1

        return (anti_commute_count % 2) == 1

    def evaluate_logical_error(
        self, physical_errors: dict[int, PauliOp], x_corrections: list[int], z_corrections: list[int]
    ) -> tuple[bool, bool]:
        """Compute the total residual operator R = C * E and determine if a logical error occurred.

        Returns:
            (logical_x_flip, logical_z_flip): True if logical X or Z was flipped.
        """
        # Compose physical errors with corrections
        residual_errors: dict[int, PauliOp] = dict(physical_errors)

        # Apply X-corrections (correcting X errors flips physical X)
        for q in x_corrections:
            curr = residual_errors.get(q, PauliOp.I)
            residual_errors[q] = curr.multiply(PauliOp.X)

        # Apply Z-corrections (correcting Z errors flips physical Z)
        for q in z_corrections:
            curr = residual_errors.get(q, PauliOp.I)
            residual_errors[q] = curr.multiply(PauliOp.Z)

        # Clean identity operators
        residual_errors = {q: op for q, op in residual_errors.items() if op != PauliOp.I}

        # Check Logical X_L flip: Logical X_L is a product of X on row 0.
        # An anti-commuting operation occurs if residual has odd number of Z or Y operators on logical_x_qubits.
        x_flip_count = sum(
            1 for q in self.lattice.logical_x_qubits
            if residual_errors.get(q, PauliOp.I) in (PauliOp.Z, PauliOp.Y)
        )
        logical_x_flip = (x_flip_count % 2) == 1

        # Check Logical Z_L flip: Logical Z_L is a product of Z on col 0.
        # An anti-commuting operation occurs if residual has odd number of X or Y operators on logical_z_qubits.
        z_flip_count = sum(
            1 for q in self.lattice.logical_z_qubits
            if residual_errors.get(q, PauliOp.I) in (PauliOp.X, PauliOp.Y)
        )
        logical_z_flip = (z_flip_count % 2) == 1

        return logical_x_flip, logical_z_flip
