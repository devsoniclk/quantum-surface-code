"""Pauli noise injection channels for quantum surface code simulation."""

from __future__ import annotations

import math
import numbers

import numpy as np

from quantum_surface_code.models import PauliOp


class PauliNoiseModel:
    """Stochastic Pauli noise channel generator supporting independent, depolarizing,

    and phenomenological measurement error models.
    """

    def __init__(
        self,
        p_x: float = 0.0,
        p_y: float = 0.0,
        p_z: float = 0.0,
        p_meas: float = 0.0,
        seed: int | None = None,
    ) -> None:
        for name, value in (("p_x", p_x), ("p_y", p_y), ("p_z", p_z)):
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        total = p_x + p_y + p_z
        # Rates such as 0.33, 0.56 and 0.11 add up to 1.0000000000000002 in binary
        # floating point, so allow the sum to exceed 1 by rounding error only.
        if total > 1.0 and not math.isclose(total, 1.0, rel_tol=1e-9):
            raise ValueError(f"Sum of Pauli error probabilities must be in [0, 1], got {total}")
        if not (0.0 <= p_meas <= 1.0):
            raise ValueError(f"Measurement error probability must be in [0, 1], got {p_meas}")
        # numpy refuses a negative seed with a message that does not name it.
        if isinstance(seed, numbers.Integral) and seed < 0:
            raise ValueError(f"seed must be an integer >= 0, got {seed}")

        self.p_x = p_x
        self.p_y = p_y
        self.p_z = p_z
        self.p_meas = p_meas
        self.rng = np.random.default_rng(seed)

    @classmethod
    def depolarizing(cls, p: float, p_meas: float = 0.0, seed: int | None = None) -> PauliNoiseModel:
        """Create standard single-parameter depolarizing noise channel where p_x = p_y = p_z = p / 3."""
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"Depolarizing probability p must be in [0, 1], got {p}")
        p_single = p / 3.0
        return cls(p_x=p_single, p_y=p_single, p_z=p_single, p_meas=p_meas, seed=seed)

    def sample_error(self, num_qubits: int) -> dict[int, PauliOp]:
        """Sample a physical Pauli error configuration across data qubits."""
        p_identity = max(0.0, 1.0 - (self.p_x + self.p_y + self.p_z))
        probs = [p_identity, self.p_x, self.p_y, self.p_z]
        samples = self.rng.choice([0, 1, 2, 3], size=num_qubits, p=probs)
        return {q: PauliOp(int(op_val)) for q, op_val in enumerate(samples) if op_val != 0}

    def inject_measurement_noise(self, syndromes: dict[int, int]) -> dict[int, int]:
        """Inject readout measurement errors flipping syndrome bits with probability p_meas."""
        if self.p_meas <= 0.0:
            return dict(syndromes)

        noisy = dict(syndromes)
        for stab_id, val in syndromes.items():
            if self.rng.random() < self.p_meas:
                noisy[stab_id] = 1 - val
        return noisy
