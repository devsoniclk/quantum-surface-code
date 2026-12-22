"""Monte Carlo threshold simulator for fault-tolerant surface codes."""

from __future__ import annotations

import numbers
import time

from quantum_surface_code.decoders.base import BaseDecoder
from quantum_surface_code.decoders.mwpm import MinimumWeightPerfectMatchingDecoder
from quantum_surface_code.lattice import RotatedSurfaceCodeLattice
from quantum_surface_code.models import PauliOp, SimulationResult, StabilizerType
from quantum_surface_code.noise import PauliNoiseModel
from quantum_surface_code.syndrome import SyndromeMeasurementEngine


class SurfaceCodeMonteCarloSimulator:
    """Evaluates physical-to-logical error suppression rates and calculates fault-tolerance thresholds."""

    def __init__(
        self,
        distance: int = 3,
        decoder_cls: type[BaseDecoder] = MinimumWeightPerfectMatchingDecoder,
    ) -> None:
        self.distance = distance
        self.lattice = RotatedSurfaceCodeLattice(distance=distance)
        self.engine = SyndromeMeasurementEngine(self.lattice)
        self.decoder_cls = decoder_cls
        self.decoder = decoder_cls(self.lattice)

    def run_simulation(
        self,
        physical_error_rate: float,
        trials: int = 100,
        p_meas: float = 0.0,
        seed: int | None = None,
    ) -> SimulationResult:
        """Execute Monte Carlo trials measuring logical error probability.

        With ``p_meas > 0`` each trial is one noisy syndrome round followed by a
        final perfect round: the noisy round is decoded, the syndrome of what is
        left is then measured without readout errors and decoded too, and only
        then is the logical qubit checked. A readout error alone is therefore
        never counted as a logical failure.
        """
        if isinstance(trials, bool) or not isinstance(trials, numbers.Integral):
            raise TypeError(
                f"Trials must be a positive integer, got {trials!r} of type {type(trials).__name__}"
            )
        trials = int(trials)
        if trials <= 0:
            raise ValueError(f"Trials must be positive, got {trials}")
        if not (0.0 <= physical_error_rate <= 1.0):
            raise ValueError(f"Physical error rate must be in [0, 1], got {physical_error_rate}")

        noise_model = PauliNoiseModel.depolarizing(p=physical_error_rate, p_meas=p_meas, seed=seed)
        logical_errors = 0
        start_time = time.perf_counter()

        for _ in range(trials):
            # Sample physical Pauli error
            errors = noise_model.sample_error(self.lattice.num_data_qubits)

            # Measure syndrome
            syndrome = self.engine.measure(errors)

            if p_meas > 0.0:
                noisy_raw = noise_model.inject_measurement_noise(syndrome.raw_syndrome)
                # Rebuild defect lists from every noisy bit, so a readout error can
                # add a false defect as well as hide a real one.
                stabilizers = self.lattice.stabilizers
                syndrome.x_defects = sorted(
                    s_id for s_id, bit in noisy_raw.items()
                    if bit == 1 and stabilizers[s_id].stab_type == StabilizerType.X
                )
                syndrome.z_defects = sorted(
                    s_id for s_id, bit in noisy_raw.items()
                    if bit == 1 and stabilizers[s_id].stab_type == StabilizerType.Z
                )
                syndrome.raw_syndrome = noisy_raw

            # Decode syndrome defects
            correction = self.decoder.decode(syndrome)
            x_corrections = set(correction.x_corrections)
            z_corrections = set(correction.z_corrections)

            if p_meas > 0.0:
                # A correction built from a noisy readout can leave the code space,
                # and then the logical operators cannot tell a logical error from
                # a stray readout flip. Close the trial with one perfect round, as
                # phenomenological simulations do, and decode what remains.
                final = self.engine.measure(
                    self._residual(errors, x_corrections, z_corrections)
                )
                final_correction = self.decoder.decode(final)
                x_corrections ^= set(final_correction.x_corrections)
                z_corrections ^= set(final_correction.z_corrections)

            # Evaluate whether residual error flips logical qubit
            x_flip, z_flip = self.engine.evaluate_logical_error(
                errors, sorted(x_corrections), sorted(z_corrections)
            )

            if x_flip or z_flip:
                logical_errors += 1

        elapsed = time.perf_counter() - start_time
        logical_rate = logical_errors / trials

        return SimulationResult(
            distance=self.distance,
            physical_error_rate=physical_error_rate,
            total_trials=trials,
            logical_errors=logical_errors,
            logical_error_rate=logical_rate,
            elapsed_seconds=elapsed,
            decoder_type=self.decoder.__class__.__name__,
        )

    @staticmethod
    def _residual(
        errors: dict[int, PauliOp], x_corrections: set[int], z_corrections: set[int]
    ) -> dict[int, PauliOp]:
        """Compose the sampled error with X and Z corrections, dropping identities."""
        residual = dict(errors)
        for q in x_corrections:
            residual[q] = residual.get(q, PauliOp.I).multiply(PauliOp.X)
        for q in z_corrections:
            residual[q] = residual.get(q, PauliOp.I).multiply(PauliOp.Z)
        return {q: op for q, op in residual.items() if op != PauliOp.I}

    def run_threshold_scan(
        self,
        physical_error_rates: list[float],
        trials_per_point: int = 100,
        p_meas: float = 0.0,
        seed: int | None = None,
    ) -> list[SimulationResult]:
        """Scan across multiple physical error rates to compute logical error curve."""
        results: list[SimulationResult] = []
        for p in physical_error_rates:
            res = self.run_simulation(physical_error_rate=p, trials=trials_per_point, p_meas=p_meas, seed=seed)
            results.append(res)
        return results
