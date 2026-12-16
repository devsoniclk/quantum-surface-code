"""Tests for Monte Carlo threshold simulation."""

import pytest

from quantum_surface_code.decoders.base import BaseDecoder
from quantum_surface_code.decoders.mwpm import MinimumWeightPerfectMatchingDecoder
from quantum_surface_code.decoders.union_find import UnionFindDecoder
from quantum_surface_code.models import CorrectionResult, StabilizerType, SyndromePattern
from quantum_surface_code.simulation import SurfaceCodeMonteCarloSimulator


def test_simulation_validation() -> None:
    sim = SurfaceCodeMonteCarloSimulator(distance=3)
    with pytest.raises(ValueError):
        sim.run_simulation(physical_error_rate=-0.1)
    with pytest.raises(ValueError):
        sim.run_simulation(physical_error_rate=0.01, trials=0)


def test_simulation_low_error_regime() -> None:
    sim = SurfaceCodeMonteCarloSimulator(distance=3, decoder_cls=MinimumWeightPerfectMatchingDecoder)
    # Low physical error rate p = 0.001
    res = sim.run_simulation(physical_error_rate=0.001, trials=50, seed=42)

    assert res.distance == 3
    assert res.total_trials == 50
    assert 0.0 <= res.logical_error_rate <= 0.1
    assert res.std_error >= 0.0
    assert res.elapsed_seconds > 0.0


def test_simulation_with_measurement_noise() -> None:
    sim = SurfaceCodeMonteCarloSimulator(distance=3, decoder_cls=MinimumWeightPerfectMatchingDecoder)
    res = sim.run_simulation(physical_error_rate=0.01, trials=20, p_meas=0.05, seed=42)
    assert res.total_trials == 20
    assert 0.0 <= res.logical_error_rate <= 1.0


def test_threshold_scan() -> None:
    sim = SurfaceCodeMonteCarloSimulator(distance=3, decoder_cls=UnionFindDecoder)
    results = sim.run_threshold_scan(physical_error_rates=[0.002, 0.01], trials_per_point=20, seed=42)

    assert len(results) == 2
    assert results[0].physical_error_rate == 0.002
    assert results[1].physical_error_rate == 0.01


class _RecordingDecoder(BaseDecoder):
    """Decoder that records the syndromes it is given and corrects nothing."""

    seen: list[SyndromePattern] = []

    def decode(self, syndrome: SyndromePattern) -> CorrectionResult:
        _RecordingDecoder.seen.append(syndrome.model_copy(deep=True))
        return CorrectionResult(decoder_type="recording")


def test_measurement_noise_can_add_defects() -> None:
    """With no data errors and every readout flipped, every check reports a defect."""
    _RecordingDecoder.seen = []
    sim = SurfaceCodeMonteCarloSimulator(distance=3, decoder_cls=_RecordingDecoder)
    sim.run_simulation(physical_error_rate=0.0, trials=1, p_meas=1.0, seed=1)

    (syndrome,) = _RecordingDecoder.seen
    stabs = sim.lattice.stabilizers.values()
    assert syndrome.x_defects == sorted(s.id for s in stabs if s.stab_type == StabilizerType.X)
    assert syndrome.z_defects == sorted(s.id for s in stabs if s.stab_type == StabilizerType.Z)
