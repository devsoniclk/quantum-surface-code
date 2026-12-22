"""Tests for Monte Carlo threshold simulation."""

import pytest

from quantum_surface_code.decoders.base import BaseDecoder
from quantum_surface_code.decoders.mwpm import MinimumWeightPerfectMatchingDecoder
from quantum_surface_code.decoders.union_find import UnionFindDecoder
from quantum_surface_code.models import CorrectionResult, StabilizerType, SyndromePattern
from quantum_surface_code.noise import PauliNoiseModel
from quantum_surface_code.simulation import SurfaceCodeMonteCarloSimulator


def test_simulation_validation() -> None:
    sim = SurfaceCodeMonteCarloSimulator(distance=3)
    with pytest.raises(ValueError):
        sim.run_simulation(physical_error_rate=-0.1)
    with pytest.raises(ValueError):
        sim.run_simulation(physical_error_rate=0.01, trials=0)


@pytest.mark.parametrize("trials", [5.0, "5", True])
def test_simulation_rejects_non_integer_trials(trials: object) -> None:
    sim = SurfaceCodeMonteCarloSimulator(distance=3)
    with pytest.raises(TypeError, match="positive integer"):
        sim.run_simulation(physical_error_rate=0.01, trials=trials)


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


_seen_syndromes: list[SyndromePattern] = []


class _RecordingDecoder(BaseDecoder):
    """Decoder that records the syndromes it is given and corrects nothing."""

    def decode(self, syndrome: SyndromePattern) -> CorrectionResult:
        _seen_syndromes.append(syndrome.model_copy(deep=True))
        return CorrectionResult(decoder_type="recording")


def test_measurement_noise_can_add_defects() -> None:
    """With no data errors and every readout flipped, every check reports a defect."""
    _seen_syndromes.clear()
    sim = SurfaceCodeMonteCarloSimulator(distance=3, decoder_cls=_RecordingDecoder)
    sim.run_simulation(physical_error_rate=0.0, trials=1, p_meas=1.0, seed=1)

    # The noisy round, then the closing perfect round.
    syndrome, final = _seen_syndromes
    stabs = sim.lattice.stabilizers.values()
    assert syndrome.x_defects == sorted(s.id for s in stabs if s.stab_type == StabilizerType.X)
    assert syndrome.z_defects == sorted(s.id for s in stabs if s.stab_type == StabilizerType.Z)
    assert not final.has_defects


def test_mwpm_logical_error_rate_falls_with_distance() -> None:
    """Below threshold a larger code must protect the logical qubit better."""
    rates = [
        SurfaceCodeMonteCarloSimulator(distance=d)
        .run_simulation(physical_error_rate=0.04, trials=500, seed=42)
        .logical_error_rate
        for d in (3, 5)
    ]
    assert rates[1] < rates[0]


def test_union_find_logical_error_rate_falls_with_distance() -> None:
    """Union Find must also suppress errors more strongly as the code grows."""
    rates = [
        SurfaceCodeMonteCarloSimulator(distance=d, decoder_cls=UnionFindDecoder)
        .run_simulation(physical_error_rate=0.06, trials=1000, seed=42)
        .logical_error_rate
        for d in (3, 5, 7)
    ]
    assert rates[2] < rates[1] < rates[0]


@pytest.mark.parametrize("decoder_cls", [MinimumWeightPerfectMatchingDecoder, UnionFindDecoder])
def test_single_readout_error_is_not_a_logical_failure(
    monkeypatch: pytest.MonkeyPatch, decoder_cls: type[BaseDecoder]
) -> None:
    """A false defect with no data error must not be scored as a logical error."""

    def flip_stabilizer_zero(self: PauliNoiseModel, syndromes: dict[int, int]) -> dict[int, int]:
        noisy = dict(syndromes)
        noisy[0] = 1 - noisy[0]
        return noisy

    monkeypatch.setattr(PauliNoiseModel, "inject_measurement_noise", flip_stabilizer_zero)
    sim = SurfaceCodeMonteCarloSimulator(distance=3, decoder_cls=decoder_cls)
    res = sim.run_simulation(physical_error_rate=0.0, trials=5, p_meas=0.5, seed=1)
    assert res.logical_errors == 0
