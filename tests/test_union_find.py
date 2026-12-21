"""Tests for linear-time Union-Find cluster peeling decoder."""

import itertools

import pytest

from quantum_surface_code.decoders.union_find import UnionFindDecoder
from quantum_surface_code.lattice import RotatedSurfaceCodeLattice
from quantum_surface_code.models import PauliOp, SyndromePattern
from quantum_surface_code.noise import PauliNoiseModel
from quantum_surface_code.simulation import SurfaceCodeMonteCarloSimulator
from quantum_surface_code.syndrome import SyndromeMeasurementEngine


def test_uf_empty_syndrome() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=3)
    decoder = UnionFindDecoder(lattice)
    syndrome = SyndromePattern(distance=3, x_defects=[], z_defects=[])
    result = decoder.decode(syndrome)

    assert len(result.x_corrections) == 0
    assert len(result.z_corrections) == 0
    assert result.decoder_type == "UnionFind"


def test_uf_corrects_single_x_error() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=3)
    engine = SyndromeMeasurementEngine(lattice)
    decoder = UnionFindDecoder(lattice)

    errors = {4: PauliOp.X}
    syndrome = engine.measure(errors)

    result = decoder.decode(syndrome)
    x_flip, z_flip = engine.evaluate_logical_error(errors, result.x_corrections, result.z_corrections)
    assert not x_flip and not z_flip


def test_uf_corrects_single_z_error() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=3)
    engine = SyndromeMeasurementEngine(lattice)
    decoder = UnionFindDecoder(lattice)

    errors = {4: PauliOp.Z}
    syndrome = engine.measure(errors)

    result = decoder.decode(syndrome)
    x_flip, z_flip = engine.evaluate_logical_error(errors, result.x_corrections, result.z_corrections)
    assert not x_flip and not z_flip


def test_uf_distance_5() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=5)
    engine = SyndromeMeasurementEngine(lattice)
    decoder = UnionFindDecoder(lattice)

    errors = {6: PauliOp.X, 18: PauliOp.Z}
    syndrome = engine.measure(errors)

    result = decoder.decode(syndrome)
    x_flip, z_flip = engine.evaluate_logical_error(errors, result.x_corrections, result.z_corrections)
    assert not x_flip and not z_flip


def _decode_and_check(
    engine: SyndromeMeasurementEngine, decoder: UnionFindDecoder, errors: dict[int, PauliOp]
) -> tuple[bool, bool]:
    """Return (syndrome left behind, logical error) after decoding ``errors``."""
    result = decoder.decode(engine.measure(errors))
    residual = dict(errors)
    for q in result.x_corrections:
        residual[q] = residual.get(q, PauliOp.I).multiply(PauliOp.X)
    for q in result.z_corrections:
        residual[q] = residual.get(q, PauliOp.I).multiply(PauliOp.Z)
    x_flip, z_flip = engine.evaluate_logical_error(errors, result.x_corrections, result.z_corrections)
    return engine.measure(residual).has_defects, x_flip or z_flip


def test_uf_does_not_crash_when_clusters_meet() -> None:
    """Two nearby defects used to raise KeyError while their clusters merged."""
    lattice = RotatedSurfaceCodeLattice(distance=5)
    engine = SyndromeMeasurementEngine(lattice)
    decoder = UnionFindDecoder(lattice)
    leftover, logical = _decode_and_check(engine, decoder, {0: PauliOp.Z, 2: PauliOp.Z})
    assert not leftover and not logical


@pytest.mark.parametrize("d", [3, 5, 7])
def test_uf_corrects_every_single_qubit_error(d: int) -> None:
    lattice = RotatedSurfaceCodeLattice(distance=d)
    engine = SyndromeMeasurementEngine(lattice)
    decoder = UnionFindDecoder(lattice)
    for q in range(lattice.num_data_qubits):
        for op in (PauliOp.X, PauliOp.Y, PauliOp.Z):
            leftover, logical = _decode_and_check(engine, decoder, {q: op})
            assert not leftover, f"syndrome not cleared for {op.name} on qubit {q}"
            assert not logical, f"logical error for {op.name} on qubit {q}"


def test_uf_corrects_every_weight_two_error_at_distance_five() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=5)
    engine = SyndromeMeasurementEngine(lattice)
    decoder = UnionFindDecoder(lattice)
    for q1, q2 in itertools.combinations(range(lattice.num_data_qubits), 2):
        for op1, op2 in itertools.product((PauliOp.X, PauliOp.Z), repeat=2):
            errors = {q1: op1, q2: op2}
            leftover, logical = _decode_and_check(engine, decoder, errors)
            assert not leftover and not logical, errors


@pytest.mark.parametrize("d", [3, 5, 7])
def test_uf_always_clears_the_syndrome_under_heavy_noise(d: int) -> None:
    lattice = RotatedSurfaceCodeLattice(distance=d)
    engine = SyndromeMeasurementEngine(lattice)
    decoder = UnionFindDecoder(lattice)
    noise = PauliNoiseModel.depolarizing(p=0.1, seed=3)
    for _ in range(200):
        leftover, _ = _decode_and_check(engine, decoder, noise.sample_error(lattice.num_data_qubits))
        assert not leftover


def test_uf_logical_error_rate_falls_with_distance() -> None:
    rates = [
        SurfaceCodeMonteCarloSimulator(distance=d, decoder_cls=UnionFindDecoder)
        .run_simulation(physical_error_rate=0.04, trials=500, seed=42)
        .logical_error_rate
        for d in (3, 5)
    ]
    assert rates[1] < rates[0]
