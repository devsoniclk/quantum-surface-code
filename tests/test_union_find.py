"""Tests for linear-time Union-Find cluster peeling decoder."""

from quantum_surface_code.decoders.union_find import UnionFindDecoder
from quantum_surface_code.lattice import RotatedSurfaceCodeLattice
from quantum_surface_code.models import PauliOp, SyndromePattern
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
