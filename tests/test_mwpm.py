"""Tests for Minimum-Weight Perfect Matching Blossom decoder."""

from quantum_surface_code.decoders.mwpm import MinimumWeightPerfectMatchingDecoder
from quantum_surface_code.lattice import RotatedSurfaceCodeLattice
from quantum_surface_code.models import PauliOp, SyndromePattern
from quantum_surface_code.syndrome import SyndromeMeasurementEngine


def test_mwpm_empty_syndrome() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=3)
    decoder = MinimumWeightPerfectMatchingDecoder(lattice)
    syndrome = SyndromePattern(distance=3, x_defects=[], z_defects=[])
    result = decoder.decode(syndrome)

    assert len(result.x_corrections) == 0
    assert len(result.z_corrections) == 0
    assert result.decoder_type == "MWPM"


def test_mwpm_corrects_single_x_error() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=3)
    engine = SyndromeMeasurementEngine(lattice)
    decoder = MinimumWeightPerfectMatchingDecoder(lattice)

    # Inject single X error on central data qubit
    errors = {4: PauliOp.X}
    syndrome = engine.measure(errors)

    result = decoder.decode(syndrome)
    x_flip, z_flip = engine.evaluate_logical_error(errors, result.x_corrections, result.z_corrections)
    assert not x_flip and not z_flip


def test_mwpm_boundary_matching() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=3)
    decoder = MinimumWeightPerfectMatchingDecoder(lattice)

    # Single defect that must match to code boundary
    top_z = lattice.z_stabilizers[0].id
    syndrome = SyndromePattern(distance=3, x_defects=[], z_defects=[top_z])

    result = decoder.decode(syndrome)
    assert len(result.x_corrections) > 0


def test_mwpm_corrects_single_z_error() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=3)
    engine = SyndromeMeasurementEngine(lattice)
    decoder = MinimumWeightPerfectMatchingDecoder(lattice)

    errors = {4: PauliOp.Z}
    syndrome = engine.measure(errors)

    result = decoder.decode(syndrome)
    x_flip, z_flip = engine.evaluate_logical_error(errors, result.x_corrections, result.z_corrections)
    assert not x_flip and not z_flip


def test_mwpm_distance_5() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=5)
    engine = SyndromeMeasurementEngine(lattice)
    decoder = MinimumWeightPerfectMatchingDecoder(lattice)

    # 2 independent errors
    errors = {6: PauliOp.X, 18: PauliOp.Z}
    syndrome = engine.measure(errors)

    result = decoder.decode(syndrome)
    x_flip, z_flip = engine.evaluate_logical_error(errors, result.x_corrections, result.z_corrections)
    assert not x_flip and not z_flip
