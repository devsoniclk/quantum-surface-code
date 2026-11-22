"""Tests for stabilizer syndrome measurement and logical error evaluation."""

from quantum_surface_code.lattice import RotatedSurfaceCodeLattice
from quantum_surface_code.models import PauliOp
from quantum_surface_code.syndrome import SyndromeMeasurementEngine


def test_measure_single_qubit_x_error() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=3)
    engine = SyndromeMeasurementEngine(lattice)

    # Qubit (1, 1) is central qubit (index 4)
    # A Pauli X error on qubit 4 must be detected by all Z-stabilizers containing qubit 4
    errors = {4: PauliOp.X}
    syndrome = engine.measure(errors)

    # X-error is detected ONLY by Z-stabilizers
    assert len(syndrome.x_defects) == 0
    assert len(syndrome.z_defects) > 0

    for z_id in syndrome.z_defects:
        assert 4 in lattice.stabilizers[z_id].qubits


def test_measure_single_qubit_z_error() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=3)
    engine = SyndromeMeasurementEngine(lattice)

    # A Pauli Z error on qubit 4 must be detected by all X-stabilizers containing qubit 4
    errors = {4: PauliOp.Z}
    syndrome = engine.measure(errors)

    assert len(syndrome.z_defects) == 0
    assert len(syndrome.x_defects) > 0

    for x_id in syndrome.x_defects:
        assert 4 in lattice.stabilizers[x_id].qubits


def test_measure_y_error() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=3)
    engine = SyndromeMeasurementEngine(lattice)

    # Y = iXZ triggers both X-checks and Z-checks
    errors = {4: PauliOp.Y}
    syndrome = engine.measure(errors)

    assert len(syndrome.x_defects) > 0
    assert len(syndrome.z_defects) > 0


def test_evaluate_logical_error() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=3)
    engine = SyndromeMeasurementEngine(lattice)

    # Clean state -> no logical error
    x_flip, z_flip = engine.evaluate_logical_error({}, [], [])
    assert not x_flip and not z_flip

    # Injected error along entire logical X operator without correction -> logical failure!
    logical_x_err = {q: PauliOp.Z for q in lattice.logical_x_qubits}
    x_flip, z_flip = engine.evaluate_logical_error(logical_x_err, [], [])
    assert x_flip

    # If correction operator cancels error -> success
    x_flip_corrected, _ = engine.evaluate_logical_error(
        logical_x_err, [], z_corrections=lattice.logical_x_qubits
    )
    assert not x_flip_corrected
