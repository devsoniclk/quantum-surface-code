"""Tests for 2D Rotated Surface Code lattice topology and generator commutation."""

import numpy as np
import pytest

from quantum_surface_code.lattice import RotatedSurfaceCodeLattice
from quantum_surface_code.models import PauliOp, StabilizerType
from quantum_surface_code.syndrome import SyndromeMeasurementEngine


def test_lattice_distance_validation() -> None:
    with pytest.raises(ValueError):
        RotatedSurfaceCodeLattice(distance=2)  # Even
    with pytest.raises(ValueError):
        RotatedSurfaceCodeLattice(distance=1)  # Too small

    lattice = RotatedSurfaceCodeLattice(distance=3)
    assert lattice.distance == 3
    assert lattice.num_data_qubits == 9


@pytest.mark.parametrize("distance", [5.0, "5", None, True])
def test_lattice_rejects_non_integer_distance(distance: object) -> None:
    with pytest.raises(TypeError, match="odd integer >= 3"):
        RotatedSurfaceCodeLattice(distance=distance)


def test_lattice_accepts_numpy_integer_distance() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=np.int64(5))
    assert lattice.distance == 5
    assert type(lattice.distance) is int


def test_lattice_qubit_indexing() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=3)
    for r in range(3):
        for c in range(3):
            q = lattice.coord_to_qubit(r, c)
            assert lattice.qubit_to_coord(q) == (r, c)

    with pytest.raises(IndexError):
        lattice.coord_to_qubit(3, 0)
    with pytest.raises(IndexError):
        lattice.qubit_to_coord(9)


@pytest.mark.parametrize("d", [3, 5])
def test_stabilizer_counts_and_commutation(d: int) -> None:
    lattice = RotatedSurfaceCodeLattice(distance=d)
    expected_total = d * d - 1
    expected_half = expected_total // 2

    assert len(lattice.stabilizers) == expected_total
    assert len(lattice.x_stabilizers) == expected_half
    assert len(lattice.z_stabilizers) == expected_half

    # Verify commutation for all X and Z stabilizers
    for x_stab in lattice.x_stabilizers:
        for z_stab in lattice.z_stabilizers:
            overlap = len(set(x_stab.qubits).intersection(set(z_stab.qubits)))
            assert overlap in (0, 2), f"X{x_stab.id} and Z{z_stab.id} have non-commuting overlap {overlap}"


def test_logical_operators_properties() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=3)
    x_log = set(lattice.logical_x_qubits)
    z_log = set(lattice.logical_z_qubits)

    assert len(x_log) == 3
    assert len(z_log) == 3
    assert len(x_log.intersection(z_log)) == 1  # Anti-commutes at (0, 0)

    # Commute with all stabilizers
    for z_stab in lattice.z_stabilizers:
        assert len(x_log.intersection(set(z_stab.qubits))) % 2 == 0
    for x_stab in lattice.x_stabilizers:
        assert len(z_log.intersection(set(x_stab.qubits))) % 2 == 0


def test_dual_graph_and_shortest_paths() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=3)
    assert lattice.z_dual_graph.number_of_nodes() == 4
    assert lattice.x_dual_graph.number_of_nodes() == 4

    z0 = lattice.z_stabilizers[0].id
    z1 = lattice.z_stabilizers[1].id
    chain = lattice.get_shortest_qubit_path(z0, z1, StabilizerType.Z)
    assert len(chain) >= 1

    boundary_chain = lattice.get_boundary_qubit_chain(z0, StabilizerType.Z)
    assert len(boundary_chain) >= 1


@pytest.mark.parametrize("d", [3, 5, 7])
def test_dual_graph_edges_match_every_pair_comparison(d: int) -> None:
    """The qubit indexed build must give the same edges, in the same order."""
    lattice = RotatedSurfaceCodeLattice(distance=d)
    for stabs, graph in (
        (lattice.z_stabilizers, lattice.z_dual_graph),
        (lattice.x_stabilizers, lattice.x_dual_graph),
    ):
        expected = []
        for i, s1 in enumerate(stabs):
            for s2 in stabs[i + 1:]:
                common = set(s1.qubits) & set(s2.qubits)
                if common:
                    expected.append((s1.id, s2.id, sorted(common)))
        actual = [(u, v, sorted(data["connecting_qubits"])) for u, v, data in graph.edges(data=True)]
        assert sorted(actual) == sorted(expected)
        for node in graph.nodes:
            expected_order = [v if u == node else u for u, v, _ in expected if node in (u, v)]
            assert list(graph.adj[node]) == expected_order


def test_commutation_check_catches_an_odd_overlap() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=3)
    # Dropping a corner from a bulk X check leaves it sharing one qubit with a Z check.
    lattice.x_stabilizers[0].qubits = lattice.x_stabilizers[0].qubits[:3]
    with pytest.raises(AssertionError, match="Commutation failure"):
        lattice._validate_commutation()


def test_render_ascii() -> None:
    lattice = RotatedSurfaceCodeLattice(distance=3)
    output = lattice.render_ascii()
    assert "2D Rotated Surface Code" in output
    assert "Q00" in output or "Q" in output


@pytest.mark.parametrize("d", [3, 5, 7])
def test_boundary_chain_flips_only_its_own_stabilizer(d: int) -> None:
    """A defect matched to the boundary must leave every other check untouched."""
    lattice = RotatedSurfaceCodeLattice(distance=d)
    engine = SyndromeMeasurementEngine(lattice)
    for stab in lattice.stabilizers.values():
        chain = lattice.get_boundary_qubit_chain(stab.id, stab.stab_type)
        op = PauliOp.X if stab.stab_type == StabilizerType.Z else PauliOp.Z
        syndrome = engine.measure({q: op for q in chain})
        assert syndrome.x_defects + syndrome.z_defects == [stab.id], (stab.id, chain)


@pytest.mark.parametrize("d", [3, 5, 7])
def test_pair_chain_flips_exactly_its_two_stabilizers(d: int) -> None:
    """The chain matching two defects must clear both and touch no other check."""
    lattice = RotatedSurfaceCodeLattice(distance=d)
    engine = SyndromeMeasurementEngine(lattice)
    for stab_type, stabs, op in (
        (StabilizerType.Z, lattice.z_stabilizers, PauliOp.X),
        (StabilizerType.X, lattice.x_stabilizers, PauliOp.Z),
    ):
        for i, s1 in enumerate(stabs):
            for s2 in stabs[i + 1 :]:
                chain = lattice.get_shortest_qubit_path(s1.id, s2.id, stab_type)
                syndrome = engine.measure({q: op for q in chain})
                assert syndrome.x_defects + syndrome.z_defects == sorted([s1.id, s2.id])


def test_pair_chain_without_a_path_is_an_error() -> None:
    """A disconnected decoding graph must fail loudly, not return a wrong chain."""
    lattice = RotatedSurfaceCodeLattice(distance=3)
    s1, s2 = (s.id for s in lattice.z_stabilizers[:2])
    lattice.z_dual_graph.remove_edges_from(list(lattice.z_dual_graph.edges(s1)))
    with pytest.raises(RuntimeError, match="not connected"):
        lattice.get_shortest_qubit_path(s1, s2, StabilizerType.Z)
