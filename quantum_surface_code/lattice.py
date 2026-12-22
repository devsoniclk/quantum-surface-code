"""2D Rotated Surface Code lattice topology and stabilizer generator algebra."""

from __future__ import annotations

import numbers
from itertools import pairwise

import networkx as nx

from quantum_surface_code.models import Stabilizer, StabilizerType


class RotatedSurfaceCodeLattice:
    """Scalable 2D Rotated Planar Surface Code Lattice of code distance d.

    Properties:
        - Data qubits: n = d^2 located at integer coordinates (r, c) for r, c in [0, d-1].
        - Distance d: odd integer >= 3.
        - Stabilizers: d^2 - 1 total generators.
            * (d^2 - 1)/2 X-stabilizers (detect Z and Y Pauli errors)
            * (d^2 - 1)/2 Z-stabilizers (detect X and Y Pauli errors)
        - Bulk stabilizers: weight-4 operators on internal faces.
        - Boundary stabilizers: weight-2 operators along borders.
            * Z-boundaries: top (r=0) and bottom (r=d-1)
            * X-boundaries: left (c=0) and right (c=d-1)
        - Logical operators:
            * Logical X_L: string of X operators along row 0 of weight d.
            * Logical Z_L: string of Z operators along column 0 of weight d.
    """

    def __init__(self, distance: int = 3) -> None:
        if isinstance(distance, bool) or not isinstance(distance, numbers.Integral):
            raise TypeError(
                f"Code distance d must be an odd integer >= 3, got {distance!r} "
                f"of type {type(distance).__name__}"
            )
        distance = int(distance)
        if distance < 3 or distance % 2 == 0:
            raise ValueError(f"Code distance d must be an odd integer >= 3, got {distance}")
        self.distance: int = distance
        self.num_data_qubits: int = distance * distance

        # Data qubit coordinates
        self.qubit_coords: dict[int, tuple[int, int]] = {
            r * distance + c: (r, c)
            for r in range(distance)
            for c in range(distance)
        }
        self.coord_to_qubit_map: dict[tuple[int, int], int] = {
            coord: q for q, coord in self.qubit_coords.items()
        }

        # Build stabilizers
        self.stabilizers: dict[int, Stabilizer] = {}
        self.x_stabilizers: list[Stabilizer] = []
        self.z_stabilizers: list[Stabilizer] = []
        self._build_stabilizers()

        # Build dual connectivity graphs for decoding
        self.z_dual_graph: nx.Graph = self._build_dual_graph(StabilizerType.Z)
        self.x_dual_graph: nx.Graph = self._build_dual_graph(StabilizerType.X)

        # Qubits that sit in exactly one stabilizer of a type. An error on such a
        # qubit flips a single check, so these are where chains reach the open
        # boundary for that check type.
        self.boundary_qubits: dict[StabilizerType, dict[int, list[int]]] = {
            StabilizerType.Z: self._find_boundary_qubits(self.z_stabilizers),
            StabilizerType.X: self._find_boundary_qubits(self.x_stabilizers),
        }

        # Logical operators defined as list of qubit indices
        self.logical_x_qubits: list[int] = [self.coord_to_qubit(0, c) for c in range(distance)]
        self.logical_z_qubits: list[int] = [self.coord_to_qubit(r, 0) for r in range(distance)]

        # Validate stabilizer commuting relations and topological constraints
        self._validate_commutation()

    def coord_to_qubit(self, r: int, c: int) -> int:
        """Convert (row, column) coordinate to 0-based data qubit index."""
        if not (0 <= r < self.distance and 0 <= c < self.distance):
            raise IndexError(f"Coordinates ({r}, {c}) out of bounds for distance {self.distance}")
        return self.coord_to_qubit_map[(r, c)]

    def qubit_to_coord(self, q: int) -> tuple[int, int]:
        """Convert data qubit index to (row, column) coordinates."""
        if q not in self.qubit_coords:
            raise IndexError(f"Qubit index {q} invalid for distance {self.distance}")
        return self.qubit_coords[q]

    def _build_stabilizers(self) -> None:
        """Construct bulk and boundary stabilizer generators."""
        stab_id = 0
        d = self.distance

        # 1. Bulk stabilizers: faces in (d-1) x (d-1) interior grid
        for r in range(d - 1):
            for c in range(d - 1):
                corners = [
                    self.coord_to_qubit(r, c),
                    self.coord_to_qubit(r, c + 1),
                    self.coord_to_qubit(r + 1, c),
                    self.coord_to_qubit(r + 1, c + 1),
                ]
                stab_type = StabilizerType.X if (r + c) % 2 == 0 else StabilizerType.Z
                center = (r + 0.5, c + 0.5)
                stab = Stabilizer(
                    id=stab_id,
                    stab_type=stab_type,
                    qubits=sorted(corners),
                    center=center,
                    is_boundary=False,
                )
                self.stabilizers[stab_id] = stab
                if stab_type == StabilizerType.X:
                    self.x_stabilizers.append(stab)
                else:
                    self.z_stabilizers.append(stab)
                stab_id += 1

        # 2. Boundary stabilizers: weight-2 operators along the 4 borders
        # Top boundary (Z-type): c is even
        for c in range(0, d - 1, 2):
            q1 = self.coord_to_qubit(0, c)
            q2 = self.coord_to_qubit(0, c + 1)
            stab = Stabilizer(
                id=stab_id,
                stab_type=StabilizerType.Z,
                qubits=sorted([q1, q2]),
                center=(-0.5, c + 0.5),
                is_boundary=True,
            )
            self.stabilizers[stab_id] = stab
            self.z_stabilizers.append(stab)
            stab_id += 1

        # Bottom boundary (Z-type): c is odd
        for c in range(1, d - 1, 2):
            q1 = self.coord_to_qubit(d - 1, c)
            q2 = self.coord_to_qubit(d - 1, c + 1)
            stab = Stabilizer(
                id=stab_id,
                stab_type=StabilizerType.Z,
                qubits=sorted([q1, q2]),
                center=(d - 0.5, c + 0.5),
                is_boundary=True,
            )
            self.stabilizers[stab_id] = stab
            self.z_stabilizers.append(stab)
            stab_id += 1

        # Left boundary (X-type): r is odd
        for r in range(1, d - 1, 2):
            q1 = self.coord_to_qubit(r, 0)
            q2 = self.coord_to_qubit(r + 1, 0)
            stab = Stabilizer(
                id=stab_id,
                stab_type=StabilizerType.X,
                qubits=sorted([q1, q2]),
                center=(r + 0.5, -0.5),
                is_boundary=True,
            )
            self.stabilizers[stab_id] = stab
            self.x_stabilizers.append(stab)
            stab_id += 1

        # Right boundary (X-type): r is even
        for r in range(0, d - 1, 2):
            q1 = self.coord_to_qubit(r, d - 1)
            q2 = self.coord_to_qubit(r + 1, d - 1)
            stab = Stabilizer(
                id=stab_id,
                stab_type=StabilizerType.X,
                qubits=sorted([q1, q2]),
                center=(r + 0.5, d - 0.5),
                is_boundary=True,
            )
            self.stabilizers[stab_id] = stab
            self.x_stabilizers.append(stab)
            stab_id += 1

        expected_total = d * d - 1
        if len(self.stabilizers) != expected_total:
            raise RuntimeError(
                f"Lattice construction error: generated {len(self.stabilizers)} stabilizers, expected {expected_total}"
            )

    def _validate_commutation(self) -> None:
        """Formally verify that all X and Z stabilizers commute."""
        # Only Z-stabilizers that share a qubit with an X-stabilizer can overlap
        # it oddly, so count overlaps through a qubit index instead of testing
        # every X and Z pair.
        z_by_qubit = self._stabilizers_by_qubit(self.z_stabilizers)
        for x_stab in self.x_stabilizers:
            overlaps: dict[int, int] = {}
            for q in x_stab.qubits:
                for j in z_by_qubit.get(q, ()):
                    overlaps[j] = overlaps.get(j, 0) + 1
            for j, overlap in overlaps.items():
                if overlap % 2 != 0:
                    z_stab = self.z_stabilizers[j]
                    raise AssertionError(
                        f"Commutation failure between X-stab {x_stab.id} (qubits {x_stab.qubits}) "
                        f"and Z-stab {z_stab.id} (qubits {z_stab.qubits}): overlap is {overlap}"
                    )

        # Validate logical operators commute with all stabilizers
        x_log = set(self.logical_x_qubits)
        z_log = set(self.logical_z_qubits)

        for z_stab in self.z_stabilizers:
            if len(x_log.intersection(set(z_stab.qubits))) % 2 != 0:
                raise AssertionError(f"Logical X_L fails to commute with Z-stab {z_stab.id}")

        for x_stab in self.x_stabilizers:
            if len(z_log.intersection(set(x_stab.qubits))) % 2 != 0:
                raise AssertionError(f"Logical Z_L fails to commute with X-stab {x_stab.id}")

        # Validate logical operators anti-commute with each other
        if len(x_log.intersection(z_log)) % 2 != 1:
            raise AssertionError("Logical X_L and Z_L do not anti-commute (overlap must be odd)")

    def _build_dual_graph(self, stab_type: StabilizerType) -> nx.Graph:
        """Construct connectivity graph between stabilizers of the same type.

        Two stabilizers share an edge if there exists a single data qubit whose
        conjugate Pauli error flips both stabilizers simultaneously.
        """
        graph = nx.Graph()
        stabilizers = self.z_stabilizers if stab_type == StabilizerType.Z else self.x_stabilizers
        for s in stabilizers:
            graph.add_node(s.id, center=s.center, is_boundary=s.is_boundary, qubits=s.qubits)

        # Connect stabilizers that share a data qubit. Looking the candidates up
        # by qubit keeps this linear in the lattice size; visiting them in list
        # order adds the edges in the same order as comparing every pair would.
        by_qubit = self._stabilizers_by_qubit(stabilizers)
        for i, s1 in enumerate(stabilizers):
            q1_set = set(s1.qubits)
            for j in sorted({j for q in s1.qubits for j in by_qubit[q] if j > i}):
                s2 = stabilizers[j]
                common_qubits = q1_set.intersection(set(s2.qubits))
                # Single physical qubit error connecting the two stabilizers
                graph.add_edge(s1.id, s2.id, weight=1.0, connecting_qubits=list(common_qubits))

        return graph

    @staticmethod
    def _stabilizers_by_qubit(stabilizers: list[Stabilizer]) -> dict[int, list[int]]:
        """Map each data qubit to the positions in ``stabilizers`` of the checks on it."""
        by_qubit: dict[int, list[int]] = {}
        for i, s in enumerate(stabilizers):
            for q in s.qubits:
                by_qubit.setdefault(q, []).append(i)
        return by_qubit

    def get_shortest_qubit_path(
        self, s1_id: int, s2_id: int, stab_type: StabilizerType
    ) -> list[int]:
        """Find minimum-weight chain of data qubits connecting two stabilizer defects."""
        graph = self.z_dual_graph if stab_type == StabilizerType.Z else self.x_dual_graph
        try:
            path_nodes = nx.shortest_path(graph, source=s1_id, target=s2_id, weight="weight")
        except nx.NetworkXNoPath:
            raise RuntimeError(
                f"Stabilizers {s1_id} and {s2_id} are not connected in the "
                f"{stab_type.value} decoding graph"
            ) from None

        chain: list[int] = []
        for i in range(len(path_nodes) - 1):
            u, v = path_nodes[i], path_nodes[i + 1]
            edge_data = graph.get_edge_data(u, v)
            if edge_data and "connecting_qubits" in edge_data:
                chain.append(edge_data["connecting_qubits"][0])
        return chain

    @staticmethod
    def _find_boundary_qubits(stabilizers: list[Stabilizer]) -> dict[int, list[int]]:
        """Map each stabilizer id to its qubits that no other stabilizer of its type touches."""
        owners: dict[int, list[int]] = {}
        for s in stabilizers:
            for q in s.qubits:
                owners.setdefault(q, []).append(s.id)
        result: dict[int, list[int]] = {}
        for q in sorted(owners):
            if len(owners[q]) == 1:
                result.setdefault(owners[q][0], []).append(q)
        return result

    def get_boundary_qubit_chain(self, s_id: int, stab_type: StabilizerType) -> list[int]:
        """Find minimum-weight chain of data qubits connecting a defect to its open code boundary.

        X errors (seen by Z-stabilizers) terminate on the left (c=0) and right (c=d-1)
        edges; Z errors (seen by X-stabilizers) terminate on the top (r=0) and bottom
        (r=d-1) edges. The chain walks the dual graph to the nearest stabilizer that
        owns a boundary qubit and ends on that qubit, so applying it flips exactly
        the stabilizer ``s_id`` and nothing else.
        """
        graph = self.z_dual_graph if stab_type == StabilizerType.Z else self.x_dual_graph
        boundary = self.boundary_qubits[stab_type]
        paths = nx.single_source_shortest_path(graph, s_id)

        best_path: list[int] | None = None
        for target in sorted(boundary):
            path = paths.get(target)
            if path is not None and (best_path is None or len(path) < len(best_path)):
                best_path = path
        if best_path is None:
            raise RuntimeError(f"Stabilizer {s_id} has no path to a {stab_type.value} boundary")

        chain: list[int] = []
        for u, v in pairwise(best_path):
            chain.append(graph.edges[u, v]["connecting_qubits"][0])
        chain.append(boundary[best_path[-1]][0])
        return chain

    def render_ascii(self) -> str:
        """Render a readable 2D representation of the rotated surface code lattice."""
        d = self.distance
        lines = [f"2D Rotated Surface Code (Distance d={d}, Qubits={self.num_data_qubits})"]
        grid = [["·" for _ in range(2 * d + 1)] for _ in range(2 * d + 1)]

        # Place data qubits at (2r+1, 2c+1)
        for q, (r, c) in self.qubit_coords.items():
            grid[2 * r + 1][2 * c + 1] = f"Q{q:02d}" if d <= 5 else "Q"

        # Place stabilizers
        for s in self.stabilizers.values():
            r, c = s.center
            gr = round(2 * r + 1)
            gc = round(2 * c + 1)
            if 0 <= gr < len(grid) and 0 <= gc < len(grid[0]):
                tag = f"X{s.id}" if s.stab_type == StabilizerType.X else f"Z{s.id}"
                grid[gr][gc] = tag if d <= 3 else s.stab_type.value

        for row in grid:
            lines.append(" ".join(f"{c:>3}" for c in row))
        return "\n".join(lines)
