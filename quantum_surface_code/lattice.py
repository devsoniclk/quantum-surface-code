"""2D Rotated Surface Code lattice topology and stabilizer generator algebra."""

from __future__ import annotations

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
        for x_stab in self.x_stabilizers:
            x_qubits = set(x_stab.qubits)
            for z_stab in self.z_stabilizers:
                z_qubits = set(z_stab.qubits)
                overlap = len(x_qubits.intersection(z_qubits))
                if overlap % 2 != 0:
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

        # Connect stabilizers that share a data qubit
        num_stabs = len(stabilizers)
        for i in range(num_stabs):
            s1 = stabilizers[i]
            q1_set = set(s1.qubits)
            for j in range(i + 1, num_stabs):
                s2 = stabilizers[j]
                common_qubits = q1_set.intersection(set(s2.qubits))
                if common_qubits:
                    # Single physical qubit error connecting the two stabilizers
                    graph.add_edge(s1.id, s2.id, weight=1.0, connecting_qubits=list(common_qubits))

        return graph

    def get_shortest_qubit_path(
        self, s1_id: int, s2_id: int, stab_type: StabilizerType
    ) -> list[int]:
        """Find minimum-weight chain of data qubits connecting two stabilizer defects."""
        graph = self.z_dual_graph if stab_type == StabilizerType.Z else self.x_dual_graph
        try:
            path_nodes = nx.shortest_path(graph, source=s1_id, target=s2_id, weight="weight")
        except nx.NetworkXNoPath:
            # Fallback to direct geometric shortest path
            return self._geometric_qubit_chain(s1_id, s2_id)

        chain: list[int] = []
        for i in range(len(path_nodes) - 1):
            u, v = path_nodes[i], path_nodes[i + 1]
            edge_data = graph.get_edge_data(u, v)
            if edge_data and "connecting_qubits" in edge_data:
                chain.append(edge_data["connecting_qubits"][0])
        return chain

    def get_boundary_qubit_chain(self, s_id: int, stab_type: StabilizerType) -> list[int]:
        """Find minimum-weight chain of data qubits connecting a defect to its open code boundary.

        Z-stabilizers have open boundaries at top (r=0) and bottom (r=d-1).
        X-stabilizers have open boundaries at left (c=0) and right (c=d-1).
        """
        stab = self.stabilizers[s_id]
        _sr, _sc = stab.center
        d = self.distance

        best_chain: list[int] = []
        min_length = float("inf")

        if stab_type == StabilizerType.Z:
            # Connect to top boundary (r=0) or bottom boundary (r=d-1)
            # Find nearest data qubit in the stabilizer's support
            for q in stab.qubits:
                qr, qc = self.qubit_to_coord(q)
                # Chain to top
                top_chain = [self.coord_to_qubit(r, qc) for r in range(qr, -1, -1)]
                # Chain to bottom
                bot_chain = [self.coord_to_qubit(r, qc) for r in range(qr, d)]
                for cand in (top_chain, bot_chain):
                    if len(cand) < min_length:
                        min_length = len(cand)
                        best_chain = cand
        else:
            # Connect to left boundary (c=0) or right boundary (c=d-1)
            for q in stab.qubits:
                qr, qc = self.qubit_to_coord(q)
                # Chain to left
                left_chain = [self.coord_to_qubit(qr, c) for c in range(qc, -1, -1)]
                # Chain to right
                right_chain = [self.coord_to_qubit(qr, c) for c in range(qc, d)]
                for cand in (left_chain, right_chain):
                    if len(cand) < min_length:
                        min_length = len(cand)
                        best_chain = cand

        return best_chain

    def _geometric_qubit_chain(self, s1_id: int, s2_id: int) -> list[int]:
        """Geometric fallback to connect two defects along closest data qubits."""
        s1 = self.stabilizers[s1_id]
        s2 = self.stabilizers[s2_id]
        q1 = s1.qubits[0]
        q2 = s2.qubits[0]
        r1, c1 = self.qubit_to_coord(q1)
        r2, c2 = self.qubit_to_coord(q2)

        chain: list[int] = []
        curr_r, curr_c = r1, c1
        chain.append(self.coord_to_qubit(curr_r, curr_c))

        while curr_r != r2 or curr_c != c2:
            if curr_r < r2:
                curr_r += 1
            elif curr_r > r2:
                curr_r -= 1
            elif curr_c < c2:
                curr_c += 1
            elif curr_c > c2:
                curr_c -= 1
            chain.append(self.coord_to_qubit(curr_r, curr_c))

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
