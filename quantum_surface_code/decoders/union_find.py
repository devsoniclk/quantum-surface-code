"""Linear-time Union-Find (UF) cluster peeling decoder for quantum surface codes."""

from __future__ import annotations

import time

import networkx as nx

from quantum_surface_code.decoders.base import BaseDecoder
from quantum_surface_code.lattice import RotatedSurfaceCodeLattice
from quantum_surface_code.models import CorrectionResult, StabilizerType, SyndromePattern

# Virtual node standing for the open code boundary in the decoding graph.
BOUNDARY = -1


class UnionFindDecoder(BaseDecoder):
    """Delfosse & Nickerson (2021) linear-time Union-Find decoder.

    Grows clusters around syndrome defects, merges colliding clusters via Disjoint Set Union,
    and applies tree peeling on cluster spanning forests to find minimum correction operators.

    The decoding graph for each check type has one node per stabilizer plus a virtual
    boundary node. Every data qubit is an edge: between the two stabilizers it touches,
    or between its only stabilizer and the boundary. Clusters grow by half edges and
    become neutral once they hold an even number of defects or reach the boundary.
    """

    def __init__(self, lattice: RotatedSurfaceCodeLattice) -> None:
        super().__init__(lattice)
        self._graphs: dict[StabilizerType, nx.Graph] = {
            StabilizerType.Z: self._build_decoding_graph(StabilizerType.Z),
            StabilizerType.X: self._build_decoding_graph(StabilizerType.X),
        }

    def decode(self, syndrome: SyndromePattern) -> CorrectionResult:
        start_time = time.perf_counter()

        # 1. Decode Z-defects -> X-corrections
        x_corrections = self._decode_defect_set(syndrome.z_defects, StabilizerType.Z)

        # 2. Decode X-defects -> Z-corrections
        z_corrections = self._decode_defect_set(syndrome.x_defects, StabilizerType.X)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return CorrectionResult(
            x_corrections=sorted(x_corrections),
            z_corrections=sorted(z_corrections),
            decoder_type="UnionFind",
            execution_time_ms=elapsed_ms,
        )

    def _build_decoding_graph(self, stab_type: StabilizerType) -> nx.Graph:
        """Build the stabilizer graph for one check type, with each edge labelled by its qubit."""
        stabilizers = (
            self.lattice.z_stabilizers if stab_type == StabilizerType.Z else self.lattice.x_stabilizers
        )
        owners: dict[int, list[int]] = {}
        for stab in stabilizers:
            for q in stab.qubits:
                owners.setdefault(q, []).append(stab.id)

        graph = nx.Graph()
        graph.add_node(BOUNDARY)
        graph.add_nodes_from(stab.id for stab in stabilizers)
        for q in sorted(owners):
            ids = owners[q]
            u, v = (ids[0], ids[1]) if len(ids) == 2 else (ids[0], BOUNDARY)
            if not graph.has_edge(u, v):
                graph.add_edge(u, v, qubit=q)
        return graph

    def _decode_defect_set(self, defects: list[int], stab_type: StabilizerType) -> set[int]:
        """Cluster growth and peeling algorithm for a set of defects."""
        if not defects:
            return set()

        graph = self._graphs[stab_type]
        defect_set = set(defects)

        # Disjoint Set Union (DSU) over decoding graph nodes
        parent: dict[int, int] = {}
        members: dict[int, set[int]] = {}
        odd: dict[int, bool] = {}

        def add(node: int) -> None:
            if node not in parent:
                parent[node] = node
                members[node] = {node}
                odd[node] = node in defect_set

        def find(i: int) -> int:
            root = i
            while parent[root] != root:
                root = parent[root]
            while parent[i] != root:
                parent[i], i = root, parent[i]
            return root

        def union(i: int, j: int) -> None:
            add(i)
            add(j)
            root_i, root_j = find(i), find(j)
            if root_i == root_j:
                return
            if len(members[root_i]) < len(members[root_j]):
                root_i, root_j = root_j, root_i
            parent[root_j] = root_i
            members[root_i] |= members.pop(root_j)
            odd[root_i] = odd[root_i] != odd.pop(root_j)

        for d in defects:
            add(d)

        # 1. Cluster Growth Phase: every active cluster grows each frontier edge by half.
        support: dict[tuple[int, int], int] = {}
        grown: list[tuple[int, int]] = []
        while True:
            active = [r for r in members if odd[r] and BOUNDARY not in members[r]]
            if not active:
                break

            increments: dict[tuple[int, int], int] = {}
            for root in active:
                for u in members[root]:
                    for v in graph.neighbors(u):
                        edge = (min(u, v), max(u, v))
                        if support.get(edge, 0) < 2:
                            increments[edge] = increments.get(edge, 0) + 1
            if not increments:
                break

            for edge, inc in increments.items():
                support[edge] = min(2, support.get(edge, 0) + inc)
                if support[edge] == 2:
                    grown.append(edge)
                    union(*edge)

        # 2. Peeling Phase: peel a spanning forest of the grown edges towards its roots.
        forest = nx.Graph()
        forest.add_nodes_from(defects)
        forest.add_edges_from(grown)

        qubits_to_flip: set[int] = set()
        for comp in nx.connected_components(forest):
            marked = set(comp) & defect_set
            if not marked:
                continue

            # A neutral cluster either holds an even number of defects or contains the
            # boundary node. The boundary has the smallest id, so it becomes the root
            # and absorbs a leftover odd defect; otherwise the defects pair up.
            tree_root = min(comp)
            tree_edges = list(nx.bfs_edges(forest, tree_root))
            for up, node in reversed(tree_edges):
                if node not in marked:
                    continue
                qubits_to_flip ^= {graph.edges[node, up]["qubit"]}
                marked.discard(node)
                marked ^= {up}

        return qubits_to_flip
