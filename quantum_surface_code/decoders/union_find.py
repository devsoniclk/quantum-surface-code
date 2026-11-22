"""Linear-time Union-Find (UF) cluster peeling decoder for quantum surface codes."""

from __future__ import annotations

import time

import networkx as nx

from quantum_surface_code.decoders.base import BaseDecoder
from quantum_surface_code.models import CorrectionResult, StabilizerType, SyndromePattern


class UnionFindDecoder(BaseDecoder):
    """Delfosse & Nickerson (2021) linear-time Union-Find decoder.

    Grows clusters around syndrome defects, merges colliding clusters via Disjoint Set Union,
    and applies tree peeling on cluster spanning forests to find minimum correction operators.
    """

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

    def _decode_defect_set(self, defects: list[int], stab_type: StabilizerType) -> set[int]:
        """Cluster growth and peeling algorithm for a set of defects."""
        if not defects:
            return set()

        dual_graph = self.lattice.z_dual_graph if stab_type == StabilizerType.Z else self.lattice.x_dual_graph
        defect_set = set(defects)

        # Disjoint Set Union (DSU) structures
        parent: dict[int, int] = {d: d for d in defects}
        cluster_nodes: dict[int, set[int]] = {d: {d} for d in defects}
        cluster_boundary: dict[int, bool] = {d: self.lattice.stabilizers[d].is_boundary for d in defects}
        cluster_edges: dict[int, set[tuple[int, int]]] = {d: set() for d in defects}

        def find(i: int) -> int:
            path = []
            while parent[i] != i:
                path.append(i)
                i = parent[i]
            for node in path:
                parent[node] = i
            return i

        def union(i: int, j: int, edge: tuple[int, int]) -> int:
            root_i, root_j = find(i), find(j)
            if root_i == root_j:
                cluster_edges[root_i].add(edge)
                return root_i
            # Merge smaller into larger
            if len(cluster_nodes[root_i]) < len(cluster_nodes[root_j]):
                root_i, root_j = root_j, root_i
            parent[root_j] = root_i
            cluster_nodes[root_i].update(cluster_nodes[root_j])
            cluster_edges[root_i].update(cluster_edges[root_j])
            cluster_edges[root_i].add(edge)
            cluster_boundary[root_i] = cluster_boundary[root_i] or cluster_boundary[root_j]
            del cluster_nodes[root_j]
            del cluster_boundary[root_j]
            del cluster_edges[root_j]
            return root_i

        # 1. Cluster Growth Phase
        max_iterations = self.lattice.distance * 3
        iteration = 0

        while iteration < max_iterations:
            active_roots = [
                root for root in list(cluster_nodes.keys())
                if (len(cluster_nodes[root].intersection(defect_set)) % 2 == 1) and not cluster_boundary[root]
            ]
            if not active_roots:
                break

            for r_node in active_roots:
                if r_node not in cluster_nodes:
                    continue
                root = find(r_node)
                if root not in cluster_nodes:
                    continue
                if (len(cluster_nodes[root].intersection(defect_set)) % 2 == 0) or cluster_boundary[root]:
                    continue

                current_nodes = list(cluster_nodes[root])
                for u in current_nodes:
                    for v in dual_graph.neighbors(u):
                        edge = (min(u, v), max(u, v))
                        root = find(root)
                        if root not in cluster_nodes:
                            break
                        if v not in cluster_nodes[root]:
                            if v not in parent:
                                parent[v] = v
                                cluster_nodes[root].add(v)
                                cluster_edges[root].add(edge)
                                if self.lattice.stabilizers[v].is_boundary:
                                    cluster_boundary[root] = True
                            else:
                                root = union(root, v, edge)
            iteration += 1

        # 2. Peeling Phase
        qubits_to_flip: set[int] = set()

        for root, nodes in cluster_nodes.items():
            sub_defects = nodes.intersection(defect_set)
            if not sub_defects:
                continue

            # Build spanning subgraph for cluster
            sub_g = nx.Graph()
            sub_g.add_nodes_from(nodes)
            for u, v in cluster_edges[root]:
                if u in nodes and v in nodes:
                    sub_g.add_edge(u, v)

            # Connected components
            for comp in nx.connected_components(sub_g):
                comp_defects = set(comp).intersection(defect_set)
                if not comp_defects:
                    continue

                comp_tree = nx.minimum_spanning_tree(sub_g.subgraph(comp))
                local_defects = set(comp_defects)
                degrees = dict(comp_tree.degree())
                leaves = [n for n, d in degrees.items() if d <= 1]

                while leaves:
                    leaf = leaves.pop(0)
                    if leaf not in comp_tree:
                        continue
                    neighbors = list(comp_tree.neighbors(leaf))
                    if not neighbors:
                        # Isolated node
                        if leaf in local_defects:
                            chain = self.lattice.get_boundary_qubit_chain(leaf, stab_type)
                            for q in chain:
                                if q in qubits_to_flip:
                                    qubits_to_flip.remove(q)
                                else:
                                    qubits_to_flip.add(q)
                        comp_tree.remove_node(leaf)
                        continue

                    parent_node = neighbors[0]
                    if leaf in local_defects:
                        chain = self.lattice.get_shortest_qubit_path(leaf, parent_node, stab_type)
                        for q in chain:
                            if q in qubits_to_flip:
                                qubits_to_flip.remove(q)
                            else:
                                qubits_to_flip.add(q)
                        # Toggle parent defect
                        if parent_node in local_defects:
                            local_defects.remove(parent_node)
                        else:
                            local_defects.add(parent_node)
                        local_defects.remove(leaf)

                    comp_tree.remove_node(leaf)
                    degrees[parent_node] -= 1
                    if degrees[parent_node] <= 1:
                        leaves.append(parent_node)

        return qubits_to_flip
