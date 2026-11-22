"""Minimum-Weight Perfect Matching (MWPM) Blossom decoder for quantum surface codes."""

from __future__ import annotations

import time

import networkx as nx

from quantum_surface_code.decoders.base import BaseDecoder
from quantum_surface_code.models import CorrectionResult, StabilizerType, SyndromePattern


class MinimumWeightPerfectMatchingDecoder(BaseDecoder):
    """Minimum-Weight Perfect Matching (MWPM) decoder using Edmonds' Blossom algorithm.

    Reduces syndrome defect pairing and boundary annihilation to a minimum-weight
    perfect matching problem on a complete graph with virtual boundary mirror nodes.
    """

    def decode(self, syndrome: SyndromePattern) -> CorrectionResult:
        start_time = time.perf_counter()

        # 1. Decode Z-defects to find X-corrections (bit-flip error correction)
        x_corrections, z_matched = self._match_defects(syndrome.z_defects, StabilizerType.Z)

        # 2. Decode X-defects to find Z-corrections (phase-flip error correction)
        z_corrections, x_matched = self._match_defects(syndrome.x_defects, StabilizerType.X)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return CorrectionResult(
            x_corrections=sorted(x_corrections),
            z_corrections=sorted(z_corrections),
            decoder_type="MWPM",
            execution_time_ms=elapsed_ms,
            matched_pairs=z_matched + x_matched,
        )

    def _match_defects(
        self, defects: list[int], stab_type: StabilizerType
    ) -> tuple[set[int], list[tuple[int, int]]]:
        """Formulate complete graph with boundary nodes and compute MWPM."""
        if not defects:
            return set(), []

        k = len(defects)
        g = nx.Graph()

        # Build complete defect graph with virtual boundary mirror nodes
        # Defect nodes: 0 .. k-1
        # Virtual boundary nodes: k .. 2k-1
        for i in range(k):
            d_id = defects[i]
            boundary_chain = self.lattice.get_boundary_qubit_chain(d_id, stab_type)
            boundary_dist = max(1, len(boundary_chain))
            # Connect defect i to its virtual boundary node k + i
            g.add_edge(i, k + i, weight=float(boundary_dist))

        for i in range(k):
            d_i = defects[i]
            for j in range(i + 1, k):
                d_j = defects[j]
                qubit_chain = self.lattice.get_shortest_qubit_path(d_i, d_j, stab_type)
                dist = max(1, len(qubit_chain))
                # Connect defect i to defect j
                g.add_edge(i, j, weight=float(dist))

                # Virtual boundary shortcut between k + i and k + j at 0 cost
                g.add_edge(k + i, k + j, weight=0.0)

        # Compute minimum-weight perfect matching
        matching = nx.algorithms.matching.min_weight_matching(g, weight="weight")


        qubits_to_flip: set[int] = set()
        matched_pairs: list[tuple[int, int]] = []

        for u, v in matching:
            if u > v:
                u, v = v, u

            if u < k and v < k:
                # Defect-to-defect matching
                d1 = defects[u]
                d2 = defects[v]
                matched_pairs.append((d1, d2))
                chain = self.lattice.get_shortest_qubit_path(d1, d2, stab_type)
                for q in chain:
                    # Symmetric difference (flip each qubit in chain)
                    if q in qubits_to_flip:
                        qubits_to_flip.remove(q)
                    else:
                        qubits_to_flip.add(q)

            elif u < k and v >= k:
                # Defect-to-boundary matching
                d1 = defects[u]
                matched_pairs.append((d1, -1))
                chain = self.lattice.get_boundary_qubit_chain(d1, stab_type)
                for q in chain:
                    if q in qubits_to_flip:
                        qubits_to_flip.remove(q)
                    else:
                        qubits_to_flip.add(q)

            elif u >= k and v >= k:
                # Boundary-to-boundary virtual edge, zero physical action
                pass

        return qubits_to_flip, matched_pairs
