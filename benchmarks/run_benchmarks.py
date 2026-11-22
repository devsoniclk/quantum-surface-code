import time

from quantum_surface_code import (
    MinimumWeightPerfectMatchingDecoder,
    PauliOp,
    RotatedSurfaceCodeLattice,
    SyndromeMeasurementEngine,
    UnionFindDecoder,
)


def benchmark_decoders():
    print("=== Surface Code Decoder Latency Benchmark ===")
    for d in [3, 5]:
        lattice = RotatedSurfaceCodeLattice(distance=d)
        mwpm = MinimumWeightPerfectMatchingDecoder(lattice)
        uf = UnionFindDecoder(lattice)
        engine = SyndromeMeasurementEngine(lattice)

        # Inject paired errors on middle and boundary data qubits
        mid_q = lattice.num_data_qubits // 2
        err = {0: PauliOp.X, mid_q: PauliOp.Z}
        syndrome = engine.measure(err)

        # Benchmark MWPM
        iters = 50
        t0 = time.perf_counter()
        for _ in range(iters):
            mwpm.decode(syndrome)
        mwpm_latency = ((time.perf_counter() - t0) / iters) * 1000.0

        # Benchmark Union-Find
        t0 = time.perf_counter()
        for _ in range(iters):
            uf.decode(syndrome)
        uf_latency = ((time.perf_counter() - t0) / iters) * 1000.0

        print(f"Distance d={d} (qubits={lattice.num_data_qubits}, stabilizers={len(lattice.stabilizers)}):")
        print(f"  MWPM Latency:       {mwpm_latency:.3f} ms / decode")
        print(f"  Union-Find Latency: {uf_latency:.3f} ms / decode")
        print(f"  UF Speedup:         {mwpm_latency / max(uf_latency, 1e-6):.2f}x")

if __name__ == "__main__":
    benchmark_decoders()
