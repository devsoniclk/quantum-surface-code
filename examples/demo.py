from quantum_surface_code import (
    MinimumWeightPerfectMatchingDecoder,
    PauliOp,
    RotatedSurfaceCodeLattice,
    SurfaceCodeMonteCarloSimulator,
    SyndromeMeasurementEngine,
    UnionFindDecoder,
)


def run_demo():
    print("=== 2D Rotated Surface Code QEC Demo ===")
    lattice = RotatedSurfaceCodeLattice(distance=3)
    print(f"Distance: {lattice.distance}, Data Qubits: {lattice.num_data_qubits}")
    print(f"Stabilizers: {len(lattice.stabilizers)} ({len(lattice.x_stabilizers)} X, {len(lattice.z_stabilizers)} Z)")

    # Inject single physical error
    engine = SyndromeMeasurementEngine(lattice)
    errors = {4: PauliOp.X}
    print(f"\nInjected physical error: {errors}")

    syndrome = engine.measure(errors)
    print(f"Measured syndrome defects: Z-defects={syndrome.z_defects}, X-defects={syndrome.x_defects}")

    # MWPM Decode
    mwpm = MinimumWeightPerfectMatchingDecoder(lattice)
    res_mwpm = mwpm.decode(syndrome)
    print(f"MWPM Corrections: X={res_mwpm.x_corrections}, Z={res_mwpm.z_corrections} ({res_mwpm.execution_time_ms:.2f} ms)")

    # Union-Find Decode
    uf = UnionFindDecoder(lattice)
    res_uf = uf.decode(syndrome)
    print(f"Union-Find Corrections: X={res_uf.x_corrections}, Z={res_uf.z_corrections} ({res_uf.execution_time_ms:.2f} ms)")

    # Quick Monte Carlo simulation
    sim = SurfaceCodeMonteCarloSimulator(distance=3, decoder_cls=MinimumWeightPerfectMatchingDecoder)
    sim_res = sim.run_simulation(physical_error_rate=0.005, trials=50, seed=42)
    print(f"\nSimulation (p=0.005, 50 trials): Logical Error Rate = {sim_res.logical_error_rate:.4f}")

if __name__ == "__main__":
    run_demo()
