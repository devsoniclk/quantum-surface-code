# quantum-surface-code

**Fault-Tolerant 2D Rotated Surface Code Syndrome Decoder with Blossom MWPM & Linear-Time Union-Find Clustering**

[![CI](https://github.com/devsoniclk/quantum-surface-code/actions/workflows/ci.yml/badge.svg)](https://github.com/devsoniclk/quantum-surface-code/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Coverage](https://img.shields.io/badge/coverage-97%25-brightgreen.svg)](tests/)

---

## 1. Problem Statement

Fault-tolerant quantum computing relies on Quantum Error Correction (QEC) to protect fragile quantum information from environmental decoherence and gate infidelities. Among planar QEC architectures, the **2D Rotated Surface Code** is the leading paradigm adopted by superconducting and trapped-ion roadmaps due to its 2D nearest-neighbor spatial connectivity and relatively high fault-tolerance threshold (~1%).

However, practical QEC decoding faces critical challenges:
1. **Real-Time Latency Budgets**: Superconducting qubit measurement cycles operate on microsecond scales (~200–1000 ns). High-complexity classical matching decoders can introduce decoding backlog.
2. **Dual-Model Trade-offs**: Graph-based Blossom Minimum-Weight Perfect Matching (MWPM) achieves near-optimal error suppression thresholds but scales cubically $O(V^3)$. Linear-time cluster peeling decoders (Union-Find) operate in $O(V \alpha(V))$ but require careful boundary collision tracking.
3. **Agentic Tooling Absence**: Autonomous quantum compilation engines and AI co-design agents lack zero-dependency, standardized MCP interfaces for real-time syndrome inspection, Pauli noise sampling, and threshold benchmarking.

`quantum-surface-code` is a standalone, production-ready Python QEC engine implementing scalable 2D rotated surface code topologies, stabilizer syndrome extraction, dual decoders (Edmonds Blossom MWPM and Delfosse-Nickerson Union-Find), and Monte Carlo threshold simulators.

---

## 2. Architecture & Algorithmic Design

```mermaid
flowchart TD
    Data[Physical Data Qubits: d x d grid] --> Noise[Pauli Noise Injection Channel: X, Y, Z, Meas]
    Noise --> Syndrome[Stabilizer Syndrome Measurement Engine]
    Syndrome --> XDefects[X-Stabilizer Defects: Z-Errors]
    Syndrome --> ZDefects[Z-Stabilizer Defects: X-Errors]
    
    subgraph Decoders[Dual Decoder Engine]
        MWPM[Blossom MWPM Decoder\nComplete Graph + Virtual Boundary Mirroring]
        UF[Union-Find Peeling Decoder\nO-V-alpha-V Cluster Growth & Forest Peeling]
    end
    
    XDefects --> MWPM
    ZDefects --> MWPM
    XDefects --> UF
    ZDefects --> UF
    
    MWPM --> RecOps[Pauli Recovery Chains: C_X, C_Z]
    UF --> RecOps
    RecOps --> Residual[Residual Commutation & Logical Qubit Verification]
```

### Core Components

1. **2D Rotated Surface Code Lattice (`lattice.py`)**:
   - Supports arbitrary odd distance $d \ge 3$.
   - Physical data qubits: $n = d^2$.
   - Stabilizer generators: $d^2 - 1$ total ($(d^2-1)/2$ X-type and $(d^2-1)/2$ Z-type).
   - Validated commutation invariants: all $X$ and $Z$ stabilizers share 0 or 2 data qubits.
   - Exact logical operators: row-0 $X_L$ and col-0 $Z_L$ anti-commute with odd overlap 1.

2. **Minimum-Weight Perfect Matching Decoder (`decoders/mwpm.py`)**:
   - Reduces syndrome defect pairing to maximum-cardinality minimum-weight matching.
   - Integrates virtual boundary mirror nodes with 0-weight cross-boundary edges to model open topological borders.

3. **Linear-Time Union-Find Peeling Decoder (`decoders/union_find.py`)**:
   - Implements Delfosse & Nickerson (2021) cluster growth with Disjoint Set Union (DSU).
   - Performs spanning forest tree peeling to eliminate syndrome defects in almost linear time.

4. **MCP Server for AI Agents (`mcp_server.py`)**:
   - A dependency-free Model Context Protocol stdio server (initialize, tools/list with input schemas, tools/call) exposing tools (`qec_init_lattice`, `qec_inject_noise`, `qec_measure_syndrome`, `qec_decode_syndrome`, `qec_run_simulation`).

---

## 3. Installation

```bash
git clone https://github.com/devsoniclk/quantum-surface-code.git
cd quantum-surface-code

# Install dependencies using uv
uv sync
```

To install it as a command instead of working in a checkout:

```bash
pip install "git+https://github.com/devsoniclk/quantum-surface-code.git"
qec-decoder --help
```

---

## 4. Quick-Start Example

```python
from quantum_surface_code import (
    RotatedSurfaceCodeLattice,
    MinimumWeightPerfectMatchingDecoder,
    SyndromeMeasurementEngine,
    PauliOp,
)

# 1. Initialize distance-3 rotated surface code
lattice = RotatedSurfaceCodeLattice(distance=3)
engine = SyndromeMeasurementEngine(lattice)
decoder = MinimumWeightPerfectMatchingDecoder(lattice)

# 2. Inject a physical bit-flip error on central data qubit
physical_errors = {4: PauliOp.X}
syndrome = engine.measure(physical_errors)
print(f"Detected Z-defects: {syndrome.z_defects}")

# 3. Decode syndrome to find recovery operations
correction = decoder.decode(syndrome)
print(f"Calculated X-corrections: {correction.x_corrections}")

# 4. Verify logical qubit preservation
x_flip, z_flip = engine.evaluate_logical_error(
    physical_errors, correction.x_corrections, correction.z_corrections
)
assert not (x_flip or z_flip), "Logical qubit protected successfully!"
```

---

## 5. CLI Usage

The package provides the `qec-decoder` command-line tool:

```bash
# Inspect lattice structure and ASCII diagram
qec-decoder status --distance 3

# Inject noise and inspect measured stabilizer defects
qec-decoder syndrome --distance 3 --error-rate 0.02

# Run full error-correction cycle (MWPM or Union-Find)
qec-decoder decode --distance 5 --error-rate 0.01 --decoder mwpm
qec-decoder decode --distance 5 --error-rate 0.01 --decoder uf

# Run Monte Carlo threshold simulation
qec-decoder simulate --distance 3 --error-rate 0.01 --trials 100

# Add stabilizer readout errors to the simulation
qec-decoder simulate --distance 3 --error-rate 0.01 --meas-error-rate 0.01 --trials 100

# Benchmark MWPM vs Union-Find performance
qec-decoder benchmark --trials 50
```

---

## 6. MCP Tool Definitions

When integrated into autonomous agent environments (such as OpenBot or Claude Code), the package runs as an MCP stdio server via `qec-decoder serve`. Register that command with your MCP client; it answers the `initialize` handshake, lists each tool with a JSON input schema, and returns `tools/call` results as text plus `structuredContent`:

| Tool | Parameters | Description |
| :--- | :--- | :--- |
| `qec_init_lattice` | `distance: int` | Returns qubit and stabilizer counts, the logical X and Z supports, and an ASCII map |
| `qec_inject_noise` | `distance: int, p_x: float, p_z: float, p_y: float, seed: int \| null` | Generates stochastic Pauli errors |
| `qec_measure_syndrome` | `distance: int, errors: dict[str, str]` (qubit index to `"X"`, `"Y"`, `"Z"` or `"I"`) | Measures X/Z stabilizer syndrome eigenvalues |
| `qec_decode_syndrome` | `distance: int, x_defects: list[int], z_defects: list[int], decoder_type: str` (`"MWPM"` or `"UnionFind"`) | Decodes defects to recovery Pauli chains |
| `qec_run_simulation` | `distance: int, physical_error_rate: float, trials: int, decoder_type: str, seed: int \| null, p_meas: float` (readout error rate, default 0) | Measures logical error rate $P_L$ |

To keep one call from stalling the server, the tools accept a `distance` of at most 25 and `qec_run_simulation` at most 10,000 `trials`; the input schemas state both limits. The Python API and the CLI have no such cap.

The schemas also declare every probability parameter (`p_x`, `p_y`, `p_z`, `physical_error_rate` and `p_meas`) as a number from 0 to 1, so a client can catch an out of range rate before calling. The server still checks each rate, and that `p_x + p_y + p_z` is at most 1.

---

## 7. Comparative Feature Matrix

| Feature | quantum-surface-code | PyMatching (v2) | Academic QEC Scripts |
| :--- | :---: | :---: | :---: |
| **2D Rotated Planar Surface Code** | ✓ | — (General hypergraph) | Partial |
| **Blossom MWPM Decoder** | ✓ | ✓ | — |
| **Linear-Time Union-Find Decoder** | ✓ | — | — |
| **Built-in MCP Agent Server** | ✓ | — | — |
| **Interactive Terminal CLI & Visualizer** | ✓ | — | — |
| **Pure Python / Zero C++ Compilation** | ✓ | — | ✓ |
| **Automated Test Coverage** | ✓ (97%) | ✓ | — |

---

## 8. Running the tests

CI installs with `uv sync` and runs `uv run pytest`. That is the only setup in
which the coverage flags in `pyproject.toml` resolve, because `addopts` asks for
`pytest-cov` on every run:

```bash
uv sync
uv run pytest        # 118 tests, with the coverage report
```

Without uv, install the dev extras yourself:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e . pytest pytest-cov
pytest
```

`pip install -e .` alone installs enough to *use* the package, not to run the
suite: `pytest` then stops with `unrecognized arguments:
--cov=quantum_surface_code --cov-report=term-missing`. If you do not want the
coverage measurement, override `addopts` instead of installing pytest-cov:

```bash
pytest -o addopts=""
```

---

## 9. License

MIT License. Copyright (c) 2026 Lakshitha Dananjaya.
