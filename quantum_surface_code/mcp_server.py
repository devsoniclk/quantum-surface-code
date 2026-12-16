"""JSON-RPC 2.0 stdio FastMCP server exposing QEC tools for autonomous AI agents."""

from __future__ import annotations

import json
import sys
from typing import Any

from quantum_surface_code.decoders.base import BaseDecoder
from quantum_surface_code.decoders.mwpm import MinimumWeightPerfectMatchingDecoder
from quantum_surface_code.decoders.union_find import UnionFindDecoder
from quantum_surface_code.lattice import RotatedSurfaceCodeLattice
from quantum_surface_code.models import PauliOp, SyndromePattern
from quantum_surface_code.noise import PauliNoiseModel
from quantum_surface_code.simulation import SurfaceCodeMonteCarloSimulator
from quantum_surface_code.syndrome import SyndromeMeasurementEngine



_DECODERS: dict[str, type[BaseDecoder]] = {
    "mwpm": MinimumWeightPerfectMatchingDecoder,
    "unionfind": UnionFindDecoder,
    "uf": UnionFindDecoder,
}


def _decoder_cls(decoder_type: str) -> type[BaseDecoder]:
    """Map a decoder name to its class, rejecting names it doesn't know."""
    key = decoder_type.lower().replace("_", "").replace("-", "")
    try:
        return _DECODERS[key]
    except KeyError:
        raise ValueError(
            f"Unknown decoder_type {decoder_type!r}; use 'MWPM' or 'UnionFind'"
        ) from None


def qec_init_lattice(distance: int = 3) -> dict[str, Any]:
    """Initialize a 2D rotated surface code lattice and return topology metadata."""
    lattice = RotatedSurfaceCodeLattice(distance=distance)
    return {
        "distance": lattice.distance,
        "num_data_qubits": lattice.num_data_qubits,
        "total_stabilizers": len(lattice.stabilizers),
        "num_x_stabilizers": len(lattice.x_stabilizers),
        "num_z_stabilizers": len(lattice.z_stabilizers),
        "logical_x_qubits": lattice.logical_x_qubits,
        "logical_z_qubits": lattice.logical_z_qubits,
        "ascii_representation": lattice.render_ascii(),
    }


def qec_inject_noise(
    distance: int = 3,
    p_x: float = 0.01,
    p_z: float = 0.01,
    p_y: float = 0.0,
    seed: int | None = None,
) -> dict[str, Any]:
    """Sample stochastic Pauli noise across the surface code data qubits."""
    lattice = RotatedSurfaceCodeLattice(distance=distance)
    noise_model = PauliNoiseModel(p_x=p_x, p_y=p_y, p_z=p_z, seed=seed)
    errors = noise_model.sample_error(lattice.num_data_qubits)
    return {
        "num_errors": len(errors),
        "errors": {int(q): op.name for q, op in errors.items()},
    }


def qec_measure_syndrome(distance: int = 3, errors: dict[str, str] | None = None) -> dict[str, Any]:
    """Measure stabilizer syndrome checks given a dictionary of Pauli errors."""
    lattice = RotatedSurfaceCodeLattice(distance=distance)
    engine = SyndromeMeasurementEngine(lattice)

    parsed_errors: dict[int, PauliOp] = {}
    if errors:
        for q_str, op_str in errors.items():
            parsed_errors[int(q_str)] = PauliOp[op_str.upper()]

    syndrome = engine.measure(parsed_errors)
    return {
        "distance": syndrome.distance,
        "total_defects": syndrome.total_defects,
        "x_defects": syndrome.x_defects,
        "z_defects": syndrome.z_defects,
        "raw_syndrome": syndrome.raw_syndrome,
    }


def qec_decode_syndrome(
    distance: int = 3,
    x_defects: list[int] | None = None,
    z_defects: list[int] | None = None,
    decoder_type: str = "MWPM",
) -> dict[str, Any]:
    """Decode syndrome defects and calculate optimal Pauli recovery operators."""
    lattice = RotatedSurfaceCodeLattice(distance=distance)
    syndrome = SyndromePattern(
        distance=distance,
        x_defects=x_defects or [],
        z_defects=z_defects or [],
    )

    decoder = _decoder_cls(decoder_type)(lattice)

    result = decoder.decode(syndrome)
    return {
        "decoder_type": result.decoder_type,
        "execution_time_ms": result.execution_time_ms,
        "x_corrections": result.x_corrections,
        "z_corrections": result.z_corrections,
        "matched_pairs": result.matched_pairs,
    }


def qec_run_simulation(
    distance: int = 3,
    physical_error_rate: float = 0.01,
    trials: int = 50,
    decoder_type: str = "MWPM",
    seed: int | None = None,
) -> dict[str, Any]:
    """Execute a Monte Carlo simulation measuring logical error suppression."""
    decoder_cls = _decoder_cls(decoder_type)
    sim = SurfaceCodeMonteCarloSimulator(distance=distance, decoder_cls=decoder_cls)
    res = sim.run_simulation(physical_error_rate=physical_error_rate, trials=trials, seed=seed)
    return {
        "distance": res.distance,
        "physical_error_rate": res.physical_error_rate,
        "total_trials": res.total_trials,
        "logical_errors": res.logical_errors,
        "logical_error_rate": res.logical_error_rate,
        "std_error": res.std_error,
        "elapsed_seconds": res.elapsed_seconds,
        "decoder_type": res.decoder_type,
    }


TOOLS = {
    "qec_init_lattice": qec_init_lattice,
    "qec_inject_noise": qec_inject_noise,
    "qec_measure_syndrome": qec_measure_syndrome,
    "qec_decode_syndrome": qec_decode_syndrome,
    "qec_run_simulation": qec_run_simulation,
}


def run_server() -> None:
    """Run JSON-RPC 2.0 stdio server handling tool requests."""
    for line in sys.stdin:
        if not line.strip():
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            method = req.get("method")
            params = req.get("params", {})

            if method == "tools/list":
                tools_list = [
                    {"name": k, "description": v.__doc__}
                    for k, v in TOOLS.items()
                ]
                resp = {"jsonrpc": "2.0", "result": {"tools": tools_list}, "id": req_id}
            elif method in TOOLS:
                tool_func = TOOLS[method]
                result = tool_func(**params)
                resp = {"jsonrpc": "2.0", "result": result, "id": req_id}
            else:
                resp = {
                    "jsonrpc": "2.0",
                    "error": {"code": -32601, "message": f"Method {method} not found"},
                    "id": req_id,
                }
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
        except Exception as err:  # noqa: BLE001
            err_resp = {
                "jsonrpc": "2.0",
                "error": {"code": -32000, "message": str(err)},
                "id": req_id,
            }
            sys.stdout.write(json.dumps(err_resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    run_server()
