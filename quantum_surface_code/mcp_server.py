"""MCP (Model Context Protocol) stdio server exposing QEC tools for AI agents.

Speaks the MCP handshake (initialize, notifications/initialized, ping) plus
tools/list and tools/call over newline-delimited JSON-RPC 2.0. For backward
compatibility, a tool can also be called directly by using its name as the
method.
"""

from __future__ import annotations

import inspect
import json
import sys
import types
import typing
from collections.abc import Iterator
from typing import Any

from quantum_surface_code.decoders.base import BaseDecoder
from quantum_surface_code.decoders.mwpm import MinimumWeightPerfectMatchingDecoder
from quantum_surface_code.decoders.union_find import UnionFindDecoder
from quantum_surface_code.lattice import RotatedSurfaceCodeLattice
from quantum_surface_code.models import PauliOp, StabilizerType, SyndromePattern
from quantum_surface_code.noise import PauliNoiseModel
from quantum_surface_code.simulation import SurfaceCodeMonteCarloSimulator
from quantum_surface_code.syndrome import SyndromeMeasurementEngine

_DECODERS: dict[str, type[BaseDecoder]] = {
    "mwpm": MinimumWeightPerfectMatchingDecoder,
    "unionfind": UnionFindDecoder,
    "uf": UnionFindDecoder,
}


# Upper bounds on what one tool call may ask for. Decoding grows steeply with
# the distance and a simulation runs every trial in the server process, so an
# agent's typo must not be able to stall it.
MAX_DISTANCE = 25
MAX_TRIALS = 10_000


def _check_distance(distance: int) -> int:
    if isinstance(distance, int) and not isinstance(distance, bool) and distance > MAX_DISTANCE:
        raise ValueError(f"distance must be at most {MAX_DISTANCE} over MCP, got {distance}")
    return distance


def _lattice(distance: int) -> RotatedSurfaceCodeLattice:
    """Build the lattice for a tool call, refusing distances above ``MAX_DISTANCE``."""
    return RotatedSurfaceCodeLattice(distance=_check_distance(distance))


def _decoder_cls(decoder_type: str) -> type[BaseDecoder]:
    """Map a decoder name to its class, rejecting names it doesn't know."""
    key = decoder_type.lower().replace("_", "").replace("-", "")
    try:
        return _DECODERS[key]
    except KeyError:
        raise ValueError(
            f"Unknown decoder_type {decoder_type!r}; use 'MWPM' or 'UnionFind'"
        ) from None


def _checked_defects(
    lattice: RotatedSurfaceCodeLattice, defects: list[int] | None, stab_type: StabilizerType
) -> list[int]:
    """Return ``defects`` sorted, rejecting ids that are not distinct checks of ``stab_type``."""
    field = "x_defects" if stab_type == StabilizerType.X else "z_defects"
    if defects is None:
        defects = []
    if not isinstance(defects, (list, tuple)):
        # A bare 0 or false would otherwise read as "no defects" and decode to nothing.
        raise TypeError(
            f"{field} must be a list of stabilizer ids, got {defects!r} of type "
            f"{type(defects).__name__}"
        )
    ids = list(defects)
    for s_id in ids:
        stab = lattice.stabilizers.get(s_id) if isinstance(s_id, int) and not isinstance(s_id, bool) else None
        if stab is None or stab.stab_type != stab_type:
            valid = sorted(s.id for s in lattice.stabilizers.values() if s.stab_type == stab_type)
            raise ValueError(
                f"{field} entry {s_id!r} is not one of the {stab_type.value}-stabilizer ids "
                f"at distance {lattice.distance}: {valid}"
            )
    if len(set(ids)) != len(ids):
        raise ValueError(f"{field} lists the same stabilizer more than once: {ids}")
    return sorted(ids)


def qec_init_lattice(distance: int = 3) -> dict[str, Any]:
    """Initialize a 2D rotated surface code lattice and return topology metadata."""
    lattice = _lattice(distance)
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
    lattice = _lattice(distance)
    noise_model = PauliNoiseModel(p_x=p_x, p_y=p_y, p_z=p_z, seed=seed)
    errors = noise_model.sample_error(lattice.num_data_qubits)
    return {
        "num_errors": len(errors),
        "errors": {int(q): op.name for q, op in errors.items()},
    }


def qec_measure_syndrome(distance: int = 3, errors: dict[str, str] | None = None) -> dict[str, Any]:
    """Measure stabilizer syndrome checks given a dictionary of Pauli errors."""
    lattice = _lattice(distance)
    engine = SyndromeMeasurementEngine(lattice)

    parsed_errors: dict[int, PauliOp] = {}
    if errors is not None and not isinstance(errors, dict):
        raise TypeError(
            f"errors must be an object mapping qubit indices to Pauli names, got {errors!r} "
            f"of type {type(errors).__name__}"
        )
    if errors:
        for q_str, op_str in errors.items():
            try:
                q = int(q_str)
            except ValueError:
                raise ValueError(f"Qubit index {q_str!r} is not an integer") from None
            if not 0 <= q < lattice.num_data_qubits:
                raise ValueError(
                    f"Qubit index {q} is out of range for distance {distance} "
                    f"(valid indices are 0 to {lattice.num_data_qubits - 1})"
                )
            try:
                parsed_errors[q] = PauliOp[str(op_str).upper()]
            except KeyError:
                raise ValueError(
                    f"Unknown Pauli operator {op_str!r} on qubit {q}; use I, X, Y or Z"
                ) from None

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
    lattice = _lattice(distance)
    syndrome = SyndromePattern(
        distance=distance,
        x_defects=_checked_defects(lattice, x_defects, StabilizerType.X),
        z_defects=_checked_defects(lattice, z_defects, StabilizerType.Z),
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
    p_meas: float = 0.0,
) -> dict[str, Any]:
    """Execute a Monte Carlo simulation measuring logical error suppression.

    ``p_meas`` is the probability that each stabilizer readout is flipped.
    """
    if isinstance(trials, int) and trials > MAX_TRIALS:
        raise ValueError(f"trials must be at most {MAX_TRIALS} over MCP, got {trials}")
    decoder_cls = _decoder_cls(decoder_type)
    sim = SurfaceCodeMonteCarloSimulator(
        distance=_check_distance(distance), decoder_cls=decoder_cls
    )
    res = sim.run_simulation(
        physical_error_rate=physical_error_rate, trials=trials, p_meas=p_meas, seed=seed
    )
    return {
        "distance": res.distance,
        "physical_error_rate": res.physical_error_rate,
        "p_meas": p_meas,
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


PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")
SERVER_INFO = {"name": "quantum-surface-code", "version": "0.1.0"}

_JSON_TYPES = {int: "integer", float: "number", str: "string", bool: "boolean"}


def _json_schema(annotation: Any) -> dict[str, Any]:
    """JSON Schema for one parameter type used by the tools above."""
    if annotation in _JSON_TYPES:
        return {"type": _JSON_TYPES[annotation]}
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin in (types.UnionType, typing.Union):
        inner = [a for a in args if a is not type(None)]
        schema = _json_schema(inner[0]) if len(inner) == 1 else {}
        if type(None) in args and "type" in schema:
            schema = {**schema, "type": [schema["type"], "null"]}
        return schema
    if origin is list:
        return {"type": "array", "items": _json_schema(args[0])} if args else {"type": "array"}
    if origin is dict:
        value = _json_schema(args[1]) if len(args) == 2 else {}
        return {"type": "object", "additionalProperties": value}
    return {}


_PROBABILITY = {"minimum": 0.0, "maximum": 1.0}

_LIMITS: dict[str, dict[str, float]] = {
    "distance": {"minimum": 3, "maximum": MAX_DISTANCE},
    "trials": {"minimum": 1, "maximum": MAX_TRIALS},
    "seed": {"minimum": 0},
    "p_x": _PROBABILITY,
    "p_y": _PROBABILITY,
    "p_z": _PROBABILITY,
    "p_meas": _PROBABILITY,
    "physical_error_rate": _PROBABILITY,
}


def _input_schema(func: Any) -> dict[str, Any]:
    hints = typing.get_type_hints(func)
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, param in inspect.signature(func).parameters.items():
        prop = {**_json_schema(hints.get(name, Any)), **_LIMITS.get(name, {})}
        if param.default is inspect.Parameter.empty:
            required.append(name)
        else:
            prop["default"] = param.default
        properties[name] = prop
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    return schema


def list_tools() -> list[dict[str, Any]]:
    """MCP tool descriptors, with an input schema built from each signature."""
    return [
        {
            "name": name,
            "description": (func.__doc__ or "").strip(),
            "inputSchema": _input_schema(func),
        }
        for name, func in TOOLS.items()
    ]


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "error": {"code": code, "message": message}, "id": req_id}


def _call_tool(params: dict[str, Any]) -> dict[str, Any]:
    """Run a tools/call request; tool failures come back as isError results."""
    func = TOOLS[params["name"]]
    arguments = params.get("arguments") or {}
    try:
        output = func(**arguments)
    except Exception as err:  # noqa: BLE001
        return {"content": [{"type": "text", "text": f"Error: {err}"}], "isError": True}
    return {
        "content": [{"type": "text", "text": json.dumps(output)}],
        "structuredContent": output,
        "isError": False,
    }


def handle_request(req: Any) -> dict[str, Any] | None:
    """Answer one JSON-RPC message. Returns None for notifications."""
    if not isinstance(req, dict):
        return _error(None, -32600, "Invalid Request")
    req_id = req.get("id")
    is_notification = "id" not in req
    method = req.get("method")
    params = req.get("params")
    if params is None:
        params = {}
    if not isinstance(method, str) or not isinstance(params, dict):
        return None if is_notification else _error(req_id, -32600, "Invalid Request")

    try:
        if method == "initialize":
            requested = params.get("protocolVersion")
            version = (
                requested if requested in SUPPORTED_PROTOCOL_VERSIONS else PROTOCOL_VERSION
            )
            result: Any = {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
            }
        elif method.startswith("notifications/"):
            return None
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": list_tools()}
        elif method == "tools/call":
            name = params.get("name")
            if name not in TOOLS:
                raise _RpcError(-32602, f"Unknown tool: {name}")
            if not isinstance(params.get("arguments") or {}, dict):
                raise _RpcError(-32602, "arguments must be an object")
            result = _call_tool(params)
        elif method in TOOLS:
            result = TOOLS[method](**params)
        else:
            raise _RpcError(-32601, f"Method {method} not found")
    except _RpcError as err:
        return None if is_notification else _error(req_id, err.code, str(err))
    except Exception as err:  # noqa: BLE001
        return None if is_notification else _error(req_id, -32000, str(err))

    if is_notification:
        return None
    return {"jsonrpc": "2.0", "result": result, "id": req_id}


def _stdin_lines() -> Iterator[str | None]:
    """Yield each stdin line decoded as UTF-8, or None for a line that is not UTF-8.

    MCP messages are UTF-8, but ``sys.stdin`` decodes with the locale's encoding
    (the ANSI code page on Windows), which garbles non-ASCII text or stops the
    server on a byte the code page lacks. Read the bytes and decode them here.
    """
    buffer = getattr(sys.stdin, "buffer", None)
    if buffer is None:  # a plain text stream such as io.StringIO
        yield from sys.stdin
        return
    for raw in buffer:
        try:
            yield raw.decode("utf-8")
        except UnicodeDecodeError:
            yield None


def run_server() -> None:
    """Run the MCP stdio server: one JSON-RPC message per line."""
    for line in _stdin_lines():
        resp: dict[str, Any] | None
        if line is None:
            resp = _error(None, -32700, "Parse error")
        elif not line.strip():
            continue
        else:
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                resp = _error(None, -32700, "Parse error")
            else:
                resp = handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    run_server()
