"""Tests for FastMCP QEC server tools and stdio dispatch."""

import io
import json
from unittest.mock import patch

import pytest

from quantum_surface_code.mcp_server import (
    qec_decode_syndrome,
    qec_init_lattice,
    qec_inject_noise,
    qec_measure_syndrome,
    qec_run_simulation,
    run_server,
)


def test_mcp_init_lattice() -> None:
    data = qec_init_lattice(distance=3)
    assert data["distance"] == 3
    assert data["num_data_qubits"] == 9
    assert data["total_stabilizers"] == 8
    assert "ascii_representation" in data


def test_mcp_inject_noise() -> None:
    data = qec_inject_noise(distance=3, p_x=0.5, p_z=0.0, seed=42)
    assert "num_errors" in data
    assert "errors" in data


def test_mcp_measure_and_decode() -> None:
    # Error on qubit 4
    meas = qec_measure_syndrome(distance=3, errors={"4": "X"})
    assert meas["total_defects"] > 0

    decoded = qec_decode_syndrome(
        distance=3,
        x_defects=meas["x_defects"],
        z_defects=meas["z_defects"],
        decoder_type="MWPM",
    )
    assert decoded["decoder_type"] == "MWPM"
    assert "x_corrections" in decoded
    assert "z_corrections" in decoded

    # Decode with UnionFind
    decoded_uf = qec_decode_syndrome(
        distance=3,
        x_defects=meas["x_defects"],
        z_defects=meas["z_defects"],
        decoder_type="UnionFind",
    )
    assert decoded_uf["decoder_type"] == "UnionFind"


def test_mcp_run_simulation() -> None:
    res = qec_run_simulation(distance=3, physical_error_rate=0.005, trials=10, seed=42)
    assert res["distance"] == 3
    assert res["total_trials"] == 10
    assert 0.0 <= res["logical_error_rate"] <= 1.0


def test_mcp_stdio_dispatch() -> None:
    req = {
        "jsonrpc": "2.0",
        "method": "qec_init_lattice",
        "params": {"distance": 3},
        "id": 1,
    }
    tools_req = {
        "jsonrpc": "2.0",
        "method": "tools/list",
        "params": {},
        "id": 2,
    }
    unknown_req = {
        "jsonrpc": "2.0",
        "method": "unknown_tool",
        "params": {},
        "id": 3,
    }

    input_data = f"{json.dumps(req)}\n{json.dumps(tools_req)}\n{json.dumps(unknown_req)}\n\n"
    stdin_mock = io.StringIO(input_data)
    stdout_mock = io.StringIO()

    with patch("sys.stdin", stdin_mock), patch("sys.stdout", stdout_mock):
        run_server()

    output = stdout_mock.getvalue()
    lines = [json.loads(line) for line in output.strip().split("\n") if line.strip()]
    assert len(lines) == 3
    assert lines[0]["id"] == 1
    assert "result" in lines[0]
    assert lines[1]["id"] == 2
    assert "tools" in lines[1]["result"]
    assert lines[2]["id"] == 3
    assert "error" in lines[2]


def test_mcp_decoder_names() -> None:
    meas = qec_measure_syndrome(distance=3, errors={"4": "X"})
    for name in ("UnionFind", "union_find", "union-find", "uf"):
        decoded = qec_decode_syndrome(
            distance=3, x_defects=meas["x_defects"], z_defects=meas["z_defects"], decoder_type=name
        )
        assert decoded["decoder_type"] != "MWPM", name


def test_mcp_unknown_decoder_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown decoder_type"):
        qec_decode_syndrome(distance=3, decoder_type="blossomv")
    with pytest.raises(ValueError, match="Unknown decoder_type"):
        qec_run_simulation(distance=3, trials=1, decoder_type="blossomv")


def test_mcp_tool_error_keeps_request_id() -> None:
    req = {
        "jsonrpc": "2.0",
        "method": "qec_decode_syndrome",
        "params": {"decoder_type": "blossomv"},
        "id": 7,
    }
    stdout_mock = io.StringIO()
    with patch("sys.stdin", io.StringIO(json.dumps(req) + "\n")), patch("sys.stdout", stdout_mock):
        run_server()
    resp = json.loads(stdout_mock.getvalue())
    assert resp["id"] == 7
    assert "Unknown decoder_type" in resp["error"]["message"]
