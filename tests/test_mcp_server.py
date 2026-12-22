"""Tests for the MCP QEC server tools and stdio dispatch."""

import io
import json
from unittest.mock import patch

import pytest

from quantum_surface_code.mcp_server import (
    MAX_DISTANCE,
    MAX_TRIALS,
    list_tools,
    qec_decode_syndrome,
    qec_init_lattice,
    qec_inject_noise,
    qec_measure_syndrome,
    qec_run_simulation,
    run_server,
)
from quantum_surface_code.simulation import SurfaceCodeMonteCarloSimulator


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


def test_mcp_run_simulation_with_measurement_errors() -> None:
    res = qec_run_simulation(
        distance=3, physical_error_rate=0.01, trials=300, seed=1, p_meas=0.3
    )
    direct = SurfaceCodeMonteCarloSimulator(distance=3).run_simulation(
        physical_error_rate=0.01, trials=300, p_meas=0.3, seed=1
    )
    assert res["p_meas"] == 0.3
    assert res["logical_errors"] == direct.logical_errors
    # The readout errors must reach the simulation, not be dropped on the way.
    clean = qec_run_simulation(distance=3, physical_error_rate=0.01, trials=300, seed=1)
    assert res["logical_errors"] > clean["logical_errors"]

    with pytest.raises(ValueError, match="Measurement error probability"):
        qec_run_simulation(distance=3, trials=1, p_meas=1.5)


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


def _run(*messages: object) -> list[dict]:
    data = "".join(json.dumps(m) + "\n" for m in messages)
    stdout_mock = io.StringIO()
    with patch("sys.stdin", io.StringIO(data)), patch("sys.stdout", stdout_mock):
        run_server()
    return [json.loads(line) for line in stdout_mock.getvalue().splitlines() if line.strip()]


def test_mcp_handshake_and_tools_call() -> None:
    init = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {}},
    }
    initialized = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    listing = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
    call = {
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {"name": "qec_init_lattice", "arguments": {"distance": 3}},
    }
    responses = _run(init, initialized, listing, call)

    # The notification gets no response.
    assert [r["id"] for r in responses] == [1, 2, 3]
    assert responses[0]["result"]["protocolVersion"] == "2025-06-18"
    assert "tools" in responses[0]["result"]["capabilities"]

    tools = {t["name"]: t for t in responses[1]["result"]["tools"]}
    schema = tools["qec_decode_syndrome"]["inputSchema"]
    assert schema["type"] == "object"
    assert schema["properties"]["x_defects"]["items"] == {"type": "integer"}
    assert schema["properties"]["decoder_type"]["default"] == "MWPM"

    result = responses[2]["result"]
    assert result["isError"] is False
    assert result["structuredContent"]["num_data_qubits"] == 9
    assert json.loads(result["content"][0]["text"])["distance"] == 3


def test_mcp_tools_call_errors() -> None:
    bad_decoder = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "qec_decode_syndrome", "arguments": {"decoder_type": "blossomv"}},
    }
    unknown_tool = {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "x"}}
    responses = _run(bad_decoder, unknown_tool)
    assert responses[0]["result"]["isError"] is True
    assert "Unknown decoder_type" in responses[0]["result"]["content"][0]["text"]
    assert responses[1]["error"]["code"] == -32602


def test_mcp_unknown_protocol_version_gets_server_version() -> None:
    init = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "1999"},
    }
    assert _run(init)[0]["result"]["protocolVersion"] == "2025-06-18"


def test_mcp_parse_error_and_notifications() -> None:
    stdout_mock = io.StringIO()
    data = "not json\n" + json.dumps({"jsonrpc": "2.0", "method": "qec_init_lattice"}) + "\n"
    with patch("sys.stdin", io.StringIO(data)), patch("sys.stdout", stdout_mock):
        run_server()
    lines = [json.loads(x) for x in stdout_mock.getvalue().splitlines() if x.strip()]
    assert len(lines) == 1
    assert lines[0]["error"]["code"] == -32700


def test_serve_keeps_stdout_for_json_rpc() -> None:
    from click.testing import CliRunner

    from quantum_surface_code.cli import main

    req = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    result = CliRunner().invoke(main, ["serve"], input=json.dumps(req) + "\n")
    assert result.exit_code == 0
    assert [json.loads(x) for x in result.stdout.splitlines()] == [
        {"jsonrpc": "2.0", "result": {}, "id": 1}
    ]


def test_mcp_decode_rejects_defects_of_the_wrong_type() -> None:
    # At distance 3, stabilizer 0 is an X check, so it cannot be a Z defect.
    with pytest.raises(ValueError, match="z_defects entry 0 is not one of the Z-stabilizer ids"):
        qec_decode_syndrome(distance=3, z_defects=[0])
    with pytest.raises(ValueError, match="x_defects entry 1 is not one of the X-stabilizer ids"):
        qec_decode_syndrome(distance=3, x_defects=[1], decoder_type="uf")


def test_mcp_decode_rejects_unknown_and_repeated_defects() -> None:
    with pytest.raises(ValueError, match="z_defects entry 99 is not one of the Z-stabilizer ids"):
        qec_decode_syndrome(distance=3, z_defects=[99])
    with pytest.raises(ValueError, match="more than once"):
        qec_decode_syndrome(distance=3, z_defects=[1, 1])


def test_mcp_measure_rejects_bad_qubits_and_operators() -> None:
    for bad in ("9", "-1"):
        with pytest.raises(ValueError, match="out of range"):
            qec_measure_syndrome(distance=3, errors={bad: "X"})
    with pytest.raises(ValueError, match="Unknown Pauli operator 'Q'"):
        qec_measure_syndrome(distance=3, errors={"1": "Q"})


def test_mcp_tools_call_reports_bad_defects_as_tool_error() -> None:
    (resp,) = _run(
        {
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"name": "qec_decode_syndrome", "arguments": {"z_defects": [0]}},
            "id": 1,
        }
    )
    assert resp["result"]["isError"] is True
    assert "not one of the Z-stabilizer ids" in resp["result"]["content"][0]["text"]


def test_tools_refuse_oversized_requests() -> None:
    """Distance and trial counts are capped so one call cannot stall the server."""
    too_far = MAX_DISTANCE + 2
    for call in (
        lambda: qec_init_lattice(distance=too_far),
        lambda: qec_inject_noise(distance=too_far),
        lambda: qec_measure_syndrome(distance=too_far),
        lambda: qec_decode_syndrome(distance=too_far),
        lambda: qec_run_simulation(distance=too_far, trials=1),
    ):
        with pytest.raises(ValueError, match="at most"):
            call()
    with pytest.raises(ValueError, match="at most"):
        qec_run_simulation(distance=3, trials=MAX_TRIALS + 1)

    assert qec_init_lattice(distance=MAX_DISTANCE)["distance"] == MAX_DISTANCE


def test_input_schema_states_the_caps() -> None:
    schemas = {tool["name"]: tool["inputSchema"] for tool in list_tools()}
    sim = schemas["qec_run_simulation"]["properties"]
    assert sim["distance"]["maximum"] == MAX_DISTANCE
    assert sim["trials"] == {"type": "integer", "default": 50, "minimum": 1, "maximum": MAX_TRIALS}


def test_input_schema_bounds_every_probability() -> None:
    schemas = {tool["name"]: tool["inputSchema"]["properties"] for tool in list_tools()}
    probabilities = [
        schemas["qec_inject_noise"]["p_x"],
        schemas["qec_inject_noise"]["p_y"],
        schemas["qec_inject_noise"]["p_z"],
        schemas["qec_run_simulation"]["physical_error_rate"],
        schemas["qec_run_simulation"]["p_meas"],
    ]
    for prop in probabilities:
        assert prop["type"] == "number"
        assert (prop["minimum"], prop["maximum"]) == (0.0, 1.0)


def test_tools_explain_a_non_integer_distance_or_trial_count() -> None:
    """JSON numbers such as 5.0 must fail with a message that names the parameter."""
    with pytest.raises(TypeError, match="Code distance d must be an odd integer"):
        qec_init_lattice(distance=5.0)
    with pytest.raises(TypeError, match="Trials must be a positive integer"):
        qec_run_simulation(distance=3, trials=5.0)


def test_tools_name_a_negative_seed() -> None:
    schemas = {tool["name"]: tool["inputSchema"]["properties"] for tool in list_tools()}
    for name in ("qec_inject_noise", "qec_run_simulation"):
        assert schemas[name]["seed"] == {"type": ["integer", "null"], "minimum": 0, "default": None}
    with pytest.raises(ValueError, match="seed must be an integer >= 0, got -1"):
        qec_inject_noise(distance=3, seed=-1)
    with pytest.raises(ValueError, match="seed must be an integer >= 0, got -3"):
        qec_run_simulation(distance=3, trials=1, seed=-3)


@pytest.mark.parametrize(
    "bad", [0, 1, False, "0", {"0": 1}], ids=["zero", "one", "false", "string", "object"]
)
def test_mcp_decode_rejects_defects_that_are_not_a_list(bad: object) -> None:
    # A bare 0 used to be read as an empty list, so defect 0 was silently dropped.
    with pytest.raises(TypeError, match="x_defects must be a list of stabilizer ids"):
        qec_decode_syndrome(distance=3, x_defects=bad)
    with pytest.raises(TypeError, match="z_defects must be a list of stabilizer ids"):
        qec_decode_syndrome(distance=3, z_defects=bad, decoder_type="uf")
    assert qec_decode_syndrome(distance=3, x_defects=None)["z_corrections"] == []
    assert qec_decode_syndrome(distance=3, x_defects=(0,))["z_corrections"] == [0]


@pytest.mark.parametrize("bad", [["4"], [], "4", 0], ids=["list", "empty_list", "string", "zero"])
def test_mcp_measure_rejects_errors_that_are_not_an_object(bad: object) -> None:
    with pytest.raises(TypeError, match="errors must be an object"):
        qec_measure_syndrome(distance=3, errors=bad)
    assert qec_measure_syndrome(distance=3, errors={})["total_defects"] == 0


def test_stdio_server_reads_utf8_whatever_the_locale_encoding() -> None:
    """MCP messages are UTF-8 even where stdin defaults to another code page."""
    accented = "r\u00e9q-1"  # "e" with an acute accent
    polish = "\u0141\u00f3d\u017a"  # starts with L stroke, UTF-8 bytes C5 81
    raw = b"\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": accented, "method": "ping"}, ensure_ascii=False)
            .encode(),
            b'{"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {"x": "\xff"}}',
            json.dumps({"jsonrpc": "2.0", "id": polish, "method": "ping"}, ensure_ascii=False)
            .encode(),
        ]
    )
    # cp1252, a usual Windows stdin encoding, has no character for byte 0x81.
    stdin = io.TextIOWrapper(io.BytesIO(raw + b"\n"), encoding="cp1252")
    stdout = io.StringIO()
    with patch("sys.stdin", stdin), patch("sys.stdout", stdout):
        run_server()
    replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert replies == [
        {"jsonrpc": "2.0", "result": {}, "id": accented},
        {"jsonrpc": "2.0", "error": {"code": -32700, "message": "Parse error"}, "id": None},
        {"jsonrpc": "2.0", "result": {}, "id": polish},
    ]
