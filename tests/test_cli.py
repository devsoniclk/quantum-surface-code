"""Tests for Click command-line interface."""

import pytest
from click.testing import CliRunner

from quantum_surface_code.cli import main


def test_cli_version() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["--version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.output


def test_cli_status() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["status", "-d", "3"])
    assert result.exit_code == 0
    assert "Lattice Architecture" in result.output
    assert "Physical Data Qubits (n): 9" in result.output


def test_cli_syndrome() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["syndrome", "-d", "3", "-p", "0.05", "-s", "42"])
    assert result.exit_code == 0
    assert "Syndrome Measurement" in result.output


def test_cli_decode() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["decode", "-d", "3", "-p", "0.01", "-m", "mwpm", "-s", "42"])
    assert result.exit_code == 0
    assert "Decoder Recovery Execution" in result.output

    # UF decoder
    result_uf = runner.invoke(main, ["decode", "-d", "3", "-p", "0.01", "-m", "uf", "-s", "42"])
    assert result_uf.exit_code == 0
    assert "Decoder Recovery Execution" in result_uf.output


def test_cli_simulate() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["simulate", "-d", "3", "-p", "0.01", "-n", "10", "-s", "42"])
    assert result.exit_code == 0
    assert "Monte Carlo Simulation Results" in result.output


def test_cli_simulate_with_measurement_errors() -> None:
    result = CliRunner().invoke(
        main, ["simulate", "-d", "3", "-p", "0.01", "-n", "10", "-s", "42", "-q", "0.05"]
    )
    assert result.exit_code == 0, result.output
    assert "Measurement Error Rate" in result.output
    assert "0.0500" in result.output


def test_cli_benchmark() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["benchmark", "-n", "5"])
    assert result.exit_code == 0
    assert "Decoder Benchmark" in result.output


@pytest.mark.parametrize(
    ("args", "option"),
    [
        (["status", "-d", "4"], "--distance"),
        (["decode", "-d", "1"], "--distance"),
        (["syndrome", "-p", "-0.1"], "--error-rate"),
        (["decode", "-p", "1.5"], "--error-rate"),
        (["simulate", "-n", "0"], "--trials"),
        (["simulate", "-q", "1.5"], "--meas-error-rate"),
        (["benchmark", "-n", "0"], "--trials"),
        (["syndrome", "-s", "-1"], "--seed"),
        (["decode", "-s", "-1"], "--seed"),
        (["simulate", "-s", "-1"], "--seed"),
    ],
)
def test_cli_rejects_invalid_options_with_usage_error(args: list[str], option: str) -> None:
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 2
    assert f"Invalid value for '{option}'" in result.output
    assert not isinstance(result.exception, ValueError)
