"""Tests for Click command-line interface."""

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


def test_cli_benchmark() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["benchmark", "-n", "5"])
    assert result.exit_code == 0
    assert "Decoder Benchmark" in result.output
