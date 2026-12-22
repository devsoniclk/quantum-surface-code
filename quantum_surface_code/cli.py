"""Command-line interface for the quantum-surface-code QEC decoder engine."""

from __future__ import annotations

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from quantum_surface_code.decoders.mwpm import MinimumWeightPerfectMatchingDecoder
from quantum_surface_code.decoders.union_find import UnionFindDecoder
from quantum_surface_code.lattice import RotatedSurfaceCodeLattice
from quantum_surface_code.mcp_server import run_server
from quantum_surface_code.noise import PauliNoiseModel
from quantum_surface_code.simulation import SurfaceCodeMonteCarloSimulator
from quantum_surface_code.syndrome import SyndromeMeasurementEngine

console = Console()


def _validate_distance(ctx: click.Context, param: click.Parameter, value: int) -> int:
    """Reject distances the lattice cannot build with a usage error instead of a traceback."""
    if value < 3 or value % 2 == 0:
        raise click.BadParameter(f"code distance must be an odd integer >= 3, got {value}")
    return value


_ERROR_RATE = click.FloatRange(0.0, 1.0)
_TRIALS = click.IntRange(min=1)
# numpy only takes non-negative integers as a seed.
_SEED = click.IntRange(min=0)


@click.group()
@click.version_option(version="0.1.0", prog_name="quantum-surface-code")
def main() -> None:
    """Fault-Tolerant Quantum Surface Code Syndrome Decoder CLI."""


@main.command()
@click.option("--distance", "-d", default=3, callback=_validate_distance, help="Code distance d (odd integer >= 3)")
def status(distance: int) -> None:
    """Display rotated surface code topology and lattice structure."""
    lattice = RotatedSurfaceCodeLattice(distance=distance)
    panel = Panel(
        f"[bold cyan]2D Rotated Surface Code[/bold cyan]\n"
        f"• Code Distance (d): [green]{lattice.distance}[/green]\n"
        f"• Physical Data Qubits (n): [green]{lattice.num_data_qubits}[/green]\n"
        f"• Total Stabilizers: [green]{len(lattice.stabilizers)}[/green] "
        f"([yellow]{len(lattice.x_stabilizers)} X-type[/yellow], [blue]{len(lattice.z_stabilizers)} Z-type[/blue])\n"
        f"• Logical Qubits Encoded: [green]1[/green]\n"
        f"• Logical X Support: [cyan]{lattice.logical_x_qubits}[/cyan]\n"
        f"• Logical Z Support: [cyan]{lattice.logical_z_qubits}[/cyan]",
        title="Lattice Architecture",
        border_style="bright_blue",
    )
    console.print(panel)
    console.print("\n[bold]Lattice Geometry Layout:[/bold]")
    console.print(f"[dim]{lattice.render_ascii()}[/dim]")


@main.command()
@click.option("--distance", "-d", default=3, callback=_validate_distance, help="Code distance d")
@click.option("--error-rate", "-p", default=0.01, type=_ERROR_RATE, help="Physical depolarizing error rate")
@click.option("--seed", "-s", default=None, type=_SEED, help="Random seed")
def syndrome(distance: int, error_rate: float, seed: int | None) -> None:
    """Inject stochastic Pauli errors and measure stabilizer syndromes."""
    lattice = RotatedSurfaceCodeLattice(distance=distance)
    noise_model = PauliNoiseModel.depolarizing(p=error_rate, seed=seed)
    errors = noise_model.sample_error(lattice.num_data_qubits)

    engine = SyndromeMeasurementEngine(lattice)
    pattern = engine.measure(errors)

    table = Table(title=f"Syndrome Measurement (d={distance}, p={error_rate})")
    table.add_column("Type", justify="center")
    table.add_column("Defect Count", justify="right")
    table.add_column("Stabilizer IDs", justify="left")

    table.add_row("X-Stabilizers (Z-Errors)", str(len(pattern.x_defects)), str(pattern.x_defects))
    table.add_row("Z-Stabilizers (X-Errors)", str(len(pattern.z_defects)), str(pattern.z_defects))
    console.print(table)

    if errors:
        console.print(f"[bold yellow]Injected {len(errors)} physical Pauli errors:[/bold yellow]")
        for q, op in sorted(errors.items()):
            console.print(f"  Qubit {q:02d} -> {op.name}")
    else:
        console.print("[green]No physical errors sampled in this trial.[/green]")


@main.command()
@click.option("--distance", "-d", default=3, callback=_validate_distance, help="Code distance d")
@click.option("--error-rate", "-p", default=0.02, type=_ERROR_RATE, help="Physical depolarizing error rate")
@click.option("--decoder", "-m", type=click.Choice(["mwpm", "uf"]), default="mwpm", help="Decoder algorithm")
@click.option("--seed", "-s", default=None, type=_SEED, help="Random seed")
def decode(distance: int, error_rate: float, decoder: str, seed: int | None) -> None:
    """Inject noise, measure syndrome, and execute decoding recovery."""
    lattice = RotatedSurfaceCodeLattice(distance=distance)
    noise_model = PauliNoiseModel.depolarizing(p=error_rate, seed=seed)
    errors = noise_model.sample_error(lattice.num_data_qubits)

    engine = SyndromeMeasurementEngine(lattice)
    pattern = engine.measure(errors)

    dec_instance = (
        UnionFindDecoder(lattice)
        if decoder.lower() == "uf"
        else MinimumWeightPerfectMatchingDecoder(lattice)
    )

    result = dec_instance.decode(pattern)
    x_flip, z_flip = engine.evaluate_logical_error(errors, result.x_corrections, result.z_corrections)
    logical_failure = x_flip or z_flip

    status_str = "[bold red]LOGICAL ERROR (FAILED)[/bold red]" if logical_failure else "[bold green]PROTECTED (SUCCESS)[/bold green]"

    table = Table(title=f"Decoder Recovery Execution ({result.decoder_type})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Code Distance (d)", str(distance))
    table.add_row("Physical Errors Sampled", str(len(errors)))
    table.add_row("Syndrome Defects Detected", str(pattern.total_defects))
    table.add_row("Pauli X Corrections", str(result.x_corrections))
    table.add_row("Pauli Z Corrections", str(result.z_corrections))
    table.add_row("Execution Latency", f"{result.execution_time_ms:.3f} ms")
    table.add_row("Logical Qubit Status", status_str)

    console.print(table)


@main.command()
@click.option("--distance", "-d", default=3, callback=_validate_distance, help="Code distance d")
@click.option("--error-rate", "-p", default=0.01, type=_ERROR_RATE, help="Physical depolarizing error rate")
@click.option("--trials", "-n", default=100, type=_TRIALS, help="Number of Monte Carlo trials")
@click.option("--decoder", "-m", type=click.Choice(["mwpm", "uf"]), default="mwpm", help="Decoder algorithm")
@click.option("--seed", "-s", default=42, type=_SEED, help="RNG seed")
@click.option(
    "--meas-error-rate",
    "-q",
    default=0.0,
    type=_ERROR_RATE,
    help="Probability that each stabilizer readout is flipped",
)
def simulate(
    distance: int, error_rate: float, trials: int, decoder: str, seed: int, meas_error_rate: float
) -> None:
    """Run Monte Carlo simulation to measure logical error probability."""
    decoder_cls = UnionFindDecoder if decoder.lower() == "uf" else MinimumWeightPerfectMatchingDecoder
    sim = SurfaceCodeMonteCarloSimulator(distance=distance, decoder_cls=decoder_cls)

    console.print(f"[cyan]Running {trials} Monte Carlo trials for d={distance} at p={error_rate}...[/cyan]")
    res = sim.run_simulation(
        physical_error_rate=error_rate, trials=trials, p_meas=meas_error_rate, seed=seed
    )

    table = Table(title="Monte Carlo Simulation Results")
    table.add_column("Parameter", style="cyan")
    table.add_column("Value", style="bold green")

    table.add_row("Code Distance", str(res.distance))
    table.add_row("Decoder", res.decoder_type)
    table.add_row("Physical Error Rate (p)", f"{res.physical_error_rate:.4f}")
    table.add_row("Measurement Error Rate", f"{meas_error_rate:.4f}")
    table.add_row("Total Trials", str(res.total_trials))
    table.add_row("Logical Error Count", str(res.logical_errors))
    table.add_row("Logical Error Rate (P_L)", f"{res.logical_error_rate:.4f} ± {res.std_error:.4f}")
    table.add_row("Elapsed Time", f"{res.elapsed_seconds:.2f} s")

    console.print(table)


@main.command()
@click.option("--trials", "-n", default=50, type=_TRIALS, help="Trials per point")
def benchmark(trials: int) -> None:
    """Benchmark MWPM vs Union-Find decoders across code distances."""
    table = Table(title=f"Decoder Benchmark (p=0.01, {trials} trials/point)")
    table.add_column("Distance (d)", justify="center")
    table.add_column("Decoder", justify="left")
    table.add_column("Logical Error Rate", justify="right")
    table.add_column("Avg Latency/Trial", justify="right")

    for d in (3, 5):
        for dec_cls in (MinimumWeightPerfectMatchingDecoder, UnionFindDecoder):
            sim = SurfaceCodeMonteCarloSimulator(distance=d, decoder_cls=dec_cls)
            res = sim.run_simulation(physical_error_rate=0.01, trials=trials, seed=42)
            avg_ms = (res.elapsed_seconds / trials) * 1000.0
            table.add_row(
                str(d),
                dec_cls.__name__,
                f"{res.logical_error_rate:.4f}",
                f"{avg_ms:.2f} ms",
            )
    console.print(table)


@main.command()
def serve() -> None:
    """Launch the MCP stdio server for autonomous AI agents."""
    # stdout carries the JSON-RPC stream, so the banner goes to stderr.
    Console(stderr=True).print("[green]Starting MCP Quantum Surface Code Server on stdio...[/green]")
    run_server()


if __name__ == "__main__":
    main()
