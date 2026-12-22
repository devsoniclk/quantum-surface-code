"""Tests for Pauli noise models and error channels."""

import pytest

from quantum_surface_code.models import PauliOp
from quantum_surface_code.noise import PauliNoiseModel


def test_pauli_op_algebra() -> None:
    assert PauliOp.X.commutes_with(PauliOp.X)
    assert not PauliOp.X.commutes_with(PauliOp.Z)
    assert not PauliOp.X.commutes_with(PauliOp.Y)
    assert PauliOp.I.commutes_with(PauliOp.Z)

    assert PauliOp.X.multiply(PauliOp.X) == PauliOp.I
    assert PauliOp.X.multiply(PauliOp.Z) == PauliOp.Y
    assert PauliOp.X.multiply(PauliOp.I) == PauliOp.X


def test_noise_model_validation() -> None:
    with pytest.raises(ValueError):
        PauliNoiseModel(p_x=0.5, p_z=0.6)  # Sum > 1
    with pytest.raises(ValueError):
        PauliNoiseModel(p_meas=1.5)  # > 1
    with pytest.raises(ValueError):
        PauliNoiseModel.depolarizing(p=1.2)


def test_noise_sampling() -> None:
    model = PauliNoiseModel(p_x=1.0, seed=42)
    errors = model.sample_error(num_qubits=5)
    assert len(errors) == 5
    for op in errors.values():
        assert op == PauliOp.X

    # Zero noise
    model_zero = PauliNoiseModel(p_x=0.0, p_z=0.0, seed=42)
    errors_zero = model_zero.sample_error(num_qubits=9)
    assert len(errors_zero) == 0


def test_measurement_noise() -> None:
    model = PauliNoiseModel(p_meas=1.0, seed=42)
    syndromes = {0: 0, 1: 1, 2: 0}
    noisy = model.inject_measurement_noise(syndromes)
    assert noisy[0] == 1
    assert noisy[1] == 0
    assert noisy[2] == 1

    model_no_meas = PauliNoiseModel(p_meas=0.0)
    assert model_no_meas.inject_measurement_noise(syndromes) == syndromes


def test_noise_model_rejects_negative_probabilities() -> None:
    """A negative rate must not hide behind a valid sum and fail only when sampling."""
    with pytest.raises(ValueError, match="p_x must be in"):
        PauliNoiseModel(p_x=-0.5, p_z=0.6)
    with pytest.raises(ValueError, match="p_y must be in"):
        PauliNoiseModel(p_x=0.3, p_y=-0.1)


def test_noise_model_accepts_rates_that_sum_to_one() -> None:
    """0.33 + 0.56 + 0.11 adds up to 1.0000000000000002 in binary floating point."""
    model = PauliNoiseModel(p_x=0.33, p_y=0.56, p_z=0.11, seed=7)
    errors = model.sample_error(num_qubits=200)
    assert len(errors) == 200

    with pytest.raises(ValueError, match="Sum of Pauli error probabilities"):
        PauliNoiseModel(p_x=0.34, p_y=0.56, p_z=0.11)


def test_noise_model_rejects_a_negative_seed() -> None:
    with pytest.raises(ValueError, match="seed must be an integer >= 0, got -1"):
        PauliNoiseModel(p_x=0.1, seed=-1)
    with pytest.raises(ValueError, match="seed must be an integer >= 0"):
        PauliNoiseModel.depolarizing(p=0.1, seed=-7)
    assert PauliNoiseModel(p_x=1.0, seed=0).sample_error(2) == {0: PauliOp.X, 1: PauliOp.X}
