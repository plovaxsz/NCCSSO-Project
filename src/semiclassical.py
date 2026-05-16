"""Semiclassical-limit parameter sweep toy experiments."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .utils import normalize_vector


@dataclass(frozen=True)
class SemiclassicalResult:
    hbar_eff: np.ndarray
    expectation_D: np.ndarray
    expectation_D2: np.ndarray
    expectation_M: np.ndarray
    classical_error: np.ndarray


def gaussian_coherent_state(grid: np.ndarray, center: float, momentum: float, width: float) -> np.ndarray:
    """A normalized toy coherent state on a one-dimensional grid."""
    phase = np.exp(1j * momentum * grid)
    envelope = np.exp(-0.5 * ((grid - center) / width) ** 2)
    return normalize_vector(envelope * phase)


def expectation_value(operator: np.ndarray, state: np.ndarray, spacing: float) -> complex:
    """Compute <psi|O|psi> with grid spacing as a Riemann factor."""
    return np.vdot(state, operator @ state) * spacing


def sweep_semiclassical(
    hbar_eff: np.ndarray,
    operator_D: np.ndarray,
    operator_M: np.ndarray,
    grid: np.ndarray,
    center: float,
    momentum: float,
    classical_reference: float,
) -> SemiclassicalResult:
    """Sweep the effective semiclassical width and compute expectation values."""
    spacing = float(grid[1] - grid[0])
    expectation_D = np.zeros_like(hbar_eff, dtype=complex)
    expectation_D2 = np.zeros_like(hbar_eff, dtype=complex)
    expectation_M = np.zeros_like(hbar_eff, dtype=complex)
    classical_error = np.zeros_like(hbar_eff, dtype=float)
    for index, hbar in enumerate(hbar_eff):
        state = gaussian_coherent_state(grid, center=center, momentum=momentum, width=max(float(hbar), 1e-3))
        expectation_D[index] = expectation_value(operator_D, state, spacing)
        expectation_D2[index] = expectation_value(operator_D @ operator_D, state, spacing)
        expectation_M[index] = expectation_value(operator_M, state, spacing)
        classical_error[index] = float(abs(expectation_M[index] - classical_reference))
    return SemiclassicalResult(hbar_eff=hbar_eff, expectation_D=expectation_D, expectation_D2=expectation_D2, expectation_M=expectation_M, classical_error=classical_error)
