"""Two-point spectral triple and small Clifford-algebra utilities."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SIGMA_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
IDENTITY_2 = np.eye(2, dtype=complex)


def two_point_dirac(mass: float) -> np.ndarray:
    """Dirac operator for Connes' two-point space."""
    return np.array([[0.0, mass], [mass, 0.0]], dtype=complex)


def two_point_algebra(a1: float, a2: float) -> np.ndarray:
    """Diagonal representation of A = C and C."""
    return np.diag([a1, a2]).astype(complex)


def two_point_commutator(mass: float, a1: float, a2: float) -> np.ndarray:
    """Compute [D, a] for the two-point spectral triple."""
    d = two_point_dirac(mass)
    a = two_point_algebra(a1, a2)
    return d @ a - a @ d


def commutator_norm(mass: float, delta_a: float) -> float:
    """Operator norm of the two-point commutator.

    For this geometry, ||[D,a]|| = |m| |a1-a2|.
    """
    return abs(mass) * abs(delta_a)


def connes_distance_two_point(mass: float) -> float:
    """Connes distance between the two pure states.

    The exact value is 1/|m| when m != 0.
    """
    if mass == 0:
        return float("inf")
    return 1.0 / abs(mass)


@dataclass(frozen=True)
class TwoPointResult:
    mass: float
    delta_a: float
    commutator: np.ndarray
    commutator_norm: float
    distance: float


def evaluate_two_point_geometry(mass: float, delta_a: float) -> TwoPointResult:
    """Bundle the standard diagnostics for the two-point geometry."""
    commutator = two_point_commutator(mass, 0.5 * delta_a, -0.5 * delta_a)
    return TwoPointResult(
        mass=mass,
        delta_a=delta_a,
        commutator=commutator,
        commutator_norm=commutator_norm(mass, delta_a),
        distance=connes_distance_two_point(mass),
    )


def verify_clifford_relations() -> dict[str, bool]:
    """Check the Pauli-matrix Clifford relations used in the toy models."""
    return {
        "sigma_x_sq_identity": np.allclose(SIGMA_X @ SIGMA_X, IDENTITY_2),
        "sigma_y_sq_identity": np.allclose(SIGMA_Y @ SIGMA_Y, IDENTITY_2),
        "anticommute": np.allclose(SIGMA_X @ SIGMA_Y + SIGMA_Y @ SIGMA_X, np.zeros((2, 2), dtype=complex)),
    }
