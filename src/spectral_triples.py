"""Finite-dimensional spectral-triple toy models."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .clifford import commutator_norm, connes_distance_two_point


@dataclass(frozen=True)
class TwoPointSweepResult:
    masses: np.ndarray
    distances: np.ndarray
    commutator_norms: np.ndarray


def sweep_two_point_geometry(masses: np.ndarray, delta_a: float = 1.0) -> TwoPointSweepResult:
    """Evaluate the two-point distance and commutator norm across a mass sweep."""
    distances = np.array([connes_distance_two_point(float(m)) for m in masses], dtype=float)
    norms = np.array([commutator_norm(float(m), delta_a) for m in masses], dtype=float)
    return TwoPointSweepResult(masses=masses, distances=distances, commutator_norms=norms)
