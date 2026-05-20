"""Toy anomaly cocycle and sheaf-cohomology obstruction models."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .utils import set_seed


@dataclass(frozen=True)
class CocycleResult:
    perturbations: np.ndarray
    obstruction_norms: np.ndarray
    corrected_norms: np.ndarray


def random_mismatch_matrix(rng: np.random.Generator, dim: int, scale: float) -> np.ndarray:
    """Generate a small Hermitian mismatch matrix."""
    x = rng.normal(size=(dim, dim))
    x = 0.5 * (x + x.T)
    return scale * x


def cocycle_obstruction(alpha_ij: np.ndarray, alpha_jk: np.ndarray, alpha_ki: np.ndarray) -> np.ndarray:
    """Compute the triple-overlap obstruction alpha_ij + alpha_jk + alpha_ki."""
    return alpha_ij + alpha_jk + alpha_ki


def sweep_obstruction(
    perturbations: np.ndarray,
    dim: int = 4,
    seed: int = 123,
) -> CocycleResult:
    """Track the cocycle obstruction norm as mismatch strength varies."""
    rng = set_seed(seed)
    norms = []
    corrected = []
    for eps in perturbations:
        a_ij = random_mismatch_matrix(rng, dim, float(eps))
        a_jk = random_mismatch_matrix(rng, dim, float(eps))
        a_ki = random_mismatch_matrix(rng, dim, float(eps))
        obstruction = cocycle_obstruction(a_ij, a_jk, a_ki)
        correction = -obstruction / 3.0
        corrected_obstruction = cocycle_obstruction(a_ij + correction, a_jk + correction, a_ki + correction)
        norms.append(float(np.linalg.norm(obstruction, ord="fro")))
        corrected.append(float(np.linalg.norm(corrected_obstruction, ord="fro")))
    return CocycleResult(
        perturbations=perturbations,
        obstruction_norms=np.array(norms, dtype=float),
        corrected_norms=np.array(corrected, dtype=float),
    )
