"""Finite sheaf-gluing and descent toy models."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .utils import normalize_vector, set_seed


@dataclass(frozen=True)
class SheafGluingResult:
    psi1: np.ndarray
    psi2: np.ndarray
    overlap_1: np.ndarray
    overlap_2: np.ndarray
    gluing_error: float


@dataclass(frozen=True)
class SheafGluingSweepResult:
    perturbations: np.ndarray
    errors: np.ndarray


def restriction_matrix(dim_overlap: int, dim_local: int) -> np.ndarray:
    """Create a simple restriction map from a local space to the overlap."""
    r = np.zeros((dim_overlap, dim_local), dtype=float)
    for i in range(dim_overlap):
        r[i, i % dim_local] = 1.0
    return r


def local_physical_state(rng: np.random.Generator, dim: int) -> np.ndarray:
    """Generate a normalized local state with a prescribed kernel-like structure."""
    vec = rng.normal(size=dim)
    vec[0] = 1.0
    return normalize_vector(vec)


def gluing_error(psi1: np.ndarray, psi2: np.ndarray, r1: np.ndarray, r2: np.ndarray) -> float:
    """Compute ||r1 psi1 - r2 psi2||."""
    return float(np.linalg.norm(r1 @ psi1 - r2 @ psi2))


def generate_gluing_example(dim_local: int = 4, dim_overlap: int = 2, seed: int = 123) -> SheafGluingResult:
    """Construct a pair of local physical states and their overlap data."""
    rng = set_seed(seed)
    psi1 = local_physical_state(rng, dim_local)
    psi2 = psi1.copy()
    r1 = restriction_matrix(dim_overlap, dim_local)
    r2 = restriction_matrix(dim_overlap, dim_local)
    overlap_1 = r1 @ psi1
    overlap_2 = r2 @ psi2
    return SheafGluingResult(
        psi1=psi1,
        psi2=psi2,
        overlap_1=overlap_1,
        overlap_2=overlap_2,
        gluing_error=gluing_error(psi1, psi2, r1, r2),
    )


def sweep_gluing_perturbation(
    perturbations: np.ndarray,
    dim_local: int = 4,
    dim_overlap: int = 2,
    seed: int = 123,
) -> SheafGluingSweepResult:
    """Track the gluing error under perturbations to one local state."""
    rng = set_seed(seed)
    psi1 = local_physical_state(rng, dim_local)
    r1 = restriction_matrix(dim_overlap, dim_local)
    r2 = restriction_matrix(dim_overlap, dim_local)
    errors = []
    for eps in perturbations:
        psi2 = normalize_vector(psi1 + float(eps) * rng.normal(size=dim_local))
        errors.append(gluing_error(psi1, psi2, r1, r2))
    return SheafGluingSweepResult(perturbations=perturbations, errors=np.array(errors, dtype=float))
