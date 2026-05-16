"""Toy Master Constraint operator models."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from .utils import set_seed


@dataclass(frozen=True)
class MasterConstraintResult:
    constraints: list[np.ndarray]
    master_constraint: np.ndarray
    eigenvalues: np.ndarray
    zero_kernel_dimension: int


@dataclass(frozen=True)
class MasterConstraintSweepResult:
    epsilons: np.ndarray
    smallest_eigenvalues: np.ndarray
    kernel_dimensions: np.ndarray


def random_unitary(rng: np.random.Generator, n: int) -> np.ndarray:
    """Generate a random orthogonal matrix used as a basis change."""
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return q


def generate_commuting_constraints(
    rng: np.random.Generator,
    dimension: int,
    num_constraints: int,
    kernel_dimension: int = 1,
) -> list[np.ndarray]:
    """Generate Hermitian commuting constraints with a shared kernel."""
    u = random_unitary(rng, dimension)
    constraints = []
    for idx in range(num_constraints):
        diag = np.zeros(dimension)
        diag[kernel_dimension:] = rng.uniform(0.5, 2.0, size=dimension - kernel_dimension)
        diag = diag * (1.0 + 0.2 * idx)
        c = u @ np.diag(diag) @ u.T
        constraints.append(0.5 * (c + c.T))
    return constraints


def perturb_constraints(
    constraints: list[np.ndarray],
    epsilon: float,
    seed: int = 1234,
) -> list[np.ndarray]:
    """Add a small anomaly-like Hermitian perturbation to each constraint."""
    rng = set_seed(seed)
    perturbed = []
    for c in constraints:
        noise = rng.normal(size=c.shape)
        noise = 0.5 * (noise + noise.T)
        perturbed.append(c + epsilon * noise)
    return perturbed


def master_constraint(constraints: list[np.ndarray]) -> np.ndarray:
    """Compute M = sum_i C_i^dagger C_i."""
    total = np.zeros_like(constraints[0], dtype=float)
    for c in constraints:
        total = total + c.T @ c
    return 0.5 * (total + total.T)


def spectrum_and_kernel_dimension(
    constraints: list[np.ndarray],
    delta: float = 1e-8,
) -> tuple[np.ndarray, int]:
    """Return the spectrum of the Master Constraint and the approximate kernel dimension."""
    m = master_constraint(constraints)
    eigenvalues = eigh(m, eigvals_only=True)
    kernel_dim = int(np.sum(eigenvalues < delta))
    return eigenvalues, kernel_dim


def build_master_constraint_result(
    dimension: int = 6,
    num_constraints: int = 3,
    kernel_dimension: int = 1,
    epsilon: float = 0.0,
    seed: int = 1234,
    delta: float = 1e-8,
) -> MasterConstraintResult:
    """Generate one toy Master Constraint data point."""
    rng = set_seed(seed)
    constraints = generate_commuting_constraints(rng, dimension, num_constraints, kernel_dimension)
    if epsilon != 0.0:
        constraints = perturb_constraints(constraints, epsilon=epsilon, seed=seed + 1)
    eigenvalues, kernel_dim = spectrum_and_kernel_dimension(constraints, delta=delta)
    return MasterConstraintResult(
        constraints=constraints,
        master_constraint=master_constraint(constraints),
        eigenvalues=eigenvalues,
        zero_kernel_dimension=kernel_dim,
    )


def sweep_anomaly_strength(
    epsilons: np.ndarray,
    dimension: int = 6,
    num_constraints: int = 3,
    kernel_dimension: int = 1,
    seed: int = 1234,
    delta: float = 1e-6,
) -> MasterConstraintSweepResult:
    """Track spectral gap and approximate kernel dimension against anomaly strength."""
    smallest = []
    kernel_dims = []
    for eps in epsilons:
        result = build_master_constraint_result(
            dimension=dimension,
            num_constraints=num_constraints,
            kernel_dimension=kernel_dimension,
            epsilon=float(eps),
            seed=seed,
            delta=delta,
        )
        smallest.append(float(np.sort(result.eigenvalues)[0]))
        kernel_dims.append(result.zero_kernel_dimension)
    return MasterConstraintSweepResult(
        epsilons=epsilons,
        smallest_eigenvalues=np.array(smallest, dtype=float),
        kernel_dimensions=np.array(kernel_dims, dtype=int),
    )
