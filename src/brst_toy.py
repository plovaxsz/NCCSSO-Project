"""BRST toy model for first-class constraint systems."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigvalsh

from .utils import set_seed


@dataclass(frozen=True)
class BRSTResult:
    perturbations: np.ndarray
    nilpotency_errors: np.ndarray
    master_spectrum: np.ndarray


def ghost_operators(ghost_count: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Create fermionic creation and annihilation operators by occupation number."""
    dimension = 2**ghost_count
    creations: list[np.ndarray] = []
    annihilations: list[np.ndarray] = []
    for ghost_index in range(ghost_count):
        creation = np.zeros((dimension, dimension), dtype=complex)
        annihilation = np.zeros((dimension, dimension), dtype=complex)
        bit = 1 << ghost_index
        for state in range(dimension):
            occupied = (state >> ghost_index) & 1
            parity = (-1) ** (bin(state & (bit - 1)).count("1"))
            if occupied == 0:
                creation[state | bit, state] = parity
            else:
                annihilation[state ^ bit, state] = parity
        creations.append(creation)
        annihilations.append(annihilation)
    return creations, annihilations


def brst_charge(constraints: list[np.ndarray], structure_constants: np.ndarray | None = None) -> np.ndarray:
    """Construct a finite BRST operator on physical x ghost space."""
    physical_dim = constraints[0].shape[0]
    ghost_count = len(constraints)
    creations, annihilations = ghost_operators(ghost_count)
    ghost_dim = creations[0].shape[0]
    identity_phys = np.eye(physical_dim, dtype=complex)
    charge = np.zeros((physical_dim * ghost_dim, physical_dim * ghost_dim), dtype=complex)
    for index, constraint in enumerate(constraints):
        charge += np.kron(constraint, creations[index])
    if structure_constants is not None:
        for i in range(ghost_count):
            for j in range(ghost_count):
                for k in range(ghost_count):
                    charge -= 0.5 * structure_constants[k, i, j] * np.kron(identity_phys, creations[i] @ creations[j] @ annihilations[k])
    return charge


def sweep_brst(perturbations: np.ndarray, seed: int = 23) -> BRSTResult:
    """Sweep BRST nilpotency error under perturbation of commuting constraints."""
    rng = set_seed(seed)
    base_constraints = [np.diag([0.0, 1.0]), np.diag([0.0, 1.5])]
    nilpotency_errors = np.zeros_like(perturbations, dtype=float)
    spectra = np.zeros((len(perturbations), 4), dtype=float)
    for index, perturbation in enumerate(perturbations):
        perturbed_constraints = []
        for constraint in base_constraints:
            noise = rng.normal(size=constraint.shape) + 1j * rng.normal(size=constraint.shape)
            noise = 0.5 * (noise + noise.conj().T)
            perturbed_constraints.append(constraint + perturbation * noise / constraint.shape[0])
        q = brst_charge(perturbed_constraints)
        q2 = q @ q
        nilpotency_errors[index] = float(np.linalg.norm(q2, ord=2))
        m = q.conj().T @ q + q @ q.conj().T
        spectra[index] = np.sort(np.real_if_close(eigvalsh(0.5 * (m + m.conj().T))))[:4]
    return BRSTResult(perturbations=perturbations, nilpotency_errors=nilpotency_errors, master_spectrum=spectra[-1])
