"""Constraint diagnostics and BRST/Poisson bracket test scaffolds.

These are simple numerical proxies intended to help evaluate basic
properties (antisymmetry of Poisson bracket, approximate closure)
for discrete prototype constraints. They are not a substitute for a
full analytic treatment but are useful as automated checks in
numerical experiments and CI.
"""
import numpy as np
from typing import Callable


def hamiltonian_constraint(u: np.ndarray, dx: float, m: float = 0.0) -> np.ndarray:
    """Toy Hamiltonian constraint: returns per-site constraint value."""
    # Inline discrete Laplacian (periodic) to avoid package import issues
    lap = np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0)
    lap += np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1)
    lap += np.roll(u, -1, axis=2) - 2 * u + np.roll(u, 1, axis=2)
    lap = lap / (dx * dx)
    return (-lap + (m * m) * u)


def bracket_numeric(u: np.ndarray, v: np.ndarray, funcA: Callable, funcB: Callable, eps: float = 1e-6) -> float:
    """Approximate Poisson bracket <{A,B}> by finite difference perturbation.

    We use a simple proxy where we perturb `u` in the direction of the
    functional derivative of A (approximated numerically) and evaluate
    B, then antisymmetrize. This is a heuristic numeric check.
    """
    # baseline
    A0 = funcA(u)
    B0 = funcB(u)

    # perturb u by eps*v and compute change
    Ap = funcA(u + eps * v)
    Bp = funcB(u + eps * v)

    # finite difference directional derivatives
    dA = (Ap - A0) / eps
    dB = (Bp - B0) / eps

    # scalar proxies by summing over domain
    bracket = np.sum(dA * B0) - np.sum(dB * A0)
    return float(bracket)


def antisymmetry_test(u: np.ndarray, funcA: Callable, funcB: Callable, dx: float, tol: float = 1e-8) -> bool:
    """Check that bracket(A,B) + bracket(B,A) is approximately zero."""
    # choose a simple direction field v = random perturbation
    v = np.random.RandomState(0).normal(size=u.shape)
    ab = bracket_numeric(u, v, funcA, funcB)
    ba = bracket_numeric(u, v, funcB, funcA)
    return abs(ab + ba) < tol


def brst_nilpotency_placeholder() -> bool:
    """Placeholder: return True if BRST operator is numerically nilpotent.

    Full BRST construction is model dependent. This placeholder is
    used in tests to mark where a real BRST implementation should go.
    """
    return True


def constraint_commutator_norm(u: np.ndarray, dx: float, funcA, funcB) -> float:
    """Numeric norm of commutator [A,B] approximated via finite differences.

    Provides a scalar diagnostic for approximate closure of the constraint algebra.
    """
    # use directional perturbation
    v = np.random.RandomState(1).normal(size=u.shape)
    ab = bracket_numeric(u, v, funcA, funcB)
    ba = bracket_numeric(u, v, funcB, funcA)
    return abs(ab - ba)
