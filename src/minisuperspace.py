"""Minisuperspace Wheeler-DeWitt factorization and discretized spectra."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.linalg import eigh

from .clifford import SIGMA_X, SIGMA_Y
from .utils import finite_difference_first_derivative, finite_difference_second_derivative, normalize_vector


Superpotential = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class MinisuperspaceModel:
    name: str
    a: np.ndarray
    w: np.ndarray
    w_prime: np.ndarray
    u_plus: np.ndarray
    u_minus: np.ndarray
    h_plus: np.ndarray
    h_minus: np.ndarray
    eigvals_plus: np.ndarray
    eigvecs_plus: np.ndarray
    eigvals_minus: np.ndarray
    eigvecs_minus: np.ndarray
    zero_mode_indices_plus: np.ndarray
    zero_mode_indices_minus: np.ndarray


def pauli_clifford_pair() -> tuple[np.ndarray, np.ndarray]:
    """Return a Clifford-like pair used in the toy factorization.
    e1 = -i sigma_x gives e1^2 = -I, while e2 = sigma_y gives e2^2 = I.
    """
    return -1.0j * SIGMA_X, SIGMA_Y


def verify_clifford_pair() -> dict[str, bool]:
    """Verify the algebraic identities used in the minisuperspace factorization."""
    e1, e2 = pauli_clifford_pair()
    eye = np.eye(2, dtype=complex)
    zero = np.zeros((2, 2), dtype=complex)
    return {
        "e1_sq_minus_identity": np.allclose(e1 @ e1, -eye),
        "e2_sq_identity": np.allclose(e2 @ e2, eye),
        "anticommute": np.allclose(e1 @ e2 + e2 @ e1, zero),
    }


def build_superpotential(kind: str, a: np.ndarray, **params: float) -> np.ndarray:
    """Evaluate a named superpotential on the grid."""
    if kind == "linear":
        k = params.get("k", 1.0)
        return k * a
    if kind == "cubic":
        k = params.get("k", 0.5)
        lam = params.get("lam", 0.05)
        return k * a + lam * a**3
    if kind == "inverse_plus_linear":
        alpha = params.get("alpha", 1.0)
        beta = params.get("beta", 0.5)
        return alpha / a + beta * a
    raise ValueError(f"Unknown superpotential kind: {kind}")


def superpotential_derivative(kind: str, a: np.ndarray, **params: float) -> np.ndarray:
    """Analytic derivative of the chosen superpotential."""
    if kind == "linear":
        k = params.get("k", 1.0)
        return np.full_like(a, k, dtype=float)
    if kind == "cubic":
        k = params.get("k", 0.5)
        lam = params.get("lam", 0.05)
        return k + 3.0 * lam * a**2
    if kind == "inverse_plus_linear":
        alpha = params.get("alpha", 1.0)
        beta = params.get("beta", 0.5)
        return -alpha / (a**2) + beta
    raise ValueError(f"Unknown superpotential kind: {kind}")


def build_partner_potentials(w: np.ndarray, w_prime: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute the SUSY partner potentials U_+ and U_."""
    return w**2 + w_prime, w**2 - w_prime


def build_hamiltonian(a: np.ndarray, potential: np.ndarray) -> np.ndarray:
    """Finite-difference Hamiltonian H = -d^2/da^2 + U(a)."""
    dx = float(a[1] - a[0])
    lap = -finite_difference_second_derivative(a.size, dx, periodic=False)
    return lap + np.diag(potential.astype(float))


def build_factorized_dirac(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Construct the 2x2 block Dirac operator D_W on the grid."""
    dx = float(a[1] - a[0])
    # Construct an explicit periodic central-difference derivative matrix
    # which is skew-symmetric (d1^T == -d1). This ensures the -i term
    # produces a Hermitian contribution when paired with the Pauli matrix.
    n = a.size
    d1 = np.zeros((n, n), dtype=float)
    for i in range(n):
        d1[i, (i - 1) % n] = -0.5 / dx
        d1[i, (i + 1) % n] = 0.5 / dx
    e1, e2 = pauli_clifford_pair()
    return np.kron(e1, d1) + np.kron(e2, np.diag(w.astype(float)))


def solve_spectrum(hamiltonian: np.ndarray, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Compute the low-lying spectrum of a symmetric Hamiltonian."""
    eigvals, eigvecs = eigh(hamiltonian)
    return eigvals[:k], eigvecs[:, :k]


def identify_zero_modes(eigvals: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Return indices of approximate zero modes."""
    return np.where(np.abs(eigvals) < tol)[0]


def normalize_eigenfunction(vec: np.ndarray, dx: float) -> np.ndarray:
    """Normalize a discretized eigenfunction with respect to the grid measure."""
    norm = np.sqrt(np.sum(np.abs(vec) ** 2) * dx)
    if norm == 0:
        return vec.copy()
    return vec / norm


def build_minisuperspace_model(
    name: str,
    a: np.ndarray,
    kind: str,
    k: float = 1.0,
    lam: float = 0.05,
    alpha: float = 1.0,
    beta: float = 0.5,
    spectrum_size: int = 8,
    zero_tol: float = 1e-6,
) -> MinisuperspaceModel:
    """Create the full discretized factorization model for one superpotential family."""
    params = {"k": k, "lam": lam, "alpha": alpha, "beta": beta}
    w = build_superpotential(kind, a, **params)
    w_prime = superpotential_derivative(kind, a, **params)
    u_plus, u_minus = build_partner_potentials(w, w_prime)
    h_plus = build_hamiltonian(a, u_plus)
    h_minus = build_hamiltonian(a, u_minus)
    eigvals_plus, eigvecs_plus = solve_spectrum(h_plus, k=spectrum_size)
    eigvals_minus, eigvecs_minus = solve_spectrum(h_minus, k=spectrum_size)
    return MinisuperspaceModel(
        name=name,
        a=a,
        w=w,
        w_prime=w_prime,
        u_plus=u_plus,
        u_minus=u_minus,
        h_plus=h_plus,
        h_minus=h_minus,
        eigvals_plus=eigvals_plus,
        eigvecs_plus=eigvecs_plus,
        eigvals_minus=eigvals_minus,
        eigvecs_minus=eigvecs_minus,
        zero_mode_indices_plus=identify_zero_modes(eigvals_plus, tol=zero_tol),
        zero_mode_indices_minus=identify_zero_modes(eigvals_minus, tol=zero_tol),
    )


def compare_factorized_and_second_order(
    a: np.ndarray,
    w: np.ndarray,
    spinor: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return D_W psi and H_WdW psi = D_W^2 psi for a supplied spinor state."""
    d_w = build_factorized_dirac(a, w)
    return d_w @ spinor, d_w @ (d_w @ spinor)


def discrete_ricci_from_dirac(a: np.ndarray, D: np.ndarray) -> float:
    """Compute a Connes-inspired discrete Ricci scalar from Dirac and algebra element A=diag(a).

    R_disc = Tr([D,A]^† [D,A]) / Tr(I) / dx^2

    Notes
    -----
    - `a` is the 1D grid of scale-factor values (length N).
    - `D` is the Dirac operator acting on the spinor-grid (shape 2N x 2N for the factorized Dirac).
    - We form A_op = I_2 kron diag(a) so the commutator has matching dimension with D.
    - The normalization by `dx**2` is chosen so the commutator squared approximates a derivative-squared term.
    """
    n = a.size
    if D.shape[0] != 2 * n:
        raise ValueError("Dirac operator dimension must equal 2 * len(a)")
    dx = float(a[1] - a[0])
    A_op = np.kron(np.eye(2, dtype=float), np.diag(a.astype(float)))
    comm = D @ A_op - A_op @ D
    # Hermitian square and trace
    prod = comm.conj().T @ comm
    tr = float(np.trace(prod).real)
    R_disc_raw = tr / float(D.shape[0])
    R_disc = R_disc_raw / (dx ** 2)
    return R_disc_raw, R_disc
