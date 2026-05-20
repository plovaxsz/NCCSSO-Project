"""Simple 3D+1 evolution scaffolding for linearized-gravity proxies.

This module provides a minimal time-stepping framework for evolving
scalar or tensor fields on a 3D periodic grid using finite differences.
It includes simple gauge transformation proxies and constraint monitors
useful as diagnostics when testing for approximate diffeomorphism
invariance and constraint preservation.
"""
from typing import Tuple
import numpy as np


class Grid3DTime:
    def __init__(self, nx: int, ny: int, nz: int, dx: float = 1.0):
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.dx = dx

    def shape(self) -> Tuple[int, int, int]:
        return (self.nx, self.ny, self.nz)


def laplacian(u: np.ndarray, dx: float) -> np.ndarray:
    lap = np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0)
    lap += np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1)
    lap += np.roll(u, -1, axis=2) - 2 * u + np.roll(u, 1, axis=2)
    return lap / (dx * dx)


def evolve_tensor_wave(h_prev: np.ndarray, h_curr: np.ndarray, dt: float, steps: int, dx: float, c: float = 1.0) -> np.ndarray:
    """Evolve a tensor component using leapfrog wave equation as proxy."""
    u_prev = h_prev.copy()
    u_curr = h_curr.copy()
    for _ in range(steps):
        lap = laplacian(u_curr, dx)
        u_next = 2 * u_curr - u_prev + (c * c) * (dt * dt) * lap
        u_prev, u_curr = u_curr, u_next
    return u_curr


def gauge_transform_linxi(h: np.ndarray, xi: np.ndarray, dx: float) -> np.ndarray:
    """Linearized gauge transform h_{ij} -> h_{ij} + partial_i xi_j + partial_j xi_i (proxy).

    xi is a vector field shape (...,3) encoded as array with last dim 3.
    """
    # assume h is (nx,ny,nz,3,3), xi is (nx,ny,nz,3)
    dh = np.zeros_like(h)
    for comp in range(3):
        # forward difference proxy for derivative along axis comp
        for j in range(3):
            # derivative of xi_j wrt x_comp
            deriv = (np.roll(xi[..., j], -1, axis=comp) - xi[..., j]) / dx
            dh[..., comp, j] += deriv
            dh[..., j, comp] += deriv
    return h + dh


def constraint_norm(h: np.ndarray, dx: float) -> float:
    """Proxy constraint norm: divergence of h (trace-free proxy)"""
    # divergence along each axis
    div = np.zeros(h.shape[:-2])
    for i in range(3):
        # compute partial_i h_{ij} summed over j
        partial = (np.roll(h[..., :, i], -1, axis=i) - h[..., :, i]) / dx
        # partial has shape (...,3) sum over j
        div += np.sum(partial, axis=-1)
    return float(np.linalg.norm(div))
