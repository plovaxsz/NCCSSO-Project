"""Lightweight 3D midisuperspace prototype utilities.

This module provides small, well-documented helper routines intended
as a scaffold for prototyping discrete 3D experiments (linearized
wave evolution, toy Hamiltonian constraint evaluations, simple
diagnostics). The implementations are intentionally minimal and
designed to be runnable with standard NumPy.
"""
from typing import Tuple
import numpy as np


class Grid3D:
    def __init__(self, nx: int, ny: int, nz: int, dx: float = 1.0):
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.dx = dx

    def shape(self) -> Tuple[int, int, int]:
        return (self.nx, self.ny, self.nz)


def laplacian(u: np.ndarray, dx: float) -> np.ndarray:
    """Simple second-order central finite-difference Laplacian with periodic BCs."""
    nx, ny, nz = u.shape
    lap = np.zeros_like(u)
    lap += np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0)
    lap += np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1)
    lap += np.roll(u, -1, axis=2) - 2 * u + np.roll(u, 1, axis=2)
    return lap / (dx * dx)


def evolve_linearized_wave(u0: np.ndarray, u1: np.ndarray, dt: float, steps: int, dx: float, c: float = 1.0) -> np.ndarray:
    """Evolve linear wave equation u_tt = c^2 Laplacian(u) using leapfrog.

    Parameters
    ----------
    u0, u1 : np.ndarray
        Two initial time levels: u(t=0) and u(t=dt).
    dt : float
        Time step.
    steps : int
        Number of steps to advance.
    dx : float
        Spatial grid spacing.
    c : float
        Wave speed.

    Returns
    -------
    u : np.ndarray
        Field after evolving `steps` timesteps (at time t = steps*dt).
    """
    u_prev = u0.copy()
    u_curr = u1.copy()
    for _ in range(steps):
        lap = laplacian(u_curr, dx)
        u_next = 2 * u_curr - u_prev + (c * c) * (dt * dt) * lap
        u_prev, u_curr = u_curr, u_next
    return u_curr


def compute_hamiltonian_constraint(u: np.ndarray, dx: float, m: float = 0.0) -> np.ndarray:
    """Toy Hamiltonian constraint: (−Lap + m^2) u (discrete).

    This is a simple proxy: in a real gravitational model the
    Hamiltonian constraint is more involved. Here it serves as a
    local diagnostic of deviation from expected continuum behavior.
    """
    return (-laplacian(u, dx) + (m * m) * u)


def field_energy(u: np.ndarray, v: np.ndarray, dx: float) -> float:
    """Discrete energy for the linearized field (kinetic + potential proxy)."""
    kin = 0.5 * np.sum(v * v) * (dx ** 3)
    gradx = (np.roll(u, -1, axis=0) - u) / dx
    grady = (np.roll(u, -1, axis=1) - u) / dx
    gradz = (np.roll(u, -1, axis=2) - u) / dx
    pot = 0.5 * np.sum(gradx * gradx + grady * grady + gradz * gradz) * (dx ** 3)
    return kin + pot
