"""Lightweight general-relativity inspiral waveform helpers.

Implements a leading-order (Newtonian / quadrupole) chirp approximation
for a compact binary inspiral. This is not a full IMR model, but it is a
real GR-derived baseline that can be compared against official GW data.
"""
from __future__ import annotations

import numpy as np


M_SUN_SEC = 4.92549095e-6


def leading_order_chirp_frequency(t: np.ndarray, chirp_mass_msun: float, tc: float, f_min: float = 20.0) -> np.ndarray:
    """Newtonian inspiral frequency f(t) from the chirp-mass evolution law.

    f(t) = [5 / (256 * pi^(8/3) * M_c^(5/3) * (t_c - t))]^(3/8)
    truncated below by `f_min` and clipped near coalescence.
    """
    t = np.asarray(t, dtype=float)
    mc_sec = chirp_mass_msun * M_SUN_SEC
    tau = np.maximum(tc - t, 1e-6)
    f = (5.0 / (256.0 * np.pi ** (8.0 / 3.0) * (mc_sec ** (5.0 / 3.0)) * tau)) ** (3.0 / 8.0)
    return np.maximum(f, f_min)


def leading_order_chirp_template(t: np.ndarray, chirp_mass_msun: float = 28.0, tc: float | None = None, phase0: float = 0.0, f_min: float = 20.0) -> np.ndarray:
    """Construct a simple inspiral waveform h(t) ≈ A(t) cos(phi(t)).

    Amplitude scales as f(t)^(2/3) and phase is obtained by numerically
    integrating 2π f(t). This produces a physically motivated baseline for
    comparison with real detector strain data.
    """
    t = np.asarray(t, dtype=float)
    if tc is None:
        tc = float(t[-1])
    f = leading_order_chirp_frequency(t, chirp_mass_msun=chirp_mass_msun, tc=tc, f_min=f_min)
    # integrate phase using cumulative trapezoid without scipy dependency here
    dt = np.gradient(t)
    phi = phase0 + np.cumsum(2.0 * np.pi * f * dt)
    amp = (f / f_min) ** (2.0 / 3.0)
    # taper away very early times for stability
    gate = np.clip((t - t[0]) / max(tc - t[0], 1e-12), 0.0, 1.0)
    window = 0.5 - 0.5 * np.cos(np.pi * gate)
    return amp * np.cos(phi) * window
