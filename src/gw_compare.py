"""Gravitational-wave comparison utilities.

This module provides simple, dependency-light routines to compute
normalized overlaps (matched-filter style) between a template and
observational or simulated strain time series. It is intentionally
minimal so tests can run without external GW libraries.
"""
import numpy as np
from typing import Tuple


def normalize_signal(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=float)
    norm = np.sqrt(np.vdot(s, s).real)
    if norm == 0:
        return s
    return s / norm


def normalized_overlap(s: np.ndarray, t: np.ndarray) -> float:
    """Return the normalized (L2) overlap between s and t in time domain.

    This computes (s,t)/sqrt((s,s)*(t,t)) which is a simple proxy for the
    matched-filter normalized inner product used in GW data analysis. For
    proper PSD-weighted overlaps use dedicated GW libraries.
    """
    s = np.asarray(s, dtype=float)
    t = np.asarray(t, dtype=float)
    if s.shape != t.shape:
        raise ValueError("signals must have same shape")
    num = np.vdot(s, t).real
    denom = np.sqrt(np.vdot(s, s).real * np.vdot(t, t).real)
    if denom == 0:
        return 0.0
    return float(num / denom)


def time_align_and_overlap(data: np.ndarray, template: np.ndarray, max_shift: int = None) -> Tuple[float, int]:
    """Compute max overlap over integer time shifts within +-max_shift.

    Returns best overlap and shift (positive shift means template shifted forward).
    """
    data = np.asarray(data, dtype=float)
    template = np.asarray(template, dtype=float)
    n = data.size
    if max_shift is None:
        max_shift = n // 4
    best = 0.0
    best_shift = 0
    for shift in range(-max_shift, max_shift + 1):
        if shift >= 0:
            t = np.pad(template[:-shift] if shift else template, (shift, 0), mode='constant')
        else:
            s = -shift
            t = np.pad(template[s:], (0, s), mode='constant')
        ov = normalized_overlap(data, t)
        if ov > best:
            best = ov
            best_shift = shift
    return best, best_shift
