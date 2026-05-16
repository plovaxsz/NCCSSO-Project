"""Shared numerical helpers and filesystem utilities."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
TABLES_DIR = RESULTS_DIR / "tables"
SPECTRA_DIR = RESULTS_DIR / "spectra"
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def ensure_output_dirs() -> None:
    """Create all standard output directories used by the lab."""
    for path in [PLOTS_DIR, TABLES_DIR, SPECTRA_DIR, DATA_RAW_DIR, DATA_PROCESSED_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> np.random.Generator:
    """Return a reproducible NumPy random generator."""
    return np.random.default_rng(seed)


def finite_difference_first_derivative(n: int, dx: float, periodic: bool = False) -> np.ndarray:
    """Central first-derivative matrix on a 1D grid."""
    d = np.zeros((n, n), dtype=float)
    coef = 1.0 / (2.0 * dx)
    for i in range(n):
        left = i - 1
        right = i + 1
        if periodic:
            d[i, left % n] = -coef
            d[i, right % n] = coef
        else:
            if left >= 0:
                d[i, left] = -coef
            if right < n:
                d[i, right] = coef
    return d


def finite_difference_second_derivative(n: int, dx: float, periodic: bool = False) -> np.ndarray:
    """Central second-derivative matrix on a 1D grid."""
    d2 = np.zeros((n, n), dtype=float)
    coef = 1.0 / (dx * dx)
    for i in range(n):
        d2[i, i] = -2.0 * coef
        left = i - 1
        right = i + 1
        if periodic:
            d2[i, left % n] = coef
            d2[i, right % n] = coef
        else:
            if left >= 0:
                d2[i, left] = coef
            if right < n:
                d2[i, right] = coef
    return d2


def normalize_vector(vec: np.ndarray) -> np.ndarray:
    """Normalize a vector in the Euclidean norm."""
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec.copy()
    return vec / norm


def save_table_csv(df: pd.DataFrame, path: Path) -> None:
    """Save a pandas DataFrame to CSV after creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


@dataclass(frozen=True)
class SpectrumSummary:
    """Small container for spectral diagnostics."""

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray | None = None

    @property
    def gap(self) -> float:
        if self.eigenvalues.size < 2:
            return float("nan")
        sorted_vals = np.sort(np.real_if_close(self.eigenvalues))
        return float(sorted_vals[1] - sorted_vals[0])
