"""Mapping utilities converting toy-model outputs to detector strain proxies.

Provide simple, configurable mappings: spatial sampling, global scaling,
resampling to a target sampling rate, and windowing.
"""
import numpy as np
import scipy.signal as signal
from typing import Tuple


def toy_field_to_strain(field: np.ndarray, target_fs: float, original_dt: float = 1.0, method: str = 'center', scale: float = 1.0) -> Tuple[np.ndarray, float]:
    """Convert a spatial field array to a 1D strain time series.

    Parameters
    ----------
    field: ndarray
        If 3D+time, expects shape (nt, nx, ny, nz) or if spatial-only, picks a single timeseries.
    target_fs: float
        Desired sampling frequency for output strain.
    original_dt: float
        Time spacing in the toy-model data (seconds).
    method: str
        How to reduce spatial data to scalar: 'center' | 'avg' | 'sum'.
    scale: float
        Multiplicative scaling factor to convert internal units to strain amplitude.

    Returns
    -------
    (strain, fs)
    """
    arr = np.asarray(field)
    if arr.ndim == 4:
        # assume (nt, nx, ny, nz)
        ts = None
        if method == 'center':
            nt, nx, ny, nz = arr.shape
            ts = arr[:, nx//2, ny//2, nz//2]
        elif method == 'avg':
            ts = arr.mean(axis=(1,2,3))
        else:
            ts = arr.sum(axis=(1,2,3))
    elif arr.ndim == 1:
        ts = arr
    else:
        # fallback: flatten spatial domain and average
        ts = arr.reshape((arr.shape[0], -1)).mean(axis=1)

    # resample to target_fs
    orig_fs = 1.0 / original_dt
    if abs(orig_fs - target_fs) > 1e-6:
        num = int(round(len(ts) * target_fs / orig_fs))
        ts_rs = signal.resample(ts, num)
    else:
        ts_rs = ts
    strain = scale * ts_rs
    return strain, target_fs
