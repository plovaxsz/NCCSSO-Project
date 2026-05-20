"""GWOSC data fetcher using gwpy/gwosc.

Provides a small helper to download event-centered strain time series
from the GW Open Science Center and save them as NumPy arrays with
minimal metadata.
"""
import json
import os
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import scipy.signal as signal

try:
    from gwosc.datasets import event_gps
except Exception:
    event_gps = None

try:
    from gwpy.timeseries import TimeSeries
except Exception:
    TimeSeries = None

import requests


def _cache_dir(event_name: str, detector: str, window: float, out_dir: str) -> Path:
    safe_event = event_name.replace('/', '_')
    return Path(out_dir) / safe_event / detector / f"{int(window)}s"


def _cache_path(event_name: str, detector: str, window: float, out_dir: str) -> Path:
    return _cache_dir(event_name, detector, window, out_dir) / "strain.npy"


def remove_spectral_lines(data: np.ndarray, fs: float, line_freqs: Sequence[float] = (60.0, 120.0, 180.0), q: float = 30.0) -> np.ndarray:
    """Apply notch filters to common spectral lines (e.g. mains harmonics)."""
    x = np.asarray(data, dtype=float)
    y = x.copy()
    nyq = 0.5 * fs
    for f0 in line_freqs:
        if f0 <= 0 or f0 >= nyq:
            continue
        b, a = signal.iirnotch(f0 / nyq, q)
        y = signal.filtfilt(b, a, y)
    return y


def fetch_event(event_name: str, detector: str = 'H1', window: float = 8.0, out_dir: str = 'data/gw', use_cache: bool = True, verbose: bool = True) -> dict:
    """Fetch a short stretch around an event and write .npy files.

    Parameters
    ----------
    event_name: str
        Name known to GWOSC (e.g., 'GW150914').
    detector: str
        Detector label (H1, L1, V1).
    window: float
        Duration in seconds centered on the event GPS time.
    out_dir: str
        Directory to write `{event}_{detector}_strain.npy` and metadata.

    Returns
    -------
    dict
        Metadata including file paths and GPS interval.
    """
    if event_gps is None:
        raise ImportError("gwosc is required to resolve event GPS time. Install with `pip install gwosc`.")

    gps = event_gps(event_name)
    start = gps - window / 2.0
    end = gps + window / 2.0
    fname = _cache_path(event_name, detector, window, out_dir)
    meta_fname = fname.with_suffix('.meta.json')

    os.makedirs(fname.parent, exist_ok=True)

    if use_cache and fname.exists() and meta_fname.exists():
        if verbose:
            print(f"[gw_fetch] cache hit: {fname}")
        with open(meta_fname, 'r') as f:
            meta = json.load(f)
        meta['file'] = str(fname)
        if 'source_url' in meta and 'official_dataset' in meta:
            return meta
        if verbose:
            print(f"[gw_fetch] cache metadata incomplete; refreshing {fname}")

    if verbose:
        print(f"[gw_fetch] downloading {event_name} {detector} GPS {start:.3f}..{end:.3f}")

    if TimeSeries is not None:
        ts = TimeSeries.fetch_open_data(detector, start, end, cache=True)
        data = ts.value
        sampling_rate = float(ts.sample_rate.value)
        source_url = 'gwpy:fetch_open_data'
        event_version = None
    else:
        data, sampling_rate, source_url, event_version = _fetch_event_raw_http(event_name, detector, start, end, verbose=verbose)

    np.save(fname, data)
    meta = {
        'event': event_name,
        'detector': detector,
        'gps_start': float(start),
        'gps_end': float(end),
        'sampling_rate': float(sampling_rate),
        'n_samples': int(len(data)),
        'file': str(fname),
        'source_url': source_url,
        'event_version': event_version,
        'official_dataset': True,
    }
    with open(meta_fname, 'w') as f:
        json.dump(meta, f, indent=2)
    return meta


def fetch_event_multi(event_name: str, detectors: Sequence[str] = ('H1', 'L1'), window: float = 8.0, out_dir: str = 'data/gw', use_cache: bool = True, verbose: bool = True) -> List[dict]:
    """Fetch the same event for multiple detectors with progress reporting."""
    metas: List[dict] = []
    for det in detectors:
        if verbose:
            print(f"[gw_fetch] detector {det} ({len(metas)+1}/{len(detectors)})")
        metas.append(fetch_event(event_name, detector=det, window=window, out_dir=out_dir, use_cache=use_cache, verbose=verbose))
    return metas


def combine_detector_psd(psd_list: Sequence[np.ndarray]) -> np.ndarray:
    """Combine detector PSDs using element-wise median for robustness."""
    arr = np.vstack([np.asarray(p) for p in psd_list])
    return np.median(arr, axis=0)


def _fetch_event_raw_http(event_name: str, detector: str, start: float, end: float, verbose: bool = True):
    """Fetch official GWOSC open data via raw HTTP and extract strain from HDF5.

    This is a fallback path for environments where gwpy cannot be built.
    """
    try:
        from gwosc.api.v2 import fetch_event_strain_data, fetch_event_versions
    except Exception as exc:
        raise ImportError("gwosc is required for raw HTTP fallback") from exc

    # Search through official versions from newest to older releases until a real strain file exists.
    chosen = None
    chosen_meta = None
    chosen_version = None
    versions = []
    try:
        versions = sorted(
            [int(v.get('version', 0)) for v in fetch_event_versions(event_name, host='https://gwosc.org')],
            reverse=True,
        )
    except Exception:
        versions = [4, 3, 2, 1]

    for ver in versions:
        try:
            records = list(fetch_event_strain_data(event_name, detector=detector, version=ver, sample_rate=4096, duration=32, host='https://gwosc.org'))
        except Exception:
            continue
        if records:
            chosen_meta = records[0]
            chosen = chosen_meta['download_url']
            chosen_version = ver
            if verbose:
                print(f"[gw_fetch] using official GWOSC file version v{ver}: {chosen}")
            break
    if chosen is None:
        raise RuntimeError(f"No official GWOSC strain file found for {event_name} {detector}")

    r = requests.get(chosen, timeout=120)
    r.raise_for_status()
    tmp_hdf = Path(chosen.split('/')[-1])
    tmp_hdf.write_bytes(r.content)

    import h5py
    with h5py.File(tmp_hdf, 'r') as f:
        # Common GWOSC layout: strain/Strain or strain data in datasets.
        if 'strain' in f and 'Strain' in f['strain']:
            data = np.array(f['strain']['Strain'])
            if 'Xspacing' in f['strain'].attrs:
                dx = float(f['strain'].attrs['Xspacing'])
                sampling_rate = 1.0 / dx
            else:
                sampling_rate = 4096.0
        else:
            # search for first 1D dataset named 'strain' or 'Strain'
            data = None
            for key in f.keys():
                obj = f[key]
                if hasattr(obj, 'shape') and len(obj.shape) == 1:
                    data = np.array(obj)
                    break
            if data is None:
                raise RuntimeError(f"Could not locate strain dataset in {tmp_hdf}")
            sampling_rate = 4096.0

    try:
        tmp_hdf.unlink()
    except Exception:
        pass
    return data, sampling_rate, chosen, chosen_version
