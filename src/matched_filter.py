"""PSD-weighted matched filter utilities (lightweight, scipy-based).

These use Welch PSD estimates and FFT-based inner products to compute
matched-filter overlaps and SNR proxies. They do not depend on gwpy so
they're suitable for unit tests.
"""
import numpy as np
from typing import Tuple, Optional
import scipy.signal as signal


def estimate_psd(data: np.ndarray, fs: float, nperseg: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    f, Pxx = signal.welch(data, fs=fs, nperseg=nperseg)
    return f, Pxx


def freq_domain_match(inner_data: np.ndarray, inner_template: np.ndarray, psd: np.ndarray, df: float) -> complex:
    """Compute frequency-domain inner product <data|template> = 4 * Re sum(d* h / S_n) df"""
    return 4.0 * np.sum(np.conj(inner_data) * inner_template / psd) * df


def matched_filter_snr(data: np.ndarray, template: np.ndarray, fs: float, psd: Optional[np.ndarray] = None) -> Tuple[float, float]:
    """Compute SNR and normalized overlap between `data` and `template`.

    Returns (snr, overlap) where overlap is the normalized inner product.
    If `psd` is None, estimate PSD from `data` using Welch.
    """
    n = data.size
    # FFT (scale by dt=1/fs to match PSD units from Welch)
    df = fs / n
    dt = 1.0 / fs
    data_f = np.fft.rfft(data) * dt
    templ_f = np.fft.rfft(template) * dt
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    if psd is None:
        # estimate PSD in frequency domain matching freqs via welch on time series
        f_welch, Pxx = estimate_psd(data, fs=fs, nperseg=min(1024, n))
        # interpolate PSD to freqs
        psd_interp = np.interp(freqs, f_welch, Pxx)
    else:
        psd_interp = np.asarray(psd)
        if psd_interp.size != freqs.size:
            psd_freqs = np.linspace(0.0, fs / 2.0, psd_interp.size)
            psd_interp = np.interp(freqs, psd_freqs, psd_interp)
    # avoid zeros
    psd_interp[psd_interp <= 0] = np.finfo(float).eps
    ip = freq_domain_match(data_f, templ_f, psd_interp, df)
    hh = freq_domain_match(templ_f, templ_f, psd_interp, df)
    dd = freq_domain_match(data_f, data_f, psd_interp, df)
    # scalar normalization (real parts)
    hhr = np.real(hh)
    ddr = np.real(dd)
    if hhr <= 0 or ddr <= 0:
        return 0.0, 0.0
    # matched-filter time series (standard frequency-domain construction)
    prod = np.conj(templ_f) * data_f / psd_interp
    sigma = np.sqrt(hhr)
    mf_time = 4.0 * np.fft.irfft(prod, n) * df / (sigma + 1e-30)
    # peak absolute SNR from normalized time series (dimensionless)
    snr_peak = float(np.max(np.abs(mf_time)))
    # normalized overlap (phase-agnostic)
    ip_abs = np.abs(ip)
    overlap = float(ip_abs / np.sqrt(hhr * ddr))
    return snr_peak, overlap


def bootstrap_peak_snr_ci(
    data: np.ndarray,
    template: np.ndarray,
    fs: float,
    n_resamples: int = 200,
    block_size: int | None = None,
    random_state: int = 1234,
) -> dict:
    """Estimate uncertainty on the peak SNR via block bootstrap.

    We resample contiguous blocks of the observed strain series with
    replacement, preserve short-range correlation, and recompute the peak
    matched-filter SNR. The returned interval is empirical (2.5%, 97.5%).
    """
    x = np.asarray(data, dtype=float)
    h = np.asarray(template, dtype=float)
    n = x.size
    if block_size is None:
        block_size = max(64, n // 16)
    block_size = max(8, min(block_size, n))
    rng = np.random.default_rng(random_state)
    starts = np.arange(0, n - block_size + 1)
    if starts.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "samples": []}
    samples = []
    for _ in range(int(n_resamples)):
        pieces = []
        while sum(len(p) for p in pieces) < n:
            s = int(rng.choice(starts))
            pieces.append(x[s:s + block_size])
        xb = np.concatenate(pieces)[:n]
        snr_b, _ = matched_filter_snr(xb, h[:n], fs=fs)
        samples.append(float(snr_b))
    arr = np.asarray(samples, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "ci_low": float(np.quantile(arr, 0.025)),
        "ci_high": float(np.quantile(arr, 0.975)),
        "samples": arr.tolist(),
    }


def estimate_psd_median(data: np.ndarray, fs: float, seglen: int = 1024, overlap: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate PSD using median-averaged Welch segments for robustness."""
    step = int(seglen * (1 - overlap))
    n = len(data)
    segments = []
    for start in range(0, n - seglen + 1, step):
        seg = data[start:start+seglen]
        f, P = signal.welch(seg, fs=fs, nperseg=seglen)
        segments.append(P)
    P_med = np.median(np.vstack(segments), axis=0)
    return f, P_med


def estimate_psd_from_detectors(detector_data, fs: float, seglen: int = 1024, overlap: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate and combine PSDs across multiple detectors using median aggregation."""
    psds = []
    f_ref = None
    for data in detector_data:
        f, P = estimate_psd_median(np.asarray(data), fs=fs, seglen=seglen, overlap=overlap)
        if f_ref is None:
            f_ref = f
        psds.append(P)
    return f_ref, np.median(np.vstack(psds), axis=0)


def apply_spectral_gating(data: np.ndarray, fs: float, notch_freqs=(60.0, 120.0, 180.0), q: float = 30.0) -> np.ndarray:
    """Remove strong spectral lines using notch filters before PSD estimation."""
    x = np.asarray(data, dtype=float)
    y = x.copy()
    nyq = 0.5 * fs
    for f0 in notch_freqs:
        if f0 <= 0 or f0 >= nyq:
            continue
        b, a = signal.iirnotch(f0 / nyq, q)
        y = signal.filtfilt(b, a, y)
    return y


def whiten(data: np.ndarray, fs: float, f_psd: np.ndarray, psd: np.ndarray) -> np.ndarray:
    """Whiten time series using frequency-domain PSD (interpolated).

    Returns real-valued whitened time series of same length.
    """
    n = data.size
    dt = 1.0 / fs
    data_f = np.fft.rfft(data) * dt
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    psd_interp = np.interp(freqs, f_psd, psd)
    psd_interp[psd_interp <= 0] = np.finfo(float).eps
    white_f = data_f / np.sqrt(psd_interp / 2.0)
    white_t = np.fft.irfft(white_f, n)
    return white_t


def matched_filter_with_psd(data: np.ndarray, template: np.ndarray, fs: float, f_psd: Optional[np.ndarray] = None, psd_arr: Optional[np.ndarray] = None) -> Tuple[float, float]:
    """Wrapper that estimates PSD if not provided and returns SNR and overlap.
    Uses median PSD estimator for robustness.
    """
    if psd_arr is None or f_psd is None:
        f_psd, psd_arr = estimate_psd_median(data, fs=fs, seglen=min(4096, len(data)//4))
    snr, overlap = matched_filter_snr(data, template, fs=fs, psd=psd_arr)
    return snr, overlap


def template_norm(template: np.ndarray, fs: float, psd: Optional[np.ndarray] = None) -> float:
    """Compute the matched-filter template norm sqrt(<h|h>) using a PSD.

    If `psd` is None, assume white noise and compute simple L2-derived proxy.
    Returns the scalar norm (positive float).
    """
    n = template.size
    df = fs / n
    templ_f = np.fft.rfft(template)
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    if psd is None:
        # white-noise proxy: use constant PSD equal to variance 1
        psd_interp = np.ones_like(freqs)
    else:
        psd_arr = np.asarray(psd)
        if psd_arr.size != freqs.size:
            psd_freqs = np.linspace(0.0, fs / 2.0, psd_arr.size)
            psd_interp = np.interp(freqs, psd_freqs, psd_arr)
        else:
            psd_interp = psd_arr
    psd_interp[psd_interp <= 0] = np.finfo(float).eps
    hh = freq_domain_match(templ_f, templ_f, psd_interp, df)
    hh_r = float(np.real(hh))
    if hh_r <= 0:
        return 0.0
    return float(np.sqrt(hh_r))


def normalize_template(template: np.ndarray, fs: float, psd: Optional[np.ndarray] = None) -> tuple[np.ndarray, float]:
    """Return (template_normalized, norm) where template_normalized has unit
    matched-filter norm under the provided PSD (or white-noise proxy if None)."""
    tpl = np.asarray(template, dtype=float)
    norm = template_norm(tpl, fs=fs, psd=psd)
    if norm <= 0:
        return tpl, 0.0
    return tpl / norm, norm


def matched_filter_multi_detector(detector_data, template: np.ndarray, fs: float, seglen: int = 1024, overlap: float = 0.5, notch_freqs=(60.0, 120.0, 180.0)) -> Tuple[float, float]:
    """Apply line removal, estimate median PSD across detectors, and compute overlap."""
    gated = [apply_spectral_gating(np.asarray(d), fs=fs, notch_freqs=notch_freqs) for d in detector_data]
    f_psd, psd = estimate_psd_from_detectors(gated, fs=fs, seglen=seglen, overlap=overlap)
    # Diagnostic prints: data/psd/template stats to debug SNR scaling issues
    data0 = np.asarray(gated[0], dtype=float)
    print(f"[diagnostic] data: min={data0.min():.2e}, max={data0.max():.2e}, std={data0.std():.2e}")
    print(f"[diagnostic] PSD (median): min={psd.min():.2e}, max={psd.max():.2e}, median={np.median(psd):.2e}")

    # Inspect template before normalization
    tpl = np.asarray(template[: len(data0)], dtype=float)
    tpl_l2 = float(np.linalg.norm(tpl))
    tpl_mf_norm = float(template_norm(tpl, fs=fs, psd=psd))
    print(f"[diagnostic] template: l2_norm={tpl_l2:.2e}, mf_norm={tpl_mf_norm:.2e}")

    # Whitening diagnostic
    try:
        data_white = whiten(data0, fs=fs, f_psd=f_psd, psd=psd)
        print(f"[diagnostic] whitened data: std={data_white.std():.2e}")
    except Exception as e:
        print(f"[diagnostic] whitening failed: {e}")

    # Compute inner products directly for diagnostics
    n = data0.size
    df = fs / n
    data_f = np.fft.rfft(data0)
    templ_f = np.fft.rfft(tpl)
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    psd_interp = np.interp(freqs, f_psd, psd)
    psd_interp[psd_interp <= 0] = np.finfo(float).eps
    ip = freq_domain_match(data_f, templ_f, psd_interp, df)
    hh = freq_domain_match(templ_f, templ_f, psd_interp, df)
    dd = freq_domain_match(data_f, data_f, psd_interp, df)
    hhr = np.real(hh)
    ddr = np.real(dd)
    ip_abs = abs(ip)
    calc_snr = float(ip_abs / np.sqrt(hhr)) if hhr > 0 else float('nan')
    print(f"[diagnostic] <d|h>={ip:.2e}, <h|h>={hhr:.2e}, <d|d>={ddr:.2e}, implied_snr={calc_snr:.2e}")

    # normalize template under the estimated PSD to ensure unit matched-filter norm
    tpl_normed, _ = normalize_template(tpl, fs=fs, psd=psd)
    print(f"[diagnostic] template after normalization: l2_norm={np.linalg.norm(tpl_normed):.2e}, mf_norm={template_norm(tpl_normed, fs=fs, psd=psd):.2e}")

    # use first detector's gated data for matched filter score after PSD estimate
    snr, ov = matched_filter_with_psd(data0, tpl_normed, fs=fs, f_psd=f_psd, psd_arr=psd)
    print(f"[diagnostic] matched_filter result: snr={snr:.6g}, overlap={ov:.6g}")
    return snr, ov
