#!/usr/bin/env python3
"""Parametric Monte Carlo: inject normalized template into Gaussian noise from a PSD.

Generates noise realizations with a given one-sided PSD, injects a unit-norm
template scaled to a target SNR, runs the matched filter, and collects the
recovered SNR distribution.

Usage:
  python scripts/parametric_mc.py --target-snrs 5 10 15 20 --n-realizations 200
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import sys

HERE = Path(__file__).resolve().parent
SRC = (HERE / ".." / "src").resolve()
sys.path.insert(0, str(SRC))

from waveform_models import generate_template  # type: ignore
from matched_filter import (
    estimate_psd_median,
    normalize_template,
    matched_filter_snr,
)


def synthesize_noise_from_psd(psd, fs, n_samples, seed=None):
    """Generate a real time-series noise realization with one-sided PSD `psd`.

    psd: array of one-sided PSD values sampled at frequencies from 0..fs/2.
    Returns time-domain noise of length `n_samples`.
    """
    rng = np.random.default_rng(seed)
    df = fs / n_samples
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    # interpolate PSD to required freqs
    psd = np.asarray(psd)
    if psd.size != freqs.size:
        psd_freqs = np.linspace(0.0, fs / 2.0, psd.size)
        psd_interp = np.interp(freqs, psd_freqs, psd)
    else:
        psd_interp = psd
    psd_interp[psd_interp <= 0] = np.finfo(float).eps
    T = n_samples / fs
    # complex Fourier components for positive freqs
    # variance per complex bin = 0.5 * S_n(f) * T
    std = np.sqrt(0.5 * psd_interp * T)
    # Draw complex gaussian (real and imag ~ N(0,std^2))
    re = rng.normal(scale=std)
    im = rng.normal(scale=std)
    # enforce Hermitian symmetry via irfft input: pass complex array
    freq_domain = re + 1j * im
    # ensure DC and Nyquist are real
    freq_domain[0] = rng.normal(scale=np.sqrt(psd_interp[0] * T)) + 0j
    if n_samples % 2 == 0:
        # Nyquist present at last index
        freq_domain[-1] = rng.normal(scale=np.sqrt(psd_interp[-1] * T)) + 0j
    noise = np.fft.irfft(freq_domain, n=n_samples)
    return noise


def parametric_mc(psd, template, fs=2048.0, target_snr=10.0, n_realizations=200, seed=42):
    n = template.size
    # ensure template is unit-norm under PSD
    tpl_normed, norm = normalize_template(template, fs=fs, psd=psd)
    if norm <= 0:
        raise ValueError("Template norm is zero; cannot normalize")

    # self-check: what SNR do we get for a pure injected template at unit scale?
    snr_signal, _ = matched_filter_snr(tpl_normed, tpl_normed, fs=fs, psd=psd)
    if snr_signal <= 0:
        raise RuntimeError(f"Unexpected signal-only SNR {snr_signal}")
    amp = float(target_snr) / float(snr_signal)

    recovered = []
    for i in range(int(n_realizations)):
        noise = synthesize_noise_from_psd(psd, fs, n, seed=seed + i)
        signal = amp * tpl_normed
        data = noise + signal
        snr, _ = matched_filter_snr(data, tpl_normed, fs=fs, psd=psd)
        recovered.append(float(snr))
    return np.asarray(recovered)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target-snrs", nargs="+", type=float, default=[10.0], help="Target SNRs to inject")
    p.add_argument("--n-realizations", type=int, default=200, help="Number of noise realizations per SNR")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fs", type=float, default=2048.0)
    p.add_argument("--dur", type=float, default=4.0)
    p.add_argument("--chirp-mass", type=float, default=30.0)
    p.add_argument("--out-dir", default=str((HERE / ".." / "results").resolve()))
    p.add_argument("--psd-hdf5", default=None, help="Path to HDF5 time series to estimate PSD from real data")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    fs = float(args.fs)
    dur = float(args.dur)
    n = int(dur * fs)
    t = np.linspace(0.0, dur, n)

    # generate template
    tpl, backend = generate_template(t, chirp_mass_msun=float(args.chirp_mass), model="pn2.5", f_lower=20.0)
    tpl = np.asarray(tpl, dtype=float)

    # build a representative PSD via median estimate from a few white-noise realizations
    if args.psd_hdf5:
        # estimate PSD from provided HDF5 time series using gwpy
        from gwpy.timeseries import TimeSeries
        ts = TimeSeries.read(str(Path(args.psd_hdf5)))
        # resample if necessary
        if float(ts.sample_rate.value) != fs:
            ts = ts.resample(fs)
        # use estimate_psd_median on the real data
        f_psd, P = estimate_psd_median(ts.value, fs=fs, seglen=min(4096, n // 4))
        psd = P
    else:
        rng = np.random.default_rng(args.seed)
        segments = []
        for _ in range(8):
            noise = rng.normal(scale=1e-22, size=n)
            f_psd, P = estimate_psd_median(noise, fs=fs, seglen=min(4096, n // 4))
            segments.append(P)
        psd = np.median(np.vstack(segments), axis=0)

    results = {}
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for snr_t in args.target_snrs:
        print(f"Running parametric MC for target SNR={snr_t}, n={args.n_realizations}")
        rec = parametric_mc(psd, tpl, fs=fs, target_snr=float(snr_t), n_realizations=int(args.n_realizations), seed=args.seed)
        mu = float(np.mean(rec))
        sd = float(np.std(rec, ddof=1))
        results[str(snr_t)] = {"recovered": rec.tolist(), "mean": mu, "std": sd}

        # plot histogram
        plt.figure(figsize=(6, 4))
        plt.hist(rec, bins=30, alpha=0.8, color="C0", density=False)
        plt.axvline(mu, color="k", linestyle="--", label=f"mean={mu:.2f}")
        plt.axvline(snr_t, color="r", linestyle=":", label=f"target={snr_t}")
        plt.xlabel("Recovered SNR")
        plt.ylabel("Counts")
        plt.title(f"Parametric MC: target SNR={snr_t}")
        plt.legend()
        png = out / f"parametric_mc_snr_{int(snr_t)}.png"
        plt.tight_layout()
        plt.savefig(png)
        plt.close()

    # write results summary
    with open(out / "parametric_mc_summary.json", "w", encoding="utf-8") as fh:
        json.dump({"backend": backend, "fs": fs, "dur": dur, "results": results}, fh, indent=2)

    print(f"Wrote summary to {out / 'parametric_mc_summary.json'} and plots to {out}")


if __name__ == "__main__":
    main()
