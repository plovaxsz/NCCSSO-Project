#!/usr/bin/env python3
"""Run a smoke benchmark for one synthetic event using PN2.5/IMR template.

Generates a PN2.5 template (or fallback), injects into Gaussian noise, runs
the matched filter, computes bootstrap CI, and saves results to results/.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import sys

HERE = Path(__file__).resolve().parent
SRC = (HERE / ".." / "src").resolve()
sys.path.insert(0, str(SRC))

from waveform_models import generate_template  # type: ignore
from matched_filter import matched_filter_snr, bootstrap_peak_snr_ci, estimate_psd_median, normalize_template  # type: ignore


def main():
    out = (HERE / ".." / "results").resolve()
    out.mkdir(parents=True, exist_ok=True)

    fs = 2048.0
    dur = 4.0
    t = np.linspace(0.0, dur, int(dur * fs))

    tpl, backend = generate_template(t, chirp_mass_msun=30.0, model="pn2.5", f_lower=20.0)
    tpl = np.asarray(tpl, dtype=float)

    rng = np.random.default_rng(2026)
    noise = rng.normal(scale=1e-22, size=t.size)
    # estimate PSD from the noise realization to normalize template
    f_psd, psd = estimate_psd_median(noise, fs=fs, seglen=min(4096, len(noise)//4))
    tpl_normed, tpl_norm = normalize_template(tpl, fs=fs, psd=psd)
    # choose amplitude to produce moderate SNR (~10)
    desired = 10.0
    amp = desired / tpl_norm if tpl_norm > 0 else 1.0
    signal = tpl_normed * amp
    data = noise + signal

    snr, overlap = matched_filter_snr(data, tpl_normed, fs=fs, psd=psd)
    ci = bootstrap_peak_snr_ci(data, tpl_normed, fs=fs, n_resamples=200)

    result = {
        "backend": backend,
        "snr": float(snr),
        "overlap": float(overlap),
        "ci": ci,
    }

    with open(out / "smoke_event_result.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
