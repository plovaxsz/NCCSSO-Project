#!/usr/bin/env python3
"""PN2.5 smoke test: generate a template using `waveform_models.generate_template`.

Detects whether `pycbc` or `lalsimulation` backends are available and reports
the chosen backend. Saves a small numpy array and metadata to
`nccsso-computational-lab/results/pn25_smoke.*`.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = (HERE / ".." / "src").resolve()
sys.path.insert(0, str(SRC))

from waveform_models import generate_template  # type: ignore


def main() -> int:
    t = np.linspace(0.0, 8.0, int(8.0 * 4096))
    out_dir = (HERE / ".." / "results").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        wf, backend = generate_template(t, chirp_mass_msun=28.0, model="pn2.5", f_lower=20.0)
    except Exception as exc:
        print("Template generation failed:", exc)
        return 2

    wf = np.asarray(wf, dtype=float)
    stats = {
        "backend": backend,
        "samples": int(wf.size),
        "duration_s": float(t[-1] - t[0]),
        "sample_rate": float(1.0 / (t[1] - t[0])) if wf.size > 1 else None,
        "max": float(np.max(wf)),
        "min": float(np.min(wf)),
        "rms": float(np.sqrt(np.mean(wf ** 2))),
    }

    np.save(out_dir / "pn25_smoke.npy", wf)
    with open(out_dir / "pn25_smoke.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)

    print("PN2.5 smoke test complete.")
    print("Backend:", backend)
    print("Stats:", json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
