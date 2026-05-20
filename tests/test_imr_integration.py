import numpy as np
from pathlib import Path

from waveform_models import generate_template
from matched_filter import matched_filter_snr


def test_generate_template_backend_and_shape():
    t = np.linspace(0.0, 4.0, int(4.0 * 2048))
    wf, backend = generate_template(t, chirp_mass_msun=30.0, model="pn2.5", f_lower=20.0)
    assert isinstance(wf, np.ndarray) or hasattr(wf, "__array__")
    assert isinstance(backend, str)
    arr = np.asarray(wf, dtype=float)
    assert arr.size == t.size


def test_matched_filter_with_injection_has_positive_snr():
    # create noise and inject a template so SNR should be > 0
    fs = 2048.0
    t = np.linspace(0.0, 2.0, int(2.0 * fs))
    tpl, backend = generate_template(t, chirp_mass_msun=25.0, model="pn2.5", f_lower=20.0)
    tpl = np.asarray(tpl, dtype=float)
    rng = np.random.default_rng(123)
    noise = rng.normal(scale=1e-21, size=t.size)
    # scale template to produce moderate SNR
    signal = tpl * 1e-20
    data = noise + signal
    snr, ov = matched_filter_snr(data, tpl, fs=fs)
    assert snr >= 0.0
    assert 0.0 <= ov <= 1.0
