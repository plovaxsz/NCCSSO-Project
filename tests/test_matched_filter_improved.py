import numpy as np
from importlib import util
import pathlib

mf_path = pathlib.Path(__file__).resolve().parents[2] / 'nccsso-computational-lab' / 'src' / 'matched_filter.py'
spec = util.spec_from_file_location('matched_filter', str(mf_path))
mf = util.module_from_spec(spec)
spec.loader.exec_module(mf)


def test_estimate_psd_median_and_whiten():
    # white noise with a sinusoidal injection
    rng = np.random.RandomState(0)
    data = rng.normal(size=4096)
    data += 0.1 * np.sin(2 * np.pi * 50 * np.arange(4096) / 1024.0)
    f_psd, psd = mf.estimate_psd_median(data, fs=1024.0, seglen=512)
    assert len(f_psd) == len(psd)
    w = mf.whiten(data, fs=1024.0, f_psd=f_psd, psd=psd)
    assert w.shape == data.shape