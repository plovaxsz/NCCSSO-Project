import numpy as np
from importlib import util
import pathlib

mf_path = pathlib.Path(__file__).resolve().parents[2] / 'nccsso-computational-lab' / 'src' / 'matched_filter.py'
spec = util.spec_from_file_location('matched_filter', str(mf_path))
mf = util.module_from_spec(spec)
spec.loader.exec_module(mf)

map_path = pathlib.Path(__file__).resolve().parents[2] / 'nccsso-computational-lab' / 'src' / 'mapping.py'
spec2 = util.spec_from_file_location('mapping', str(map_path))
mp = util.module_from_spec(spec2)
spec2.loader.exec_module(mp)


def test_mapping_resample_and_overlap():
    # synthetic toy time series: sine wave
    t = np.linspace(0, 1, 256)
    toy = np.sin(2 * np.pi * 50 * t)
    # package as (nt,) to mapping
    strain, fs = mp.toy_field_to_strain(toy, target_fs=1024.0, original_dt=1.0/256.0, method='center', scale=1.0)
    assert fs == 1024.0
    # matched filter with identical template should give high overlap
    snr, ov = mf.matched_filter_snr(strain, strain, fs=fs)
    assert ov > 0.99
