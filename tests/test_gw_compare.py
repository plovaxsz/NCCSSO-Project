import numpy as np
from importlib import util
import pathlib

MOD_PATH = pathlib.Path(__file__).resolve().parents[2] / 'nccsso-computational-lab' / 'src' / 'gw_compare.py'
spec = util.spec_from_file_location('gw_compare', str(MOD_PATH))
gw = util.module_from_spec(spec)
spec.loader.exec_module(gw)


def test_normalized_overlap_perfect():
    t = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 1024))
    s = t.copy()
    ov = gw.normalized_overlap(s, t)
    assert abs(ov - 1.0) < 1e-12


def test_time_align_and_overlap_shift():
    t = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 512))
    # shift template by 10 samples
    shift = 10
    templ = np.pad(t[:-shift], (shift, 0), mode='constant')
    ov, sh = gw.time_align_and_overlap(templ, t, max_shift=20)
    assert ov > 0.99
    # allow either sign convention for detected shift
    assert abs(abs(sh) - shift) <= 1
