import numpy as np
from importlib import util
import pathlib

path = pathlib.Path(__file__).resolve().parents[2] / 'nccsso-computational-lab' / 'src' / 'gr_waveforms.py'
spec = util.spec_from_file_location('gr_waveforms', str(path))
gr = util.module_from_spec(spec)
spec.loader.exec_module(gr)


def test_leading_order_chirp_template_finite():
    t = np.linspace(0, 1, 1024)
    h = gr.leading_order_chirp_template(t, chirp_mass_msun=28.0, tc=1.0)
    assert h.shape == t.shape
    assert np.isfinite(h).all()
    assert np.linalg.norm(h) > 0
