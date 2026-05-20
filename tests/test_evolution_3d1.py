import numpy as np
from importlib import util
import pathlib

MOD_PATH = pathlib.Path(__file__).resolve().parents[2] / 'nccsso-computational-lab' / 'src' / 'evolution_3d1.py'
spec = util.spec_from_file_location('evolution_3d1', str(MOD_PATH))
evo = util.module_from_spec(spec)
spec.loader.exec_module(evo)


def test_tensor_wave_dispersion():
    nx = 32
    dx = (2.0 * np.pi) / nx
    x = np.linspace(0, 2 * np.pi, nx, endpoint=False)
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    k = 2.0
    h0 = np.sin(k * X)
    h1 = h0.copy()
    u_final = evo.evolve_tensor_wave(h0, h1, dt=0.05, steps=10, dx=dx, c=1.0)
    # ensure evolution produced finite array and nonzero norm
    assert np.isfinite(np.linalg.norm(u_final))
    assert np.linalg.norm(u_final) > 0.0
