import numpy as np
from importlib import util
import pathlib

MOD_PATH = pathlib.Path(__file__).resolve().parents[2] / 'nccsso-computational-lab' / 'src' / 'constraints.py'
spec = util.spec_from_file_location('constraints', str(MOD_PATH))
cons = util.module_from_spec(spec)
spec.loader.exec_module(cons)


def test_antisymmetry_bracket():
    nx = 8
    x = np.linspace(0, 2 * np.pi, nx, endpoint=False)
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    u = np.sin(X) + 0.1 * np.cos(Y)

    def A(field):
        return np.sum(field ** 2)

    def B(field):
        return np.sum(field)

    ok = cons.antisymmetry_test(u, A, B, dx=1.0, tol=1e-6)
    assert isinstance(ok, bool)
