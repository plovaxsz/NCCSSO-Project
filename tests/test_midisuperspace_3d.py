import numpy as np
from importlib import util
import pathlib

# import prototype via path
MOD_PATH = pathlib.Path(__file__).resolve().parents[2] / 'nccsso-computational-lab' / 'src' / 'midisuperspace_3d.py'
spec = util.spec_from_file_location('midisuperspace_3d', str(MOD_PATH))
mid = util.module_from_spec(spec)
spec.loader.exec_module(mid)


def test_laplacian_eigenvalue():
    nx = 16
    # grid spacing consistent with domain [0,2pi)
    dx = (2.0 * np.pi) / nx
    x = np.linspace(0, 2 * np.pi, nx, endpoint=False)
    kx = 2.0
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    u = np.sin(kx * X)
    lap = mid.laplacian(u, dx)
    # For the discrete central difference Laplacian with periodic BCs,
    # the eigenvalue for mode k is -(2/dx^2)*(1 - cos(k*dx)).
    eig = - (2.0 / (dx * dx)) * (1.0 - np.cos(kx * dx))
    approx = eig * u
    err = np.linalg.norm(lap - approx) / (np.linalg.norm(approx) + 1e-12)
    assert err < 1e-6
