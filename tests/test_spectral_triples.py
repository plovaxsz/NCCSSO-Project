import numpy as np
from src.spectral_triples import sweep_two_point_geometry


def test_sweep_two_point_geometry_monotonic():
    masses = np.linspace(0.5, 3.0, 10)
    result = sweep_two_point_geometry(masses, delta_a=1.0)
    # distance = 1/m, so distances should decrease as mass increases
    assert np.all(np.diff(result.distances) < 0)
    # commutator norm should increase with mass
    assert np.all(np.diff(result.commutator_norms) > 0)
