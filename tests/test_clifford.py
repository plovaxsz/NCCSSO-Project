import numpy as np
from src.clifford import two_point_dirac, two_point_commutator, connes_distance_two_point


def test_two_point_dirac_eigenvalues():
    D = two_point_dirac(2.0)
    vals = np.linalg.eigvalsh(D)
    assert np.allclose(sorted(vals), [-2.0, 2.0])


def test_commutator_norm_relation():
    m = 1.5
    a1, a2 = 0.2, -0.8
    comm = two_point_commutator(m, a1, a2)
    norm = np.linalg.norm(comm, ord=2)
    assert np.isclose(norm, abs(m) * abs(a1 - a2))


def test_connes_distance():
    assert connes_distance_two_point(2.0) == 0.5
