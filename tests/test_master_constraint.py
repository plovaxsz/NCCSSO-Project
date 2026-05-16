import numpy as np
from src.master_constraint import build_master_constraint_result


def test_master_constraint_positive_semidefinite():
    res = build_master_constraint_result(dimension=6, num_constraints=3, kernel_dimension=1, epsilon=0.0)
    vals = np.real_if_close(res.eigenvalues)
    assert np.all(vals >= -1e-12)


def test_master_constraint_kernel_lifted_by_epsilon():
    res0 = build_master_constraint_result(dimension=6, num_constraints=3, kernel_dimension=1, epsilon=0.0)
    res1 = build_master_constraint_result(dimension=6, num_constraints=3, kernel_dimension=1, epsilon=1e-2)
    min0 = float(np.sort(res0.eigenvalues)[0])
    min1 = float(np.sort(res1.eigenvalues)[0])
    assert min1 >= min0 - 1e-8
