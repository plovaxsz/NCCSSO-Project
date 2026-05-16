import os
from src.matlab_stubs_converted import (
    minisuperspace_clifford_factorization_py,
    master_constraint_spectrum_py,
    graph_refinement_model_py,
)


def test_minisuperspace_conversion(tmp_path):
    res = minisuperspace_clifford_factorization_py(save_plot=True)
    assert "a" in res and len(res["a"]) == 200
    assert (os.path.exists("results/plots/matlab_minisuperspace_W.png"))


def test_master_constraint_conversion():
    res = master_constraint_spectrum_py(save_plot=True)
    assert "eigenvalues" in res
    assert res["eigenvalues"].shape[0] == 6


def test_graph_refinement_conversion():
    res = graph_refinement_model_py(save_plot=True)
    assert "G1" in res and "G2" in res
    assert len(res["G1"].nodes) == 3
