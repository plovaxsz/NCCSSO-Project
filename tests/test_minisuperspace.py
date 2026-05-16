import numpy as np
from src.minisuperspace import build_minisuperspace_model


def test_minisuperspace_build_and_spectra():
    a = np.linspace(0.4, 5.0, 80)
    model = build_minisuperspace_model("test", a, kind="linear", k=0.8)
    assert model.h_plus.shape[0] == a.size
    assert model.h_minus.shape[0] == a.size
    assert model.eigvals_plus.size > 0
    assert model.eigvals_minus.size > 0
