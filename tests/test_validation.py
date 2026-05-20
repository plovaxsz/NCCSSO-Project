from pathlib import Path

import numpy as np

from src.literature_data import ValidationRegistry
from src.validation_matrix import ValidationMatrix


def test_validation_registry_has_core_notebooks():
    for key in [
        "01_minisuperspace_clifford_factorization",
        "02_two_point_spectral_triple",
        "03_master_constraint_spectrum",
        "04_graph_refinement_sheaf_model",
        "05_anomaly_cocycle_toy_model",
        "06_semiclassical_limit_parameter_sweep",
    ]:
        sources = ValidationRegistry.get_sources_for_notebook(key)
        assert "real" in sources and "synthetic" in sources
        assert sources["real"]


def test_validation_matrix_phase1_and_phase2_placeholders():
    ValidationMatrix.NOTEBOOK_VALIDATIONS.clear()
    ValidationMatrix.initialize_phase1()
    ValidationMatrix.initialize_phase2_placeholders()

    assert "01_minisuperspace_clifford_factorization" in ValidationMatrix.NOTEBOOK_VALIDATIONS
    assert "06_semiclassical_limit_parameter_sweep" in ValidationMatrix.NOTEBOOK_VALIDATIONS

    report = ValidationMatrix.run_phase1_with_synthetic(
        {
            "01_minisuperspace_clifford_factorization": {"clifford_dimension": 16, "eig_l2_rel": np.array([1.0, 2.0, 3.0])},
            "02_two_point_spectral_triple": {"distance_rel": np.array([1.0, 2.0, 3.0])},
            "03_master_constraint_spectrum": {"constraint_gap_rel": np.array([1.0, 2.0, 3.0])},
            "04_graph_refinement_sheaf_model": {"dirac_compatibility_rel": np.array([1.0, 2.0, 3.0])},
            "05_anomaly_cocycle_toy_model": {"obstruction_rel": np.array([1.0, 2.0, 3.0])},
            "06_semiclassical_limit_parameter_sweep": {"classical_error_rel": np.array([1.0, 2.0, 3.0])},
        },
        {
            "01_minisuperspace_clifford_factorization": {"clifford_dimension": 16, "eig_l2_rel": np.array([1.0, 2.0, 3.0])},
            "02_two_point_spectral_triple": {"distance_rel": np.array([1.0, 2.0, 3.0])},
            "03_master_constraint_spectrum": {"constraint_gap_rel": np.array([1.0, 2.0, 3.0])},
            "04_graph_refinement_sheaf_model": {"dirac_compatibility_rel": np.array([1.0, 2.0, 3.0])},
            "05_anomaly_cocycle_toy_model": {"obstruction_rel": np.array([1.0, 2.0, 3.0])},
            "06_semiclassical_limit_parameter_sweep": {"classical_error_rel": np.array([1.0, 2.0, 3.0])},
        },
    )
    assert report["01_minisuperspace_clifford_factorization"]["pass"] is True


def test_validation_notebook_has_expected_markers():
    candidates = [Path("notebooks/07_validation_real_vs_synthetic_stratified.ipynb"), Path("nccsso-computational-lab/notebooks/07_validation_real_vs_synthetic_stratified.ipynb")]
    found = False
    for notebook_path in candidates:
        if notebook_path.exists():
            text = notebook_path.read_text(encoding="utf-8")
            if "Validation: Real vs Synthetic" in text and (
                "results/validation_phase1_report.json" in text or "results/real_data_only_report.json" in text
            ):
                found = True
                break
    assert found
