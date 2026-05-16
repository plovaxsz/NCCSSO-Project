import numpy as np

from src.ai_layer import (
    build_graph_structure_classifier,
    build_phase_surrogate,
    fit_pca_anomaly_detector,
    extract_graph_report_features,
    extract_report_features,
    score_graph_structure_classifier,
    score_report_collection,
)


def _sample_reports():
    return [
        {
            "notebook": "n1",
            "metrics": {"a": 0.05, "b": 0.1},
            "real": {"plus": [1.0, 2.0, 3.0]},
            "synthetic": {"plus": [1.1, 2.1, 3.1]},
        },
        {
            "notebook": "n2",
            "metrics": {"a": 0.15, "b": 0.2},
            "real": {"plus": [2.0, 4.0, 6.0]},
            "synthetic": {"plus": [2.3, 4.2, 6.1]},
        },
        {
            "notebook": "n3",
            "metrics": {"a": 0.3, "b": 0.35},
            "real": {"plus": [3.0, 6.0, 9.0]},
            "synthetic": {"plus": [3.8, 6.7, 9.4]},
        },
    ]


def _sample_phase2_report():
    return {
        "notebook": "04_graph_refinement_sheaf_model",
        "metric": "dirac_compatibility_rel",
        "error": 0.05481160547601811,
        "threshold": 0.25,
        "graph_spectrum_rel": {"error": 2.1409462036691416, "threshold": 0.2},
        "graph_edit_distance_rel": {"error": 0.6666666666666666, "threshold": 0.5},
        "adjacency_spectrum_rel": 3.9252311467066615e-16,
        "laplacian_spectrum_rel": 2.9999999999969997,
        "harvest_preview": {"isham_master_errors": 4, "atiyah_obstruction_extended": 10},
    }


def test_extract_report_features_shape():
    feats = extract_report_features(_sample_reports()[0])
    assert feats.shape == (8,)
    assert np.isfinite(feats).all()


def test_build_phase_surrogate_confidence_ordering():
    reports = _sample_reports()
    surrogate = build_phase_surrogate(reports)
    scores = [surrogate.predict_confidence(report) for report in reports]
    assert len(scores) == 3
    assert all(0.0 <= score <= 1.0 for score in scores)
    assert scores[0] >= scores[-1]


def test_score_report_collection_returns_anomaly_scores():
    reports = _sample_reports()
    surrogate = build_phase_surrogate(reports)
    scored = score_report_collection(surrogate, reports)
    assert len(scored) == len(reports)
    assert all("confidence" in item and "anomaly_score" in item for item in scored)
    assert all(0.0 <= item["confidence"] <= 1.0 for item in scored)


def test_pca_anomaly_detector_is_deterministic_and_scores_outlier_higher():
    reports = _sample_reports()
    detector = fit_pca_anomaly_detector(reports)
    base_score = detector.anomaly_score(reports[0])
    outlier = {**reports[0], "metrics": {"a": 2.5, "b": 3.0}, "real": {"plus": [12.0, 24.0, 48.0]}}
    outlier_score = detector.anomaly_score(outlier)
    assert detector.reconstruction_error(reports[0]) >= 0.0
    assert outlier_score >= base_score


def test_graph_structure_classifier_scores_reference_report_higher_than_perturbed():
    phase2_report = _sample_phase2_report()
    classifier = build_graph_structure_classifier(phase2_report)
    perturbed = {
        **phase2_report,
        "graph_spectrum_rel": {"error": phase2_report["graph_spectrum_rel"]["error"] * 1.5},
        "graph_edit_distance_rel": {"error": phase2_report["graph_edit_distance_rel"]["error"] * 1.8},
        "adjacency_spectrum_rel": phase2_report["adjacency_spectrum_rel"] * 0.1,
        "laplacian_spectrum_rel": phase2_report["laplacian_spectrum_rel"] * 1.8,
        "harvest_preview": {"isham_master_errors": 1, "atiyah_obstruction_extended": 1},
    }
    ref_score = score_graph_structure_classifier(classifier, phase2_report)
    perturbed_score = score_graph_structure_classifier(classifier, perturbed)
    assert ref_score["probability"] >= perturbed_score["probability"]
    assert extract_graph_report_features(phase2_report).shape == (8,)
