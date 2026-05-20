"""Optional AI layer for deterministic surrogate scoring.

The project remains primarily simulation- and validation-driven. This module adds a
small, dependency-free machine-learning style layer that can:

- learn a linear surrogate from validation metrics,
- score new validation reports, and
- flag anomalies when a report deviates from the learned pattern.

Implementation uses only NumPy so it stays reproducible and lightweight.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _flatten_numeric(value) -> List[float]:
    if isinstance(value, dict):
        values: List[float] = []
        for item in value.values():
            values.extend(_flatten_numeric(item))
        return values
    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.asarray(value, dtype=float).ravel()
        return [float(x) for x in arr]
    try:
        return [float(value)]
    except Exception:
        return []


def extract_report_features(report: Dict[str, object]) -> np.ndarray:
    """Convert a nested validation report into a fixed feature vector.

    Features are simple summary statistics over the numeric fields:
    - mean, std, min, max, median
    - number of numeric values
    - fraction below common threshold bands
    """
    numbers = np.asarray(_flatten_numeric(report), dtype=float)
    if numbers.size == 0:
        return np.zeros(8, dtype=float)
    return np.array(
        [
            float(np.mean(numbers)),
            float(np.std(numbers)),
            float(np.min(numbers)),
            float(np.max(numbers)),
            float(np.median(numbers)),
            float(numbers.size),
            float(np.mean(numbers < 0.1)),
            float(np.mean(numbers < 0.25)),
        ],
        dtype=float,
    )


def extract_graph_report_features(report: Dict[str, object]) -> np.ndarray:
    """Extract a graph-focused feature vector from a phase-2 validation report.

    The vector favors notebook 04-style signals: Dirac compatibility, graph-spectrum
    error, graph edit distance, normalized adjacency/Laplacian scores, and harvest size.
    """
    graph_spectrum = report.get("graph_spectrum_rel", {}) if isinstance(report, dict) else {}
    graph_edit = report.get("graph_edit_distance_rel", {}) if isinstance(report, dict) else {}
    harvest = report.get("harvest_preview", {}) if isinstance(report, dict) else {}

    def _metric_value(x):
        if isinstance(x, dict):
            return float(x.get("error", x.get("value", 0.0)))
        try:
            return float(x)
        except Exception:
            return 0.0

    dirac = _metric_value(report.get("dirac_compatibility_rel", 0.0))
    spectrum = _metric_value(graph_spectrum)
    edit = _metric_value(graph_edit)
    adjacency = _metric_value(report.get("adjacency_spectrum_rel", 0.0))
    laplacian = _metric_value(report.get("laplacian_spectrum_rel", 0.0))
    harvest_values = np.asarray(list(harvest.values()), dtype=float) if isinstance(harvest, dict) and harvest else np.zeros(1)
    harvest_total = float(np.sum(harvest_values))
    harvest_spread = float(np.std(harvest_values))
    composite = float((dirac + spectrum + edit) / 3.0)
    return np.array(
        [
            dirac,
            spectrum,
            edit,
            adjacency,
            laplacian,
            harvest_total,
            harvest_spread,
            composite,
        ],
        dtype=float,
    )


@dataclass
class LinearSurrogate:
    """Tiny ridge-regression surrogate model."""

    weights: np.ndarray
    bias: float
    feature_names: Tuple[str, ...]

    def predict_raw(self, features: Sequence[float]) -> float:
        x = np.asarray(features, dtype=float)
        return float(x @ self.weights + self.bias)

    def predict_confidence(self, report: Dict[str, object]) -> float:
        x = extract_report_features(report)
        raw = self.predict_raw(x)
        return float(_sigmoid(np.array([raw]))[0])

    def anomaly_score(self, report: Dict[str, object]) -> float:
        """Anomaly score where larger means more anomalous."""
        confidence = self.predict_confidence(report)
        return float(1.0 - confidence)


@dataclass
class PCAAnomalyDetector:
    """Low-rank PCA detector with reconstruction-error based anomaly scoring."""

    mean: np.ndarray
    components: np.ndarray
    singular_values: np.ndarray
    feature_names: Tuple[str, ...]
    reconstruction_threshold: float

    def transform(self, features: Sequence[float]) -> np.ndarray:
        x = np.asarray(features, dtype=float)
        return (x - self.mean) @ self.components.T

    def reconstruct(self, features: Sequence[float]) -> np.ndarray:
        z = self.transform(features)
        return self.mean + z @ self.components

    def reconstruction_error_from_features(self, features: Sequence[float]) -> float:
        x = np.asarray(features, dtype=float)
        recon = self.reconstruct(x)
        denom = np.linalg.norm(x) + 1e-12
        return float(np.linalg.norm(x - recon) / denom)

    def reconstruction_error(self, report: Dict[str, object]) -> float:
        return self.reconstruction_error_from_features(extract_report_features(report))

    def anomaly_score(self, report: Dict[str, object]) -> float:
        err = self.reconstruction_error(report)
        return float(err / (self.reconstruction_threshold + 1e-12))


@dataclass
class LinearClassifier:
    """Tiny logistic-style classifier built from ridge regression logits."""

    weights: np.ndarray
    bias: float
    feature_names: Tuple[str, ...]

    def decision_function(self, features: Sequence[float]) -> float:
        x = np.asarray(features, dtype=float)
        return float(x @ self.weights + self.bias)

    def predict_probability(self, report: Dict[str, object]) -> float:
        logits = self.decision_function(extract_graph_report_features(report))
        return float(_sigmoid(np.array([logits]))[0])

    def predict_label(self, report: Dict[str, object], threshold: float = 0.5) -> int:
        return int(self.predict_probability(report) >= threshold)


def fit_linear_surrogate(
    reports: Iterable[Dict[str, object]],
    targets: Iterable[float],
    ridge: float = 1e-3,
) -> LinearSurrogate:
    """Fit a deterministic ridge-regression model from reports to targets.

    Targets should be in [0, 1].
    """
    xs = [extract_report_features(r) for r in reports]
    X = np.asarray(xs, dtype=float)
    y = np.asarray(list(targets), dtype=float)
    if X.ndim != 2:
        raise ValueError("feature matrix must be 2D")
    if X.shape[0] != y.size:
        raise ValueError("number of reports and targets must match")
    # standardize for stable closed-form solve
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma == 0] = 1.0
    Z = (X - mu) / sigma
    Z_aug = np.hstack([Z, np.ones((Z.shape[0], 1))])
    I = np.eye(Z_aug.shape[1])
    I[-1, -1] = 0.0
    theta = np.linalg.solve(Z_aug.T @ Z_aug + ridge * I, Z_aug.T @ y)
    weights = theta[:-1] / sigma
    bias = float(theta[-1] - (mu / sigma) @ theta[:-1])
    return LinearSurrogate(
        weights=np.asarray(weights, dtype=float),
        bias=bias,
        feature_names=(
            "mean",
            "std",
            "min",
            "max",
            "median",
            "count",
            "frac_lt_0p1",
            "frac_lt_0p25",
        ),
    )


def fit_pca_anomaly_detector(
    reports: Iterable[Dict[str, object]],
    n_components: int | None = None,
) -> PCAAnomalyDetector:
    """Fit a deterministic PCA anomaly detector from report objects."""
    xs = [extract_report_features(r) for r in reports]
    X = np.asarray(xs, dtype=float)
    if X.ndim != 2:
        raise ValueError("feature matrix must be 2D")
    if X.shape[0] < 2:
        raise ValueError("at least two reports are required")
    mean = X.mean(axis=0)
    centered = X - mean
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    max_components = max(1, min(X.shape[0] - 1, X.shape[1] - 1))
    n_components = min(n_components or min(3, max_components), max_components)
    components = vt[:n_components]
    detector = PCAAnomalyDetector(
        mean=np.asarray(mean, dtype=float),
        components=np.asarray(components, dtype=float),
        singular_values=np.asarray(s[:n_components], dtype=float),
        feature_names=(
            "mean",
            "std",
            "min",
            "max",
            "median",
            "count",
            "frac_lt_0p1",
            "frac_lt_0p25",
        ),
        reconstruction_threshold=1.0,
    )
    reconstruction_errors = np.array([detector.reconstruction_error_from_features(vec) for vec in X], dtype=float)
    # Use a stricter threshold (lower percentile) so anomalies are flagged more readily
    detector.reconstruction_threshold = float(np.percentile(reconstruction_errors, 75) + 1e-12)
    return detector


def _scale_numeric_report(report: Dict[str, object], scale: float, offset: float = 0.0) -> Dict[str, object]:
    cloned = copy.deepcopy(report)
    for key, value in list(cloned.items()):
        if isinstance(value, dict):
            if "error" in value and isinstance(value["error"], (int, float, np.floating, np.integer)):
                value["error"] = float(max(0.0, value["error"] * scale + offset))
            else:
                for subkey, subvalue in list(value.items()):
                    if isinstance(subvalue, (int, float, np.floating, np.integer)):
                        value[subkey] = float(max(0.0, subvalue * scale + offset))
        elif isinstance(value, (int, float, np.floating, np.integer)):
            cloned[key] = float(max(0.0, value * scale + offset))
    return cloned


def build_graph_structure_classifier(phase2_report: Dict[str, object]) -> LinearClassifier:
    """Build a classifier for notebook 04 graph-structure compatibility.

    It uses the Phase 2 report as a positive anchor and generates deterministic
    negative/positive perturbations around that report.
    """
    training_reports: List[Dict[str, object]] = []
    labels: List[float] = []
    positive_scales = [0.78, 0.88, 0.95, 1.0]
    negative_scales = [1.10, 1.25, 1.45, 1.70]
    for scale in positive_scales:
        training_reports.append(_scale_numeric_report(phase2_report, scale=scale, offset=-0.01 * (1.0 - scale)))
        labels.append(1.0)
    for scale in negative_scales:
        training_reports.append(_scale_numeric_report(phase2_report, scale=scale, offset=0.03 * (scale - 1.0)))
        labels.append(0.0)
    X = np.asarray([extract_graph_report_features(report) for report in training_reports], dtype=float)
    y = np.asarray(labels, dtype=float)
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma == 0] = 1.0
    Z = (X - mu) / sigma
    Z_aug = np.hstack([Z, np.ones((Z.shape[0], 1))])
    I = np.eye(Z_aug.shape[1])
    I[-1, -1] = 0.0
    theta = np.linalg.solve(Z_aug.T @ Z_aug + 1e-3 * I, Z_aug.T @ y)
    weights = theta[:-1] / sigma
    bias = float(theta[-1] - (mu / sigma) @ theta[:-1])
    return LinearClassifier(
        weights=np.asarray(weights, dtype=float),
        bias=bias,
        feature_names=(
            "dirac_compatibility_rel",
            "graph_spectrum_rel",
            "graph_edit_distance_rel",
            "adjacency_spectrum_rel",
            "laplacian_spectrum_rel",
            "harvest_total",
            "harvest_spread",
            "composite_error",
        ),
    )


def score_graph_structure_classifier(model: LinearClassifier, phase2_report: Dict[str, object]) -> Dict[str, float]:
    probability = model.predict_probability(phase2_report)
    return {
        "probability": probability,
        "anomaly_score": float(1.0 - probability),
        "label": float(model.predict_label(phase2_report)),
    }


def build_phase_surrogate(training_reports: List[Dict[str, object]]) -> LinearSurrogate:
    """Convenience wrapper to fit a surrogate from validation-report-like dictionaries.

    The default target is a simple inverse-error confidence computed from numeric fields.
    """
    targets: List[float] = []
    for report in training_reports:
        feats = extract_report_features(report)
        error_band = float(np.clip(feats[0], 0.0, 10.0))
        confidence = 1.0 / (1.0 + error_band)
        targets.append(confidence)
    return fit_linear_surrogate(training_reports, targets)


def score_report_collection(model: LinearSurrogate, reports: Iterable[Dict[str, object]]):
    """Return confidence/anomaly scores for a batch of reports."""
    scored = []
    for report in reports:
        confidence = model.predict_confidence(report)
        scored.append(
            {
                "confidence": confidence,
                "anomaly_score": 1.0 - confidence,
                "features": extract_report_features(report).tolist(),
            }
        )
    return scored


__all__ = [
    "LinearSurrogate",
    "PCAAnomalyDetector",
    "LinearClassifier",
    "extract_report_features",
    "extract_graph_report_features",
    "fit_linear_surrogate",
    "fit_pca_anomaly_detector",
    "build_graph_structure_classifier",
    "build_phase_surrogate",
    "score_report_collection",
    "score_graph_structure_classifier",
]
