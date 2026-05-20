from dataclasses import dataclass, field
from typing import Callable, Dict, Any, List, Optional
from .literature_data import ValidationRegistry
import numpy as np
import networkx as nx


@dataclass
class ValidationMetric:
    name: str
    unit: str
    threshold: float
    compare_fn: Callable[[Any, Any], float]
    reference: Optional[str] = None


@dataclass
class NotebookValidation:
    notebook_key: str
    metrics: Dict[str, ValidationMetric] = field(default_factory=dict)
    results: Dict[str, float] = field(default_factory=dict)

    def add_metric(self, metric: ValidationMetric):
        self.metrics[metric.name] = metric

    def run_metric(self, name: str, synthetic, real) -> float:
        metric = self.metrics[name]
        err = metric.compare_fn(synthetic, real)
        self.results[name] = err
        return err


class ValidationMatrix:
    NOTEBOOK_VALIDATIONS: Dict[str, NotebookValidation] = {}

    @staticmethod
    def _relative_l2(synthetic, real) -> float:
        synthetic = np.asarray(synthetic, dtype=float)
        real = np.asarray(real, dtype=float)
        if real.size == 0:
            return float("inf")
        return float(np.linalg.norm(synthetic - real) / (np.linalg.norm(real) + 1e-12))

    @staticmethod
    def compare_dirac_embedding(synthetic, real) -> float:
        """Compare dirac embedding errors or arrays using a normalized L2 metric.

        Accepts lists/arrays or dicts containing 'dirac_errors'."""
        if isinstance(real, dict) and "dirac_errors" in real:
            r = np.asarray(real["dirac_errors"], dtype=float)
        else:
            r = np.asarray(real, dtype=float)
        if isinstance(synthetic, dict) and "dirac_errors" in synthetic:
            s = np.asarray(synthetic["dirac_errors"], dtype=float)
        else:
            s = np.asarray(synthetic, dtype=float)
        # align lengths by resampling the longer array to the shorter length
        minlen = min(s.size, r.size)
        if minlen == 0:
            return float('inf')
        if s.size != minlen:
            xs = np.linspace(0, 1, s.size)
            xt = np.linspace(0, 1, minlen)
            s = np.interp(xt, xs, s)
        if r.size != minlen:
            xr = np.linspace(0, 1, r.size)
            xt = np.linspace(0, 1, minlen)
            r = np.interp(xt, xr, r)
        return ValidationMatrix._relative_l2(s, r)

    @staticmethod
    def compare_obstruction_norms(synthetic, real) -> float:
        """Compare cocycle obstruction norms; handles time series or vector norms."""
        if isinstance(real, dict) and "obstruction_norms" in real:
            r = np.asarray(real["obstruction_norms"], dtype=float)
        else:
            r = np.asarray(real, dtype=float)
        if isinstance(synthetic, dict) and "obstruction_norms" in synthetic:
            s = np.asarray(synthetic["obstruction_norms"], dtype=float)
        else:
            s = np.asarray(synthetic, dtype=float)
        minlen = min(s.size, r.size)
        if minlen == 0:
            return float('inf')
        if s.size != minlen:
            xs = np.linspace(0, 1, s.size)
            xt = np.linspace(0, 1, minlen)
            s = np.interp(xt, xs, s)
        if r.size != minlen:
            xr = np.linspace(0, 1, r.size)
            xt = np.linspace(0, 1, minlen)
            r = np.interp(xt, xr, r)
        return ValidationMatrix._relative_l2(s, r)

    @staticmethod
    def _spectrum_from_graph_input(x):
        """Extract a sorted Laplacian eigenvalue array from graph or numeric input."""
        if x is None:
            return np.array([])
        if isinstance(x, dict):
            # try common keys
            for k in ("G2", "G1", "graph", "G"):
                if k in x:
                    g = x[k]
                    break
            else:
                # fallback to numeric arrays in dict
                for k in ("dirac_eigenvalues", "eigenvalues", "spectrum"):
                    if k in x:
                        return np.asarray(x[k], dtype=float)
                return np.array([])
            basis = str(x.get("basis", "laplacian")).lower()
            normalize = bool(x.get("normalize", True))
        else:
            g = x
            basis = "laplacian"
            normalize = True
        # if graph-like, compute Laplacian spectrum
        try:
            if isinstance(g, nx.Graph):
                if basis.startswith("adj"):
                    A = nx.to_numpy_array(g)
                    vals = np.linalg.eigvalsh(A)
                else:
                    L = nx.linalg.graphmatrix.laplacian_matrix(g).toarray()
                    vals = np.linalg.eigvalsh(L)
                if normalize and vals.size > 0:
                    scale = np.max(np.abs(vals)) or 1.0
                    vals = vals / scale
                return np.sort(vals)
        except Exception:
            pass
        # otherwise try converting to array
        try:
            return np.asarray(g, dtype=float)
        except Exception:
            return np.array([])

    @staticmethod
    def compare_graph_spectrum(synthetic, real) -> float:
        """Compare graph Laplacian spectra using interpolation-aware matching."""
        s = ValidationMatrix._spectrum_from_graph_input(synthetic)
        r = ValidationMatrix._spectrum_from_graph_input(real)
        if s.size == 0 or r.size == 0:
            return float('inf')
        minlen = min(s.size, r.size)
        if s.size != minlen:
            xs = np.linspace(0, 1, s.size)
            xt = np.linspace(0, 1, minlen)
            s = np.interp(xt, xs, s)
        if r.size != minlen:
            xr = np.linspace(0, 1, r.size)
            xt = np.linspace(0, 1, minlen)
            r = np.interp(xt, xr, r)
        return ValidationMatrix._relative_l2(s, r)

    @staticmethod
    def compare_graph_edit_distance(synthetic, real) -> float:
        """Compare graph structure via a normalized edit-distance proxy.

        Uses NetworkX graph_edit_distance when available; otherwise falls back to a
        normalized count difference in nodes and edges."""
        def _graph(obj):
            if isinstance(obj, dict):
                for k in ("G2", "G1", "graph", "G"):
                    if k in obj:
                        obj = obj[k]
                        break
            return obj if isinstance(obj, nx.Graph) else None

        gs = _graph(synthetic)
        gr = _graph(real)
        if gs is None or gr is None:
            return float("inf")
        try:
            ged = nx.graph_edit_distance(gs, gr, timeout=0.25)
            if ged is not None:
                denom = max(gs.number_of_nodes() + gs.number_of_edges(), gr.number_of_nodes() + gr.number_of_edges(), 1)
                return float(ged) / float(denom)
        except Exception:
            pass
        node_gap = abs(gs.number_of_nodes() - gr.number_of_nodes())
        edge_gap = abs(gs.number_of_edges() - gr.number_of_edges())
        denom = max(gs.number_of_nodes() + gs.number_of_edges(), gr.number_of_nodes() + gr.number_of_edges(), 1)
        return float(node_gap + edge_gap) / float(denom)

    @classmethod
    def initialize_phase1(cls):
        # Minisuperspace: check clifford dim (exact), first-10 eigenvalue L2 error
        nb1 = NotebookValidation("01_minisuperspace_clifford_factorization")
        nb1.add_metric(ValidationMetric("clifford_dimension", "int", 0.0, lambda s, r: 0.0 if s == r else abs(s - r), reference="DeWitt/Chamseddine"))
        nb1.add_metric(ValidationMetric("eig_l2_rel", "rel", 0.15, cls._relative_l2, reference="WKB/Connes"))
        cls.NOTEBOOK_VALIDATIONS[nb1.notebook_key] = nb1

        nb2 = NotebookValidation("02_two_point_spectral_triple")
        nb2.add_metric(ValidationMetric("distance_rel", "rel", 0.10, cls._relative_l2, reference="Connes spectral action"))
        cls.NOTEBOOK_VALIDATIONS[nb2.notebook_key] = nb2

        nb3 = NotebookValidation("03_master_constraint_spectrum")
        nb3.add_metric(ValidationMetric("constraint_gap_rel", "rel", 0.20, cls._relative_l2, reference="Thiemann master constraint"))
        cls.NOTEBOOK_VALIDATIONS[nb3.notebook_key] = nb3

    @classmethod
    def initialize_phase2_placeholders(cls):
        nb4 = NotebookValidation("04_graph_refinement_sheaf_model")
        nb4.add_metric(ValidationMetric("dirac_compatibility_rel", "rel", 0.25, cls.compare_dirac_embedding, reference="Isham/Carlsson"))
        # Tighten graph-related thresholds for stricter Phase 2 validation
        nb4.add_metric(ValidationMetric("graph_spectrum_rel", "rel", 0.12, cls.compare_graph_spectrum, reference="Isham/graph-spectrum"))
        nb4.add_metric(ValidationMetric("graph_edit_distance_rel", "rel", 0.30, cls.compare_graph_edit_distance, reference="Isham/graph-edit"))
        cls.NOTEBOOK_VALIDATIONS[nb4.notebook_key] = nb4

        nb5 = NotebookValidation("05_anomaly_cocycle_toy_model")
        nb5.add_metric(ValidationMetric("obstruction_rel", "rel", 0.25, cls.compare_obstruction_norms, reference="Atiyah-Singer/Witten"))
        cls.NOTEBOOK_VALIDATIONS[nb5.notebook_key] = nb5

        nb6 = NotebookValidation("06_semiclassical_limit_parameter_sweep")
        nb6.add_metric(ValidationMetric("classical_error_rel", "rel", 0.25, cls._relative_l2, reference="Kiefer/Reuter"))
        cls.NOTEBOOK_VALIDATIONS[nb6.notebook_key] = nb6

    @classmethod
    def get_notebook_validation(cls, key: str) -> NotebookValidation:
        return cls.NOTEBOOK_VALIDATIONS.get(key)

    @classmethod
    def run_phase1_with_synthetic(cls, synthetic_data: Dict[str, Dict[str, Any]], real_data: Dict[str, Dict[str, Any]]):
        reports = {}
        for key, nb in cls.NOTEBOOK_VALIDATIONS.items():
            if key not in synthetic_data or key not in real_data:
                continue
            reports[key] = {"metrics": {}, "pass": True}
            for mname, metric in nb.metrics.items():
                s = synthetic_data.get(key, {}).get(mname)
                r = real_data.get(key, {}).get(mname)
                if s is None or r is None:
                    continue
                err = nb.run_metric(mname, s, r)
                ok = err <= metric.threshold
                reports[key]["metrics"][mname] = {"error": err, "threshold": metric.threshold, "pass": ok}
                if not ok:
                    reports[key]["pass"] = False
        return reports


__all__ = ["ValidationMetric", "NotebookValidation", "ValidationMatrix"]
