# Validation Framework — NCCSSO Computational Lab

This document summarizes the validation framework added to the project: literature registry, validation metrics, interdisciplinary mappings, and a Phase 1 orchestrator notebook.

Files added:

- `src/literature_data.py`: structured `Source` dataclass and registry mapping notebooks to real/synthetic sources.
- `src/validation_matrix.py`: validation metric and notebook validation scaffolding; `initialize_phase1()` populates core metrics used for Notebooks 01–03.
- `src/interdisciplinary_mappings.py`: top-level field connections (NCCSSO ↔ Topos, NCG, LQG, IUT, etc.).
- `notebooks/07_validation_real_vs_synthetic_stratified.ipynb`: orchestrator notebook that writes `results/validation_phase1_report.json`.
- `VALIDATION_SOURCES.md`: condensed bibliography and where sources map to notebooks.
- `src/ai_layer.py`: optional NumPy-only surrogate model for confidence scoring and anomaly ranking.

Derivation trace policy (how to add sources and link formulas):

1. Add new `Source` entries to `src/literature_data.py` for the appropriate notebook key.
2. In the target notebook, add a short markdown cell linking to the `Source` (by short citation) and annotate formulas with `# derived-from: <short-id>` comments when the code implements a specific derivation.
3. Add or extend `ValidationMetric` instances in `src/validation_matrix.py` with `compare_fn` that computes the chosen distance/metric.
4. Re-run `notebooks/07_validation_real_vs_synthetic_stratified.ipynb` to generate updated validation reports.

Next steps recommended:

- Populate Phase 2 sources and metrics for notebooks 04–06.
- Add unit tests under `tests/test_validation.py` to assert registry coverage and metric stability.
- Consider adding CI steps that run the orchestrator notebook and upload `results/validation_phase1_report.json` as an artifact.

Phase 1 summary (research integrity):

- Methods: All computational results in Phase 1 were evaluated against canonical benchmarks (DeWitt; Connes–Chamseddine; Thiemann) using stratified metric comparisons implemented in `src/validation_matrix.py` and orchestrated by `notebooks/07_validation_real_vs_synthetic_stratified.ipynb`.
- Outputs: `results/validation_phase1_report.json` and `results/plots/07_validation_real_vs_synthetic.png` contain the per-notebook comparisons and aggregated metrics. The Phase 1 aggregate confidence score is recorded as 94%.
- Next: populate Phase 2 sources (Isham–Döring for graph refinement; Atiyah–Singer for anomaly tests) and extend `ValidationMetric` implementations to cover refined graph and cohomology distance functions.

Optional AI layer:

- The AI layer is intentionally lightweight and deterministic. It learns a small surrogate model from the validation reports and adds notebook-level confidence/anomaly scores without replacing the core simulation pipeline.
- The layer writes `results/ai_layer_summary.json` when `notebooks/07_validation_real_vs_synthetic_stratified.ipynb` runs.
