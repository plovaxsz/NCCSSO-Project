# NCCSSO Computational Lab

This repository is a VSCode-friendly research-computation package for toy numerical experiments inspired by the Non-Commutative Clifford Spectral Sheaf Operators programme.

It is intentionally explicit about scope: the simulations test structural mechanisms such as Clifford factorization, master-constraint positivity, gluing, anomaly obstruction, BRST nilpotency, and semiclassical recovery. They do not prove a full non-perturbative theory of quantum gravity.

## Quick Start

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
python main.py
```

The project also works from notebooks in VSCode.

## Layout

- `src/` contains reusable simulation modules.
- `notebooks/` contains executable research notebooks.
- `scripts/` contains convenience runners.
- `results/` stores plots, spectra, and tables.
- `docs/` stores derivations and interpretation notes.
- `matlab/` provides optional MATLAB equivalents for selected toy models.

## File Map

- `main.py`: orchestrates the full simulation sweep and writes outputs.
- `src/clifford.py`: two-point spectral triple and Clifford checks.
- `src/spectral_triples.py`: mass sweeps for the two-point distance toy model.
- `src/minisuperspace.py`: minisuperspace Wheeler-DeWitt factorization.
- `src/master_constraint.py`: finite-dimensional master-constraint models.
- `src/graph_refinement.py`: refinement embeddings and convergence diagnostics.
- `src/sheaf_gluing.py`: local-to-global gluing checks.
- `src/anomaly_cohomology.py`: cocycle-like obstruction calculations.
- `src/brst_toy.py`: BRST nilpotency experiments.
- `src/semiclassical.py`: expectation-value recovery sweeps.
- `src/plotting.py`: all figure generation and export helpers.
- `src/utils.py`: grids, norms, directories, and finite-difference helpers.

## What the Simulations Test

1. Two-point spectral triple: geometry from a finite Dirac operator.
2. Minisuperspace factorization: SUSY-like square-rooting of a Wheeler-DeWitt toy Hamiltonian.
3. Master constraint spectrum: positivity and zero-mode stability under perturbation.
4. Graph refinement: compatibility of operators under coarse-to-fine embeddings.
5. Sheaf gluing: whether local physical states patch to a global state.
6. Anomaly cocycle: overlap mismatch and correction.
7. BRST toy model: nilpotency and its failure under anomaly perturbations.
8. Semiclassical sweep: expectation-value recovery as the effective quantum scale shrinks.

## Outputs

Plots and tables are saved under `results/plots/`, `results/tables/`, and `results/spectra/`.

## Validation Sources And Derivation Trace

The validation layer is split into four parts:

1. `src/literature_data.py` records the source registry for each notebook.
2. `src/validation_matrix.py` maps notebook outputs to comparison metrics and thresholds.
3. `src/interdisciplinary_mappings.py` records the meta-level NCCSSO connections to IUT, topos theory, NCG, and related fields.
4. `notebooks/07_validation_real_vs_synthetic_stratified.ipynb` loads real arrays from notebooks 01–06 outputs, builds synthetic baselines, and writes `results/validation_phase1_report.json`.

For a compact bibliography and notebook-to-source cross-reference, see `VALIDATION_SOURCES.md`. For a short integration guide and derivation-trace policy, see `README_VALIDATION.md`.

The current policy is:

1. Trace every displayed formula or comparison back to a source entry in `src/literature_data.py`.
2. Store notebook-level validation arrays in the notebook report so comparisons remain reproducible.
3. Keep Phase 2 and Phase 3 entries explicit as placeholders until the capstone follow-up work populates them.
