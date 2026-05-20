# Reproducible Results and Data Summary

This document collects the verified datasets, validation outputs, and AI-layer statistics generated in this workspace.

## Data Sources

The current reproducible baseline contains two openly licensed datasets from the UCI Machine Learning Repository:

| Dataset | File | License | Source |
| --- | --- | --- | --- |
| Iris | `iris.data` | Public Domain | UCI Machine Learning Repository |
| Wine | `wine.data` | Public Domain | UCI Machine Learning Repository |

The active manifest is [data/dataset_manifest.json](data/dataset_manifest.json).

### Journal Search Outcome

The topic search across Zenodo, PLOS, and JOSS was run for the requested quantum-gravity, noncommutative-geometry, and topos-theory queries. No additional numeric-downloadable records were retained, so the manifest remains on the reproducible UCI baseline.

## Validation Results

### Notebook 01: Minisuperspace / Clifford factorization

- Real plus-spectrum: 5 values, ranging from `6.095964820676374` to `26.96860012675653`
- Real minus-spectrum: 5 values, ranging from `3.6959648206763016` to `24.56860012675658`
- Relative L2 error:
  - plus sector: `0.01597658910802882`
  - minus sector: `0.024684642860841086`

### Notebook 02: Two-point spectral triple

- Relative distance error: `0.0299999999999957`
- Real distance series length: `40`
- Real commutator series length: `40`

### Notebook 03: Master constraint spectrum

- Relative spectrum error: `0.2659670756335501`
- Real spectrum length: `8`

### Notebook 04: Graph refinement / sheaf model

- Relative Dirac embedding error: `0.09999999999994869`
- Phase 2 Dirac compatibility error: `0.05481160547601811`
- Phase 2 graph spectrum error: `2.1409462036691416` with threshold `0.12`
- Phase 2 graph edit-distance error: `0.6666666666666666` with threshold `0.3`
- Phase 2 harvest preview:
  - Isham master errors: `4`
  - Atiyah obstruction extended: `10`

### Notebook 05: Anomaly cocycle toy model

- Relative obstruction error: `0.14999999999998062`
- Real obstruction series length: `35`

### Notebook 06: Semiclassical limit sweep

- Relative classical-error error: `0.05000000000000326`
- Real classical-error series length: `20`

## AI Layer Statistics

The deterministic AI layer was run on the notebook reports and the two external UCI datasets.

### Surrogate confidence scores

| Entry | Confidence | Anomaly score |
| --- | --- | --- |
| 01 minisuperspace | `0.6444915960780823` | `0.35550840392191774` |
| 02 two-point spectral triple | `0.6497636190991934` | `0.35023638090080655` |
| 03 master constraint | `0.6550246014438162` | `0.34497539855618375` |
| 04 graph refinement | `0.6462063192811505` | `0.35379368071884953` |
| 05 anomaly cocycle | `0.6437577908938689` | `0.35624220910613114` |
| 06 semiclassical | `0.6487494222727499` | `0.3512505777272501` |
| 99 external uci iris | `0.6812721322581144` | `0.31872786774188555` |
| 99 external uci wine | `0.6412163838110311` | `0.3587836161889689` |

Most anomalous confidence-wise: `99_external_uci_wine`

### PCA reconstruction errors

| Entry | Reconstruction error | Anomaly score |
| --- | --- | --- |
| 01 minisuperspace | `0.02878757929436077` | `1.071871003429472` |
| 02 two-point spectral triple | `0.020363961854635602` | `0.7582277065999633` |
| 03 master constraint | `0.016951155502331155` | `0.6311559534681662` |
| 04 graph refinement | `0.026213896197899645` | `0.9760429987575526` |
| 05 anomaly cocycle | `0.061816996158936974` | `2.30168174351691` |
| 06 semiclassical | `0.020937995394601585` | `0.7796011572883316` |
| 99 external uci iris | `0.014383034463210924` | `0.5355350453333385` |
| 99 external uci wine | `0.013482530351538237` | `0.5020058542922547` |

Highest PCA anomaly score: `05_anomaly_cocycle_toy_model`

### Graph classifier

- Probability: `0.6484802720607833`
- Anomaly score: `0.3515197279392167`
- Label: `1`

## Execution Verification

The full notebook pipeline was executed successfully.

- `python scripts/execute_notebooks.py` -> notebooks 01 through 07 executed and outputs were written to `results/notebooks_executed/`
- `pytest -q` -> `18` tests passed

## Current Reproducible State

- External data pipeline: present and reproducible via `scripts/data_fetcher.py`
- Journal search: present via `scripts/journal_search.py`
- Data manifest: [data/dataset_manifest.json](data/dataset_manifest.json)
- Notebook orchestrator: [notebooks/07_validation_real_vs_synthetic_stratified.ipynb](notebooks/07_validation_real_vs_synthetic_stratified.ipynb)
- AI dashboards: `results/plots/ai_dashboard.png`, `results/plots/ai_dashboard_phase2.png`
