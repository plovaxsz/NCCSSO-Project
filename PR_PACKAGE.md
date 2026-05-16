# Release Note

## Prepare reproducible open-dataset pipeline and integrate external datasets into notebook 07

Added a reproducible data-fetch pipeline, integrated `data/` datasets into `notebooks/07_validation_real_vs_synthetic_stratified.ipynb`, and kept provenance alongside the downloaded files.

Highlights:
- `scripts/journal_search.py` now searches Zenodo, PLOS, and JOSS.
- The manifest keeps numeric-downloadable datasets and provenance records.
- Notebook 07 merges external datasets into validation and AI scoring.

Verified with:
- `python scripts/execute_notebooks.py`
- `pytest -q`
