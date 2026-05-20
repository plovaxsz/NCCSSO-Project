Data provenance and reproducible fetching

This project includes a small reproducible data ingestion pipeline to fetch openly
licensed datasets and record provenance. The goal is to make it straightforward for
researchers and reviewers in the international STEM community to reproduce the
exact inputs used for experiments.

How it works

- `data/dataset_manifest.json` lists datasets (id, title, url, source, license).
- `scripts/data_fetcher.py` reads the manifest, downloads each URL into `data/`, and
  writes a provenance file `data/<filename>.meta.json` with citation metadata.

Reproducible workflow

1. Inspect `data/dataset_manifest.json` and add/remove entries as needed.
2. Ensure `requests` is installed in your environment (see `requirements.txt`).
3. Run:

```bash
python -m scripts.data_fetcher data/dataset_manifest.json
```

Files produced

- `data/<filename>`: the downloaded dataset file.
- `data/<filename>.meta.json`: provenance record with `id`, `title`, `source`, `url`, `license`, and `filename`.

Licensing and Ethics

Only include datasets that are openly licensed for redistribution. The sample
manifest uses datasets from the UCI Machine Learning Repository which are
public-domain or permissively licensed; when adding journal-hosted datasets,
confirm the supplementary data license and cite the original publication in
`data/<filename>.meta.json`.
