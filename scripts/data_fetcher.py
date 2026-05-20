"""Small reproducible data fetcher for openly licensed datasets.

Usage:
    python -m scripts.data_fetcher data/dataset_manifest.json

The manifest is a JSON array of records with keys: `id`, `title`, `url`, `source`, `license`.
For each record the script downloads the URL into `data/` and writes a provenance JSON alongside it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Any

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _safe_filename(url: str) -> str:
    p = url.split("/")[-1] or "download"
    return p.split("?")[0]


def fetch_one(record: Dict[str, Any]) -> None:
    url = record.get("url")
    if not url:
        print("Skipping record with no URL")
        return
    fname = record.get("filename") or _safe_filename(url)
    out = DATA_DIR / fname
    meta = DATA_DIR / (fname + ".meta.json")
    print(f"Downloading {url} -> {out}")
    resp = requests.get(url, stream=True, timeout=30)
    resp.raise_for_status()
    with out.open("wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    prov = {
        "id": record.get("id"),
        "title": record.get("title"),
        "source": record.get("source"),
        "url": url,
        "license": record.get("license"),
        "filename": str(out.name),
    }
    with meta.open("w", encoding="utf-8") as mf:
        json.dump(prov, mf, indent=2)
    print(f"Wrote {out} and provenance {meta}")


def fetch_datasets(manifest_path: str | Path) -> None:
    path = Path(manifest_path)
    if not path.exists():
        raise SystemExit(f"Manifest {path} not found")
    with path.open("r", encoding="utf-8") as f:
        records = json.load(f)
    for rec in records:
        try:
            fetch_one(rec)
        except Exception as e:
            print(f"Failed to fetch {rec.get('id')}: {e}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.data_fetcher manifest.json")
        raise SystemExit(2)
    fetch_datasets(sys.argv[1])
