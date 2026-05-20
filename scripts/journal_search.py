"""Search open repositories/journals for domain-relevant numeric datasets.

Sources:
- Zenodo: dataset-oriented records, direct file downloads when numeric.
- PLOS: best-effort article discovery for supplemental numeric files.
- JOSS: best-effort article discovery for reproducible resources with direct numeric files.

Only records with a downloadable numeric file are appended to the manifest.
After search, the manifest is rewritten to keep numeric-downloadable records only.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import urlparse

import requests

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "dataset_manifest.json"

QUERIES: List[str] = [
    '"Wheeler-DeWitt" AND "quantum gravity"',
    '"Hamiltonian constraint" AND "canonical quantum gravity"',
    '"master constraint" AND "loop quantum gravity"',
    '"spectral triple" AND "noncommutative geometry"',
    '"Dirac operator" AND "noncommutative geometry" AND gravity',
    '"topos quantum theory" AND "spectral presheaf"',
    '"Grothendieck topos" AND "quantum theory"',
    '"sheaf theory" AND "quantum gravity"',
]

NUMERIC_EXTENSIONS = {".csv", ".tsv", ".txt", ".dat", ".data", ".json", ".npy", ".npz", ".xlsx"}
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "NCCSSO-data-pipeline/1.0"})


def _ext(path_or_url: str) -> str:
    parsed = urlparse(path_or_url)
    name = os.path.basename(parsed.path)
    return Path(name).suffix.lower()


def _is_numeric_filename(name: Optional[str]) -> bool:
    if not name:
        return False
    return Path(name).suffix.lower() in NUMERIC_EXTENSIONS


def _manifest_records() -> List[Dict[str, Any]]:
    if MANIFEST.exists():
        try:
            return json.loads(MANIFEST.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def _save_manifest(records: List[Dict[str, Any]]) -> None:
    MANIFEST.write_text(json.dumps(records, indent=2), encoding="utf-8")


def _record_is_numeric_downloadable(record: Dict[str, Any]) -> bool:
    filename = record.get("filename")
    url = record.get("url")
    return _is_numeric_filename(filename) or _is_numeric_filename(url)


def _append_if_new(record: Dict[str, Any]) -> bool:
    manifest = _manifest_records()
    existing_ids = {r.get("id") for r in manifest}
    existing_titles = {r.get("title") for r in manifest}
    if record.get("id") in existing_ids or record.get("title") in existing_titles:
        return False
    manifest.append(record)
    _save_manifest(manifest)
    return True


def _filter_numeric_manifest() -> int:
    manifest = _manifest_records()
    filtered = [record for record in manifest if _record_is_numeric_downloadable(record)]
    if len(filtered) != len(manifest):
        _save_manifest(filtered)
    return len(filtered)


def _record_from_download_link(record_id: str, title: str, url: str, source: str, license_id: Optional[str] = None) -> Dict[str, Any]:
    filename = os.path.basename(urlparse(url).path)
    return {
        "id": record_id,
        "title": title,
        "url": url,
        "source": source,
        "license": license_id,
        "filename": filename or None,
    }


def search_zenodo(query: str, size: int = 5) -> Iterable[Dict[str, Any]]:
    response = SESSION.get("https://zenodo.org/api/records", params={"q": query, "size": size}, timeout=30)
    response.raise_for_status()
    for item in response.json().get("hits", {}).get("hits", []):
        meta = item.get("metadata", {})
        files = item.get("files", []) or []
        if not files:
            continue
        file_entry = files[0]
        download_url = file_entry.get("links", {}).get("download") or file_entry.get("links", {}).get("self")
        filename = file_entry.get("key")
        if not _is_numeric_filename(filename):
            continue
        license_id = meta.get("license", {}).get("id") if isinstance(meta.get("license"), dict) else None
        yield {
            "id": f"zenodo_{item.get('id')}",
            "title": meta.get("title"),
            "url": download_url,
            "source": "Zenodo",
            "license": license_id,
            "filename": filename,
        }


def search_plos(query: str, rows: int = 20) -> Iterable[Dict[str, Any]]:
    """Best-effort discovery for PLOS article records.

    PLOS search returns article metadata; we only promote a record if we can
    identify a downloadable numeric supplemental file link in the returned record
    or if the record itself exposes a numeric file URL.
    """
    params = {
        "q": query,
        "rows": rows,
        "fl": "id,title,abstract,journal,publication_date,link,score",
        "wt": "json",
    }
    response = SESSION.get("https://api.plos.org/search", params=params, timeout=30)
    response.raise_for_status()
    docs = response.json().get("response", {}).get("docs", [])
    for doc in docs:
        links = doc.get("link", []) or []
        chosen_url = None
        chosen_filename = None
        for link in links:
            href = link.get("url") or link.get("href") or link.get("link")
            if not href:
                continue
            if _is_numeric_filename(os.path.basename(urlparse(href).path)):
                chosen_url = href
                chosen_filename = os.path.basename(urlparse(href).path)
                break
        if chosen_url is None:
            continue
        yield {
            "id": f"plos_{doc.get('id')}",
            "title": doc.get("title"),
            "url": chosen_url,
            "source": "PLOS",
            "license": None,
            "filename": chosen_filename,
        }


def search_joss(query: str, rows: int = 20) -> Iterable[Dict[str, Any]]:
    """Best-effort discovery for JOSS articles via Crossref.

    JOSS papers are software-focused; this search only yields records when a
    direct numeric supplemental download is exposed in Crossref metadata.
    """
    params = {
        "query.bibliographic": query,
        "filter": "container-title:Journal of Open Source Software",
        "rows": rows,
    }
    response = SESSION.get("https://api.crossref.org/works", params=params, timeout=30)
    response.raise_for_status()
    items = response.json().get("message", {}).get("items", [])
    for item in items:
        links = item.get("link", []) or []
        chosen_url = None
        chosen_filename = None
        for link in links:
            href = link.get("URL") or link.get("url")
            if not href:
                continue
            if _is_numeric_filename(os.path.basename(urlparse(href).path)):
                chosen_url = href
                chosen_filename = os.path.basename(urlparse(href).path)
                break
        if chosen_url is None:
            continue
        title = None
        if item.get("title"):
            title = item["title"][0]
        yield {
            "id": f"joss_{item.get('DOI', '').replace('/', '_')}",
            "title": title,
            "url": chosen_url,
            "source": "JOSS",
            "license": None,
            "filename": chosen_filename,
        }


def _search_sources(query: str) -> Iterable[Dict[str, Any]]:
    for record in search_zenodo(query):
        yield record
    for record in search_plos(query):
        yield record
    for record in search_joss(query):
        yield record


def main() -> None:
    print(f"Searching {len(QUERIES)} queries across Zenodo, PLOS, and JOSS")
    added = 0
    for query in QUERIES:
        print(f"\nQuery: {query}")
        found_for_query = 0
        for record in _search_sources(query):
            if _append_if_new(record):
                found_for_query += 1
                added += 1
                print(f"  added: {record.get('id')} -> {record.get('filename')}")
        if found_for_query == 0:
            print("  no numeric-downloadable records found")
    kept = _filter_numeric_manifest()
    print(f"Filtered manifest to numeric-downloadable records only; kept {kept} records")
    print(f"Added {added} records in this run")


if __name__ == "__main__":
    main()
