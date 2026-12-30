"""Downloader and manifest writer for open-access supplementary datasets under data/."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from data_processing.audit import compute_sha256, is_html_error_payload
from data_processing.phase2_catalog import (
    DATA_DOCS_DIR,
    DATA_RAW_DIR,
    PHASE2_DATASET_CATALOG,
    PROJECT_ROOT,
    Phase2DatasetEntry,
    export_phase2_catalog,
)


USER_AGENT = "ShiftGuard-Phase2-DataEng/0.2 (Python urllib)"


def _fetch_open_file(url: str, dest: Path, force: bool = False, timeout: int = 120) -> tuple[bool, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force and dest.stat().st_size > 0 and not is_html_error_payload(dest):
        return True, "already_present_verified"

    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if getattr(resp, "status", 200) >= 400:
                return False, f"http_{resp.status}"
            with tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out.write(chunk)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return False, f"network_error: {exc}"

    if tmp.stat().st_size == 0 or is_html_error_payload(tmp):
        tmp.unlink(missing_ok=True)
        return False, "rejected_empty_or_html"

    tmp.replace(dest)
    return True, "downloaded"


def _safe_extract_zip(zip_path: Path, extract_dir: Path) -> list[str]:
    extract_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (extract_dir / member.filename).resolve()
            if not str(target).startswith(str(extract_dir.resolve())):
                raise ValueError(f"Unsafe zip member path: {member.filename}")
            if not member.is_dir():
                extracted.append(member.filename)
        zf.extractall(extract_dir)
    return extracted


def _process_supplementary_entry(entry: Phase2DatasetEntry, force: bool = False) -> dict[str, Any]:
    target_root = PROJECT_ROOT / entry.target_dir
    files_info: list[dict[str, Any]] = []
    for url in entry.download_urls:
        fname = url.rstrip("/").split("/")[-1] or f"{entry.dataset_id}.dat"
        dest = target_root / fname
        ok, status = _fetch_open_file(url, dest, force=force)
        extracted: list[str] = []
        if ok and entry.extract_zip and dest.suffix.lower() == ".zip":
            extracted = _safe_extract_zip(dest, target_root / "extracted")
        files_info.append(
            {
                "url": url,
                "local_path": str(dest.relative_to(PROJECT_ROOT)) if ok else None,
                "status": status,
                "size_bytes": dest.stat().st_size if ok and dest.is_file() else 0,
                "sha256": compute_sha256(dest) if ok and dest.is_file() else None,
                "extracted_files": extracted,
            }
        )
    any_ok = any(f["local_path"] is not None for f in files_info)
    return {
        "dataset_id": entry.dataset_id,
        "dataset_name": entry.dataset_name,
        "role": entry.role,
        "status": "downloaded_verified" if any_ok else "download_failed",
        "files": files_info,
    }


def download_supplementary_open_datasets(force: bool = False) -> dict[str, Any]:
    """Download open supplementary/overlap-audit datasets into data/raw/ and write manifest JSON."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DOCS_DIR.mkdir(parents=True, exist_ok=True)

    supplementary_results: list[dict[str, Any]] = []
    for entry in PHASE2_DATASET_CATALOG:
        if entry.role in {"supplementary_open", "overlap_audit_only"} and entry.automated_download_allowed:
            supplementary_results.append(_process_supplementary_entry(entry, force=force))

    manifest = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "supplementary_downloads": supplementary_results,
        "catalog": export_phase2_catalog(),
    }
    (DATA_DOCS_DIR / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return manifest
