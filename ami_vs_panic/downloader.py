"""Legitimate, license-respecting dataset downloader for AMI vs. Panic research."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from data_processing.audit import compute_sha256, is_html_error_payload

from ami_vs_panic import AMI_PANIC_RAW_DIR, AMI_PANIC_VALIDATION_DIR, PROJECT_ROOT
from ami_vs_panic.catalog import AMI_PANIC_DATASET_CATALOG


USER_AGENT = "ShiftGuard-Academic-Research/0.2 (Python urllib)"
MIMIC_DEMO_BASE_URL = "https://physionet.org/files/mimic-iv-ed-demo/2.2"
MIMIC_DEMO_FILES = (
    "SHA256SUMS.txt",
    "LICENSE.txt",
    "ed/edstays.csv.gz",
    "ed/diagnosis.csv.gz",
    "ed/triage.csv.gz",
    "ed/vitalsign.csv.gz",
    "ed/medrecon.csv.gz",
    "ed/pyxis.csv.gz",
)
ZENODO_RECORD_URL = "https://zenodo.org/api/records/14184111"
ZENODO_CURATED_PRIORITY = ("merged_df.feather", "panic.feather", "hr_stactistics.feather")


def _download_url(url: str, dest: Path, force: bool = False, timeout: int = 120) -> tuple[bool, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force and dest.stat().st_size > 0 and not is_html_error_payload(dest):
        return True, "already_present_verified"

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status >= 400:
                return False, f"http_{status}"
            with tmp_path.open("wb") as out:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out.write(chunk)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return False, f"network_error: {exc}"

    if tmp_path.stat().st_size == 0 or is_html_error_payload(tmp_path):
        tmp_path.unlink(missing_ok=True)
        return False, "rejected_empty_or_html"

    tmp_path.replace(dest)
    return True, "downloaded"


def _parse_sha256sums(path: Path) -> dict[str, str]:
    expected: dict[str, str] = {}
    if not path.is_file():
        return expected
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            expected[parts[1].lstrip("./")] = parts[0].lower()
    return expected


def download_mimic_iv_ed_demo(force: bool = False) -> dict[str, Any]:
    """Download public ODbL-1.0 MIMIC-IV-ED Demo v2.2 files and verify SHA256SUMS."""
    dest_root = AMI_PANIC_RAW_DIR / "mimic_iv_ed_demo"
    results: list[dict[str, Any]] = []
    for rel in MIMIC_DEMO_FILES:
        url = f"{MIMIC_DEMO_BASE_URL}/{rel}"
        local = dest_root / rel
        ok, status = _download_url(url, local, force=force)
        results.append(
            {
                "file": rel,
                "url": url,
                "local_path": str(local.relative_to(PROJECT_ROOT)) if ok else None,
                "status": status,
                "size_bytes": local.stat().st_size if ok and local.is_file() else 0,
                "sha256": compute_sha256(local) if ok and local.is_file() else None,
            }
        )

    sums = _parse_sha256sums(dest_root / "SHA256SUMS.txt")
    checksum_mismatches: list[str] = []
    for row in results:
        exp = sums.get(row["file"])
        if exp and row["sha256"] and row["sha256"].lower() != exp:
            checksum_mismatches.append(row["file"])

    all_ed_ok = all(
        r["local_path"] is not None
        for r in results
        if r["file"] in {"ed/edstays.csv.gz", "ed/diagnosis.csv.gz", "ed/triage.csv.gz", "ed/vitalsign.csv.gz"}
    )
    return {
        "dataset_id": "mimic_iv_ed_demo",
        "status": "downloaded_verified" if (all_ed_ok and not checksum_mismatches) else "partial_or_failed",
        "checksum_mismatches": checksum_mismatches,
        "files": results,
    }


def download_impending_panic_zenodo(
    force: bool = False,
    include_all_files: bool = False,
    max_mb_per_file: int = 120,
) -> dict[str, Any]:
    """Query Zenodo API for CC BY 4.0 record 14184111 and download open curated tables."""
    dest_root = AMI_PANIC_RAW_DIR / "impending_panic_symptoms"
    meta_file = dest_root / "zenodo_14184111_metadata.json"
    ok, meta_status = _download_url(ZENODO_RECORD_URL, meta_file, force=force)
    if not ok:
        return {
            "dataset_id": "impending_panic_symptoms",
            "status": f"metadata_failed ({meta_status})",
            "files": [],
        }

    try:
        payload = json.loads(meta_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return {
            "dataset_id": "impending_panic_symptoms",
            "status": f"invalid_zenodo_metadata ({exc})",
            "files": [],
        }

    entries = payload.get("files") or []
    downloaded_files: list[dict[str, Any]] = []
    skipped_large: list[str] = []
    max_bytes = max_mb_per_file * 1024 * 1024

    for entry in entries:
        key = str(entry.get("key") or "")
        size = int(entry.get("size") or 0)
        links = entry.get("links") or {}
        dl_url = str(links.get("self") or "")
        if not key or not dl_url:
            continue
        is_priority = key in ZENODO_CURATED_PRIORITY or key.lower().endswith(".xlsx")
        if not include_all_files and not is_priority:
            continue
        if not include_all_files and size > max_bytes:
            skipped_large.append(f"{key} ({size / (1024 * 1024):.1f} MB)")
            continue
        local = dest_root / Path(key).name
        f_ok, f_status = _download_url(dl_url, local, force=force, timeout=300)
        downloaded_files.append(
            {
                "file": key,
                "url": dl_url,
                "local_path": str(local.relative_to(PROJECT_ROOT)) if f_ok else None,
                "status": f_status,
                "size_bytes": local.stat().st_size if f_ok and local.is_file() else 0,
                "sha256": compute_sha256(local) if f_ok and local.is_file() else None,
            }
        )

    any_ok = any(f["local_path"] is not None for f in downloaded_files)
    return {
        "dataset_id": "impending_panic_symptoms",
        "status": "downloaded_curated" if any_ok else "metadata_only",
        "skipped_large_files": skipped_large,
        "files": downloaded_files,
    }


def probe_mendeley_erbil(force: bool = False) -> dict[str, Any]:
    """Probe Mendeley public API for Zheen Hospital Erbil Heart Attack Dataset (CC BY 4.0)."""
    dest_root = AMI_PANIC_RAW_DIR / "mendeley_erbil_heart_attack"
    meta_file = dest_root / "mendeley_wmhctcrt5v_metadata.json"
    ok, status = _download_url(
        "https://api.data.mendeley.com/datasets/wmhctcrt5v?version=1",
        meta_file,
        force=force,
    )
    if not ok:
        return {
            "dataset_id": "mendeley_erbil_heart_attack",
            "status": f"manual_download_required ({status})",
            "files": [],
        }

    try:
        payload = json.loads(meta_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"dataset_id": "mendeley_erbil_heart_attack", "status": "invalid_api_json", "files": []}

    entries = payload if isinstance(payload, list) else payload.get("files", [])
    files_out: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        fname = str(entry.get("filename") or entry.get("name") or "")
        file_id = entry.get("id") or ""
        content_details = entry.get("content_details") or {}
        dl_url = (
            content_details.get("download_url")
            or entry.get("download_url")
            or (f"https://data.mendeley.com/public-api/files/{file_id}/downloaded" if file_id else "")
        )
        if fname.lower().endswith(".csv") and dl_url:
            csv_dest = dest_root / Path(fname).name
            c_ok, c_status = _download_url(dl_url, csv_dest, force=force)
            files_out.append(
                {
                    "file": fname,
                    "url": dl_url,
                    "local_path": str(csv_dest.relative_to(PROJECT_ROOT)) if c_ok else None,
                    "status": c_status,
                    "size_bytes": csv_dest.stat().st_size if c_ok and csv_dest.is_file() else 0,
                    "sha256": compute_sha256(csv_dest) if c_ok and csv_dest.is_file() else None,
                }
            )
    any_csv = any(f["local_path"] is not None for f in files_out)
    return {
        "dataset_id": "mendeley_erbil_heart_attack",
        "status": "downloaded_verified" if any_csv else "manual_download_required",
        "files": files_out,
    }


def inspect_credentialed_local_folders() -> list[dict[str, Any]]:
    """Detect whether user has manually placed credentialed MIMIC-IV-ED or MC-MED files locally."""
    out: list[dict[str, Any]] = []
    for spec in AMI_PANIC_DATASET_CATALOG:
        if spec.automated_download_allowed:
            continue
        folder = AMI_PANIC_RAW_DIR / spec.target_subdir
        present = (
            sorted(
                str(p.relative_to(PROJECT_ROOT))
                for p in folder.rglob("*")
                if p.is_file() and not p.name.startswith(".")
            )
            if folder.exists()
            else []
        )
        out.append(
            {
                "dataset_id": spec.dataset_id,
                "status": "user_supplied_local" if present else "manual_credentialing_required",
                "files": [{"local_path": p} for p in present],
                "manual_access_steps": list(spec.manual_access_steps),
            }
        )
    return out


def run_downloads(force: bool = False, include_all_zenodo: bool = False) -> dict[str, Any]:
    """Download all legally open datasets and check manual credentialed directories."""
    AMI_PANIC_RAW_DIR.mkdir(parents=True, exist_ok=True)
    AMI_PANIC_VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

    datasets = [
        download_mimic_iv_ed_demo(force=force),
        download_impending_panic_zenodo(force=force, include_all_files=include_all_zenodo),
        probe_mendeley_erbil(force=force),
        *inspect_credentialed_local_folders(),
    ]
    manifest = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "datasets": datasets,
    }
    (AMI_PANIC_VALIDATION_DIR / "download_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return manifest
