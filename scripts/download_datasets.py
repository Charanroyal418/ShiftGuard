"""Reproducible, license-respecting dataset downloader for ShiftGuard Phase 2."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_processing.audit import compute_sha256, is_html_error_payload
from data_processing.schemas import DATASET_REGISTRY, METADATA_DIR, RAW_DIR, DatasetSourceSpec

USER_AGENT = "ShiftGuard-Academic-Research/0.1 (Python urllib)"
MANIFEST_FIELDS = [
    "dataset_id",
    "task",
    "name",
    "category",
    "official_source",
    "download_url",
    "local_path",
    "license",
    "access_type",
    "status",
    "download_timestamp_utc",
    "size_bytes",
    "sha256",
    "notes",
]


def _download_file(url: str, dest: Path, force: bool = False, timeout: int = 120) -> tuple[bool, str]:
    """Download URL to dest using atomic temp file, checking for HTML error pages."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force and dest.stat().st_size > 0 and not is_html_error_payload(dest):
        return True, "already_present_verified"

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status_code = getattr(resp, "status", 200)
            if status_code >= 400:
                return False, f"http_status_{status_code}"
            with tmp_path.open("wb") as out:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out.write(chunk)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return False, f"download_error: {exc}"

    if tmp_path.stat().st_size == 0 or is_html_error_payload(tmp_path):
        tmp_path.unlink(missing_ok=True)
        return False, "rejected_empty_or_html_error_payload"

    tmp_path.replace(dest)
    return True, "downloaded"


def _extract_zip_safely(zip_path: Path, extract_dir: Path) -> None:
    """Extract archive into a separate directory while preserving the raw archive unchanged."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (extract_dir / member.filename).resolve()
            if not str(member_path).startswith(str(extract_dir.resolve())):
                raise ValueError(f"Unsafe zip member path detected: {member.filename}")
        zf.extractall(extract_dir)


def _probe_and_download_mendeley(spec: DatasetSourceSpec, force: bool = False) -> list[dict[str, str]]:
    """Query Mendeley public API for file download metadata without bypassing access controls."""
    dest_dir = RAW_DIR / spec.target_subdir
    meta_json = dest_dir / spec.filenames[0]
    ok, msg = _download_file(spec.download_urls[0], meta_json, force=force)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows: list[dict[str, str]] = []

    if not ok:
        rows.append(
            {
                "dataset_id": spec.dataset_id,
                "task": spec.task,
                "name": spec.name,
                "category": spec.category,
                "official_source": spec.official_source,
                "download_url": spec.download_urls[0],
                "local_path": "",
                "license": spec.license_name,
                "access_type": spec.access_type,
                "status": f"probe_failed ({msg})",
                "download_timestamp_utc": now,
                "size_bytes": "0",
                "sha256": "",
                "notes": f"{spec.notes} | Manual fallback: download CSV from official Mendeley page into datasets/raw/acute_cardiac/.",
            }
        )
        return rows

    try:
        payload = json.loads(meta_json.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        rows.append(
            {
                "dataset_id": spec.dataset_id,
                "task": spec.task,
                "name": spec.name,
                "category": spec.category,
                "official_source": spec.official_source,
                "download_url": spec.download_urls[0],
                "local_path": str(meta_json.relative_to(PROJECT_ROOT)),
                "license": spec.license_name,
                "access_type": spec.access_type,
                "status": f"invalid_api_json ({exc})",
                "download_timestamp_utc": now,
                "size_bytes": str(meta_json.stat().st_size),
                "sha256": compute_sha256(meta_json),
                "notes": spec.notes,
            }
        )
        return rows

    entries = payload if isinstance(payload, list) else payload.get("files", [])
    csv_downloaded = False
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        fname = str(entry.get("filename") or entry.get("name") or "")
        content_details = entry.get("content_details") or {}
        file_id = entry.get("id") or ""
        dl_url = (
            content_details.get("download_url")
            or entry.get("download_url")
            or (f"https://data.mendeley.com/public-api/files/{file_id}/downloaded" if file_id else "")
        )
        if fname.lower().endswith(".csv") and dl_url:
            csv_dest = dest_dir / Path(fname).name
            f_ok, f_msg = _download_file(dl_url, csv_dest, force=force)
            rows.append(
                {
                    "dataset_id": spec.dataset_id,
                    "task": spec.task,
                    "name": spec.name,
                    "category": spec.category,
                    "official_source": spec.official_source,
                    "download_url": dl_url,
                    "local_path": str(csv_dest.relative_to(PROJECT_ROOT)) if f_ok else "",
                    "license": spec.license_name,
                    "access_type": spec.access_type,
                    "status": f_msg if f_ok else f"failed ({f_msg})",
                    "download_timestamp_utc": now,
                    "size_bytes": str(csv_dest.stat().st_size) if f_ok else "0",
                    "sha256": compute_sha256(csv_dest) if f_ok else "",
                    "notes": spec.notes,
                }
            )
            csv_downloaded = csv_downloaded or f_ok

    if not csv_downloaded:
        rows.append(
            {
                "dataset_id": spec.dataset_id,
                "task": spec.task,
                "name": spec.name,
                "category": spec.category,
                "official_source": spec.official_source,
                "download_url": spec.download_urls[0],
                "local_path": str(meta_json.relative_to(PROJECT_ROOT)),
                "license": spec.license_name,
                "access_type": spec.access_type,
                "status": "api_probed_no_direct_csv",
                "download_timestamp_utc": now,
                "size_bytes": str(meta_json.stat().st_size),
                "sha256": compute_sha256(meta_json),
                "notes": f"{spec.notes} | No direct CSV URL returned by public API; download manually from Mendeley if needed.",
            }
        )
    return rows


def run_downloads(
    selected_ids: set[str] | None = None,
    force: bool = False,
    skip_ptbxl_plus: bool = False,
) -> list[dict[str, str]]:
    """Download public datasets cleanly, record SHA-256 checksums, and update manifest CSV."""
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, str]] = []
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for spec in DATASET_REGISTRY:
        if selected_ids and spec.dataset_id not in selected_ids:
            continue
        if skip_ptbxl_plus and spec.dataset_id == "physionet_ptbxl_plus_features":
            manifest_rows.append(
                {
                    "dataset_id": spec.dataset_id,
                    "task": spec.task,
                    "name": spec.name,
                    "category": spec.category,
                    "official_source": spec.official_source,
                    "download_url": ";".join(spec.download_urls),
                    "local_path": "",
                    "license": spec.license_name,
                    "access_type": spec.access_type,
                    "status": "skipped_by_flag",
                    "download_timestamp_utc": now,
                    "size_bytes": "0",
                    "sha256": "",
                    "notes": spec.notes,
                }
            )
            continue

        if not spec.automated_download_allowed:
            manifest_rows.append(
                {
                    "dataset_id": spec.dataset_id,
                    "task": spec.task,
                    "name": spec.name,
                    "category": spec.category,
                    "official_source": spec.official_source,
                    "download_url": "",
                    "local_path": "",
                    "license": spec.license_name,
                    "access_type": spec.access_type,
                    "status": "access_approval_required",
                    "download_timestamp_utc": now,
                    "size_bytes": "0",
                    "sha256": "",
                    "notes": spec.notes,
                }
            )
            continue

        if spec.access_type == "public_api_probe":
            print(f"Probing {spec.dataset_id} ({spec.official_source})...", flush=True)
            manifest_rows.extend(_probe_and_download_mendeley(spec, force=force))
            continue

        dest_dir = RAW_DIR / spec.target_subdir
        for url, fname in zip(spec.download_urls, spec.filenames):
            print(f"Downloading {spec.dataset_id}: {fname} ...", flush=True)
            dest_file = dest_dir / fname
            ok, msg = _download_file(url, dest_file, force=force)
            status = msg if ok else f"failed ({msg})"
            if ok and spec.extract_zip and dest_file.suffix.lower() == ".zip":
                try:
                    _extract_zip_safely(dest_file, dest_dir / "extracted")
                    status = f"{msg}_and_extracted"
                except (zipfile.BadZipFile, ValueError) as exc:
                    status = f"bad_zip ({exc})"
                    ok = False

            manifest_rows.append(
                {
                    "dataset_id": spec.dataset_id,
                    "task": spec.task,
                    "name": spec.name,
                    "category": spec.category,
                    "official_source": spec.official_source,
                    "download_url": url,
                    "local_path": str(dest_file.relative_to(PROJECT_ROOT)) if dest_file.exists() else "",
                    "license": spec.license_name,
                    "access_type": spec.access_type,
                    "status": status,
                    "download_timestamp_utc": now,
                    "size_bytes": str(dest_file.stat().st_size) if dest_file.exists() else "0",
                    "sha256": compute_sha256(dest_file) if dest_file.exists() and ok else "",
                    "notes": spec.notes,
                }
            )

    manifest_path = METADATA_DIR / "dataset_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    return manifest_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Download accessible official ShiftGuard Phase 2 datasets.")
    parser.add_argument("--dataset", action="append", help="Optional dataset_id filter (repeatable).")
    parser.add_argument("--force", action="store_true", help="Re-download even if file already exists.")
    parser.add_argument("--skip-ptbxl-plus", action="store_true", help="Skip PTB-XL+ derived ECG feature CSVs.")
    args = parser.parse_args()

    selected = set(args.dataset) if args.dataset else None
    rows = run_downloads(selected_ids=selected, force=args.force, skip_ptbxl_plus=args.skip_ptbxl_plus)
    for row in rows:
        print(f"[{row['status']}] {row['dataset_id']} -> {row['local_path'] or 'N/A'} ({row['size_bytes']} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
