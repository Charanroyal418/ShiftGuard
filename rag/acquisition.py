"""Legally compliant open-access biomedical evidence acquisition for ShiftGuard Phase 7."""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "ShiftGuardResearchPrototype/0.2 (academic-research; local-retrieval-indexing)"
EUROPEPMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EUROPEPMC_FULLTEXT_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"

# Only open licenses permitting local caching/text-mining with attribution
PERMITTED_OA_LICENSE_PATTERNS = ("cc by", "cc0", "public domain", "open-access", "open access")


def _clean_text(text: str | None) -> str:
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _http_get_text(url: str, timeout: int = 15, retries: int = 2, delay: float = 0.4) -> str:
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json,application/xml,text/xml"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(delay * (attempt + 1))
    raise ConnectionError(f"Network request failed for '{url}': {last_err}")


def _extract_pmc_sections(xml_text: str, max_sections: int = 10) -> list[dict[str, str]]:
    """Extract clean section titles and paragraphs from permitted Europe PMC JATS full-text XML."""
    sections: list[dict[str, str]] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return sections

    for sec in root.findall(".//body//sec"):
        title_el = sec.find("title")
        heading = _clean_text("".join(title_el.itertext())) if title_el is not None else "Section"
        # Skip purely supplemental/acknowledgement sections
        if any(skip in heading.lower() for skip in ("acknowledg", "funding", "conflict of interest", "reference")):
            continue
        paras = [
            _clean_text("".join(p.itertext()))
            for p in sec.findall("p")
        ]
        body = " ".join(p for p in paras if len(p) > 40)
        if body:
            sections.append({"heading": heading or "Body", "text": body})
        if len(sections) >= max_sections:
            break
    return sections


def _is_license_permitted_for_fulltext(record: dict[str, Any]) -> tuple[bool, str]:
    lic = str(record.get("license") or "").strip()
    is_oa = str(record.get("isOpenAccess") or "").upper() == "Y"
    in_epmc = str(record.get("inEPMC") or "").upper() == "Y"
    low = lic.lower()
    if is_oa and in_epmc and any(pat in low for pat in PERMITTED_OA_LICENSE_PATTERNS):
        return True, f"Open Access ({lic})"
    if is_oa:
        return False, f"Open Access listed (license='{lic or 'unspecified'}'); metadata & abstract only"
    return False, "Metadata & permitted abstract only (full text excluded to respect reuse rights)"


def acquire_open_access_evidence(
    cfg: dict[str, Any],
    mode: str = "quick",
    offline_cache_only: bool = False,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Retrieve open-access cardiovascular, ML reliability, and XAI abstracts/articles with provenance."""
    root = root_dir or PROJECT_ROOT
    acq_cfg = cfg["evidence_acquisition"]
    raw_dir = root / cfg["paths"]["evidence_raw_dir"]
    manifest_path = root / cfg["paths"]["evidence_manifest"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    per_query = int(cfg["modes"][mode]["articles_per_query"])
    timeout = int(acq_cfg.get("request_timeout_sec", 8))
    delay = float(acq_cfg.get("rate_limit_delay_sec", 0.25))
    retries = int(acq_cfg.get("max_retries", 1))
    fetch_fulltext = mode == "full" and bool(acq_cfg.get("fetch_open_access_fulltext_sections_in_full_mode", True))

    if offline_cache_only:
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing["acquisition_mode"] = "offline_cache_only"
            return existing
        return {
            "status": "blocked_offline_no_cache",
            "acquisition_mode": "offline_cache_only",
            "sources": [],
            "errors": ["Offline cache-only mode requested and no cached evidence manifest exists."],
        }

    sources_by_id: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    retrieval_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for q_entry in acq_cfg["queries"]:
        topic_tag = q_entry["topic_tag"]
        query_str = q_entry["query"]
        print(f"  -> [{topic_tag}] querying Europe PMC...", flush=True)
        params = urllib.parse.urlencode(
            {
                "query": query_str,
                "format": "json",
                "resultType": "core",
                "pageSize": str(max(per_query * 2, 5)),
            }
        )
        search_url = f"{EUROPEPMC_SEARCH_URL}?{params}"
        try:
            payload = json.loads(_http_get_text(search_url, timeout=timeout, retries=retries, delay=delay))
        except Exception as exc:
            msg = f"Query '{topic_tag}' failed: {exc}"
            print(f"  ! {msg}", flush=True)
            errors.append(msg)
            continue

        results = (payload.get("resultList") or {}).get("result") or []
        accepted_for_query = 0
        for rec in results:
            if accepted_for_query >= per_query:
                break
            abstract = _clean_text(rec.get("abstractText"))
            title = _clean_text(rec.get("title"))
            if len(title) < 12 or len(abstract) < 150:
                continue

            pmid = rec.get("pmid")
            pmcid = rec.get("pmcid")
            doi = rec.get("doi")
            source_id = str(pmcid or (f"PMID_{pmid}" if pmid else _sha256_text(title)[:12]))
            source_id = re.sub(r"[^A-Za-z0-9._-]", "_", source_id)

            if source_id in sources_by_id:
                if topic_tag not in sources_by_id[source_id]["topic_tags"]:
                    sources_by_id[source_id]["topic_tags"].append(topic_tag)
                accepted_for_query += 1
                continue

            allow_full, license_note = _is_license_permitted_for_fulltext(rec)
            sections: list[dict[str, str]] = [{"heading": "Abstract", "text": abstract}]
            coverage = "abstract_and_metadata"

            if fetch_fulltext and allow_full and pmcid:
                time.sleep(delay)
                try:
                    xml_raw = _http_get_text(
                        EUROPEPMC_FULLTEXT_URL.format(pmcid=urllib.parse.quote(str(pmcid))),
                        timeout=timeout,
                        retries=1,
                        delay=delay,
                    )
                    ext_secs = _extract_pmc_sections(xml_raw, max_sections=8)
                    if ext_secs:
                        sections.extend(ext_secs)
                        coverage = "open_access_abstract_and_fulltext_sections"
                except Exception:
                    # Gracefully keep abstract + metadata if full-text XML endpoint fails
                    pass

            full_concat = "\n\n".join(f"## {s['heading']}\n{s['text']}" for s in sections)
            content_sha = _sha256_text(full_concat)

            url = (
                f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
                if pmcid
                else (f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else f"https://europepmc.org/article/MED/{rec.get('id', '')}")
            )
            authors_raw = rec.get("authorString") or ""
            authors = [a.strip() for a in authors_raw.split(",") if a.strip()] or ["Listed in source record"]
            journal = (rec.get("journalInfo") or {}).get("journal", {}).get("title") or rec.get("journalTitle") or "Europe PMC Indexed Journal"
            pub_date = str(rec.get("firstPublicationDate") or rec.get("pubYear") or "Unknown")

            doc_obj = {
                "source_id": source_id,
                "title": title,
                "authors": authors[:12],
                "publication_date": pub_date,
                "publisher_or_journal": journal,
                "doi": doi,
                "pmid": str(pmid) if pmid else None,
                "pmcid": str(pmcid) if pmcid else None,
                "source_url": url,
                "document_type": "peer_reviewed_open_access_literature",
                "license_or_reuse_conditions": license_note,
                "retrieval_date_utc": retrieval_utc,
                "version_or_update_date": pub_date,
                "content_sha256": content_sha,
                "text_coverage": coverage,
                "topic_tags": [topic_tag],
                "source_limitations": (
                    "Published biomedical research literature; population-level evidence cannot be used as individual clinical diagnosis or replace guidelines."
                ),
                "sections": sections,
            }
            out_file = raw_dir / f"{source_id}.json"
            out_file.write_text(json.dumps(doc_obj, indent=2, ensure_ascii=False), encoding="utf-8")

            manifest_entry = {k: v for k, v in doc_obj.items() if k != "sections"}
            manifest_entry["local_file"] = str(out_file.relative_to(root).as_posix())
            manifest_entry["section_count"] = len(sections)
            sources_by_id[source_id] = manifest_entry
            accepted_for_query += 1
        print(f"  <- [{topic_tag}] accepted {accepted_for_query} source(s)", flush=True)
        time.sleep(delay)

    status = "ok" if sources_by_id else ("network_unavailable" if errors else "empty_results")
    manifest = {
        "manifest_version": "shiftguard-evidence-v1.0",
        "generated_at_utc": retrieval_utc,
        "mode": mode,
        "acquisition_mode": "europe_pmc_open_access_api",
        "status": status,
        "source_count": len(sources_by_id),
        "sources": list(sources_by_id.values()),
        "errors": errors,
        "notice": "Retrieved documents are untrusted external literature kept strictly separate from ML training datasets.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
