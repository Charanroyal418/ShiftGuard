"""Convert machine-specific absolute workspace paths in generated reports/metadata into relative paths."""

from __future__ import annotations

import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("reports", "datasets/metadata", "saved_models", "docs")
TEXT_EXTS = {".json", ".md", ".csv", ".txt", ".html"}


def main() -> int:
    root_win = str(PROJECT_ROOT.resolve())
    root_win_esc = root_win.replace("\\", "\\\\")
    root_posix = PROJECT_ROOT.resolve().as_posix()
    root_url = root_posix.replace(" ", "%20")

    regex_rules = [
        (re.compile(re.escape(root_win_esc + "\\\\"), re.IGNORECASE), ""),
        (re.compile(re.escape(root_win_esc), re.IGNORECASE), "."),
        (re.compile(re.escape(root_win + "\\"), re.IGNORECASE), ""),
        (re.compile(re.escape(root_win), re.IGNORECASE), "."),
        (re.compile(re.escape(root_posix + "/"), re.IGNORECASE), ""),
        (re.compile(re.escape(root_posix), re.IGNORECASE), "."),
        (re.compile(re.escape(root_url + "/"), re.IGNORECASE), ""),
        (re.compile(re.escape(root_url), re.IGNORECASE), "."),
    ]

    updated = 0
    for rel_dir in SCAN_DIRS:
        base = PROJECT_ROOT / rel_dir
        if not base.is_dir():
            continue
        for fp in base.rglob("*"):
            if not fp.is_file() or fp.suffix.lower() not in TEXT_EXTS:
                continue
            try:
                raw = fp.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            cleaned = raw
            for pat, repl in regex_rules:
                cleaned = pat.sub(repl, cleaned)
            if cleaned != raw:
                fp.write_text(cleaned, encoding="utf-8")
                updated += 1

    print(f"Sanitized relative repository paths in {updated} file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
