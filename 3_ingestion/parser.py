"""Parse converted EDGAR filing text into metadata + document body."""

from __future__ import annotations

import re
from pathlib import Path


DIVIDER = "=" * 60
FILENAME_RE = re.compile(
    r"^(?P<ticker>[A-Z][A-Z0-9.]*)_(?P<form>10-?[KQ])(?:_(?P<quarter>\d{4}Q\d|Q\d|\d{4}Q\d))?_(?P<date>\d{4}-\d{2}-\d{2})_full$"
)


def _normalize_metadata_key(key: str) -> str:
    return re.sub(r"\s+", " ", key.strip().lower())


def _infer_from_filename(file_path: Path) -> dict[str, str]:
    match = FILENAME_RE.match(file_path.stem)
    if not match:
        return {}

    form = match.group("form").replace("10K", "10-K").replace("10Q", "10-Q")
    filing_type = "10-K (Annual Report)" if form == "10-K" else "10-Q (Quarterly Report)"
    return {
        "ticker": match.group("ticker"),
        "filing type": filing_type,
        "filing date": match.group("date"),
        "quarter": match.group("quarter") or "",
    }


def _parse_header(header: str) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for line in header.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        metadata[_normalize_metadata_key(key)] = value.strip()
    return metadata


def parse_filing(file_path: str) -> dict:
    path = Path(file_path)
    content = path.read_text(
        encoding="utf-8",
        errors="ignore"
    )

    header, separator, body = content.partition(DIVIDER)
    metadata = _infer_from_filename(path)
    metadata.update(_parse_header(header if separator else ""))

    text = body if separator else content

    return {
        "company": metadata.get("company", ""),
        "ticker": metadata.get("ticker", ""),
        "filing_type": metadata.get("filing type", ""),
        "filing_date": metadata.get("filing date", ""),
        "report_period": metadata.get("report period", ""),
        "quarter": metadata.get("quarter", ""),
        "cik": metadata.get("cik", ""),
        "url": metadata.get("url", ""),
        "source_file": path.name,
        "text": text,
    }
