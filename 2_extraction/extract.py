"""High-confidence extraction of pipe-delimited tables from SEC filing text.

The EDGAR corpus stores converted filing tables as pipe-delimited lines.  The
conversion is imperfect: page footers also contain pipes, narrative can collapse
onto huge lines, and valid small schedules can contain only one data row.  This
module separates detection, segmentation, quality scoring, and output so each
decision is auditable.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path


DIVIDER = "=" * 60
TITLE_LIMIT = 240
TITLE_LOOKBACK = 12
MAX_TABLE_LINE_LENGTH = 5000
PREVIEW_LIMIT = 800

NUMBER_RE = re.compile(
    r"^\s*(?:[$€£¥]\s*)?\(?-?(?:\d{1,3}(?:,\d{3})*|\d+)(?:\.\d+)?\)?%?\s*$"
)
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
SECTION_RE = re.compile(r"^(?:part\s+[ivx]+|item\s+\d+[a-z]?)\b", re.I)
TABLE_CUE_RE = re.compile(
    r"\b(?:following table|table (?:shows|presents|summarizes)|statements?|balance sheets?|"
    r"cash flows?|revenue|net sales|segment|fair value|debt|lease|equity|assets|liabilities|"
    r"earnings per share|share repurchase|income taxes|contractual obligations)\b",
    re.I,
)

CATEGORY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("table_of_contents", (r"table of contents", r"item 1a.*risk factors", r"item 7a")),
    ("balance_sheet", (r"balance sheets?", r"statements? of financial position", r"total assets.*total liabilities")),
    ("cash_flow", (r"statements? of cash flows?", r"cash (?:provided|generated|used) by operating activities")),
    ("equity_statement", (r"statements? of (?:shareholders|stockholders).? equity", r"changes in (?:shareholders|stockholders).? equity")),
    ("comprehensive_income", (r"statements? of comprehensive income", r"other comprehensive (?:income|loss)")),
    ("income_statement", (r"statements? of (?:operations|income|earnings)", r"income before (?:provision|income taxes).*net income")),
    ("revenue_detail", (r"net sales by", r"revenue by", r"revenue table", r"disaggregat(?:ed|ion) of revenue", r"products? and services? performance")),
    ("segments", (r"reportable segments?", r"segment (?:revenue|profit|results|information)", r"geographic (?:areas?|information)")),
    ("fair_value", (r"fair value", r"level 1.*level 2", r"valuation hierarchy")),
    ("debt", (r"long.term debt", r"debt maturit", r"borrowings", r"commercial paper")),
    ("leases", (r"lease (?:cost|liabilit|maturit)", r"operating leases?", r"finance leases?")),
    ("share_data", (r"earnings per share", r"shares used in computing", r"share repurchase", r"shares purchased", r"average price paid per share")),
    ("income_taxes", (r"income taxes?", r"effective tax rate", r"deferred tax")),
    ("commitments", (r"contractual obligations", r"commitments and contingencies", r"future payments")),
    ("securities", (r"trading symbols?", r"exchange on which registered", r"marketable securities")),
    ("compensation", (r"share.based compensation", r"stock.based compensation", r"restricted stock units?")),
)


@dataclass
class ExtractedTable:
    table_id: str
    source_file: str
    company: str
    ticker: str
    filing_type: str
    filing_date: str
    report_period: str
    quarter: str
    title: str
    category: str
    confidence: float
    quality_flags: str
    context_before: str
    start_line: int
    end_line: int
    row_count: int
    max_columns: int
    modal_columns: int
    numeric_cell_ratio: float
    preview: str
    csv_path: str
    rows: list[list[str]]

    def catalog_row(self) -> dict:
        row = asdict(self)
        row.pop("rows")
        return row


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def parse_header_and_body(text: str) -> tuple[dict[str, str], str, int]:
    header, separator, body = text.partition(DIVIDER)
    metadata: dict[str, str] = {}
    for line in header.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            metadata[key.strip().lower()] = value.strip()
    # Number of physical lines preceding body line index zero.
    body_offset = len(header.splitlines()) + (1 if separator else 0)
    return metadata, body if separator else text, body_offset


def split_pipe_row(line: str) -> list[str]:
    cells = [normalize_text(cell) for cell in line.split("|")]
    if cells and not cells[0] and line.lstrip().startswith("|"):
        cells.pop(0)
    if cells and not cells[-1] and line.rstrip().endswith("|"):
        cells.pop()
    return cells


def _nonempty(cells: list[str]) -> list[str]:
    return [cell for cell in cells if cell]


def is_numeric_cell(cell: str) -> bool:
    value = normalize_text(cell)
    return bool(value and NUMBER_RE.fullmatch(value))


def looks_like_footer(line: str) -> bool:
    """Match page furniture narrowly; do not reject rows merely mentioning a form."""
    if "|" not in line:
        return False
    cells = _nonempty(split_pipe_row(line))
    if not cells or len(cells) > 3:
        return False
    joined = " ".join(cells)
    has_form = bool(re.search(r"\b(?:form\s+)?10-[kq]\b", joined, re.I))
    has_page = any(re.fullmatch(r"\d{1,3}", cell) for cell in cells)
    company_footer = bool(re.search(r"\b(?:inc\.?|corp\.?|company|plc)\b", joined, re.I))
    return has_form and (has_page or company_footer)


def is_table_line(line: str) -> bool:
    if not line or "|" not in line or len(line) > MAX_TABLE_LINE_LENGTH:
        return False
    if looks_like_footer(line):
        return False
    pipe_count = line.count("|")
    if pipe_count / max(len(line), 1) < 1 / 750:
        return False
    return bool(_nonempty(split_pipe_row(line)))


def _tail_context(line: str, limit: int = 500) -> str:
    text = normalize_text(line)
    if len(text) <= limit:
        return text
    # The useful lead-in is normally at the end of a collapsed narrative line.
    tail = text[-limit:]
    sentence = re.split(r"(?<=[.!?])\s+", tail)[-1]
    return sentence if len(sentence) >= 20 else tail


def infer_title(lines: list[str], start_index: int, rows: list[list[str]]) -> str:
    candidates: list[tuple[float, int, str]] = []
    for index in range(max(0, start_index - TITLE_LOOKBACK), start_index):
        raw = lines[index]
        if not raw.strip() or is_table_line(raw) or looks_like_footer(raw):
            continue
        text = _tail_context(raw)
        distance = start_index - index
        score = -0.8 * distance
        if TABLE_CUE_RE.search(text):
            score += 10
        if text.endswith(":"):
            score += 3
        if text.isupper() and len(text) <= 160:
            score += 2
        if SECTION_RE.match(text):
            score -= 6
        if len(text) > 300:
            score -= 2
        candidates.append((score, index, text))

    first = _nonempty(rows[0]) if rows else []
    row_title = " / ".join(first[:3])
    best = max(candidates, default=(-math.inf, -1, ""))
    if best[0] >= 1:
        title = best[2]
    else:
        title = row_title
    return (title[-TITLE_LIMIT:] or "Untitled table").strip()


def classify_table(title: str, rows: list[list[str]]) -> str:
    sample = normalize_text(" ".join([title] + [" ".join(row) for row in rows[:15]])).lower()
    for category, patterns in CATEGORY_RULES:
        if any(re.search(pattern, sample, re.I) for pattern in patterns):
            return category
    nonempty = [cell for row in rows[:25] for cell in row if cell]
    numeric_ratio = sum(is_numeric_cell(cell) for cell in nonempty) / max(len(nonempty), 1)
    return "other_financial" if numeric_ratio >= 0.35 else "other"


def _table_quality(rows: list[list[str]], title: str) -> tuple[float, list[str], int, float]:
    widths = [len(row) for row in rows]
    modal_columns, modal_count = Counter(widths).most_common(1)[0]
    consistency = modal_count / len(rows)
    nonempty = [cell for row in rows for cell in row if cell]
    numeric_count = sum(is_numeric_cell(cell) for cell in nonempty)
    numeric_ratio = numeric_count / max(len(nonempty), 1)
    year_count = sum(bool(YEAR_RE.search(cell)) for cell in nonempty)
    flags: list[str] = []

    confidence = 0.20
    confidence += min(len(rows), 8) * 0.045
    confidence += min(numeric_count, 8) * 0.035
    confidence += min(year_count, 3) * 0.035
    confidence += consistency * 0.15
    if TABLE_CUE_RE.search(title):
        confidence += 0.10
    if len(rows) == 1:
        flags.append("single_row")
        confidence -= 0.12
    if consistency < 0.50:
        flags.append("irregular_columns")
        confidence -= 0.08
    if numeric_count == 0:
        flags.append("no_numeric_cells")
        confidence -= 0.15
    if modal_columns <= 2:
        flags.append("narrow_table")
        confidence -= 0.05
    return round(max(0.0, min(confidence, 0.99)), 2), flags, modal_columns, round(numeric_ratio, 4)


def _keep_candidate(rows: list[list[str]], confidence: float) -> bool:
    nonempty = [cell for row in rows for cell in row if cell]
    numeric_count = sum(is_numeric_cell(cell) for cell in nonempty)
    if len(rows) == 1:
        # Preserve compact maturity/amortization schedules, reject PART/checkbox artifacts.
        return numeric_count >= 2 and len(nonempty) >= 3
    return confidence >= 0.25 and len(nonempty) >= 3


def build_preview(rows: list[list[str]]) -> str:
    return " || ".join(" | ".join(cell for cell in row[:12]) for row in rows[:4])[:PREVIEW_LIMIT]


def extract_tables_from_document(text: str, source_file: str) -> list[ExtractedTable]:
    metadata, body, body_offset = parse_header_and_body(text)
    lines = body.splitlines()
    tables: list[ExtractedTable] = []
    row_buffer: list[tuple[int, list[str]]] = []
    report_period = metadata.get("report period", "")
    report_period_inferred = False
    if not report_period:
        url_dates = re.findall(r"(?<!\d)(20\d{6})(?!\d)", metadata.get("url", ""))
        if url_dates:
            raw_date = url_dates[-1]
            report_period = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:]}"
            report_period_inferred = True

    def finalize() -> None:
        nonlocal row_buffer
        if not row_buffer:
            return
        start_index, end_index = row_buffer[0][0], row_buffer[-1][0]
        rows = [row for _, row in row_buffer]
        title = infer_title(lines, start_index, rows)
        confidence, flags, modal_columns, numeric_ratio = _table_quality(rows, title)
        if report_period_inferred:
            flags.append("report_period_inferred")
        if _keep_candidate(rows, confidence):
            number = len(tables) + 1
            context = ""
            for index in range(start_index - 1, max(-1, start_index - 5), -1):
                if lines[index].strip() and not looks_like_footer(lines[index]):
                    context = _tail_context(lines[index], 800)
                    break
            tables.append(
                ExtractedTable(
                    table_id=f"{Path(source_file).stem}__table_{number:03d}",
                    source_file=str(source_file),
                    company=metadata.get("company", ""),
                    ticker=metadata.get("ticker", ""),
                    filing_type=metadata.get("filing type", ""),
                    filing_date=metadata.get("filing date", ""),
                    report_period=report_period,
                    quarter=metadata.get("quarter", ""),
                    title=title,
                    category=classify_table(title, rows),
                    confidence=confidence,
                    quality_flags=";".join(flags),
                    context_before=context,
                    start_line=body_offset + start_index + 1,
                    end_line=body_offset + end_index + 1,
                    row_count=len(rows),
                    max_columns=max(map(len, rows)),
                    modal_columns=modal_columns,
                    numeric_cell_ratio=numeric_ratio,
                    preview=build_preview(rows),
                    csv_path="",
                    rows=rows,
                )
            )
        row_buffer = []

    for index, line in enumerate(lines):
        if is_table_line(line):
            row_buffer.append((index, split_pipe_row(line)))
            continue
        if row_buffer and looks_like_footer(line):
            # Bridge a page footer only when the very next physical line is tabular.
            if index + 1 < len(lines) and is_table_line(lines[index + 1]):
                continue
        finalize()
    finalize()
    return tables


def save_table_csv(table: ExtractedTable, tables_dir: Path, output_dir: Path) -> str:
    csv_path = tables_dir / f"{table.table_id}.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerows(row + [""] * (table.max_columns - len(row)) for row in table.rows)
    return str(csv_path.relative_to(output_dir))


def process_corpus(input_dir: Path, output_dir: Path, clean: bool = True) -> list[ExtractedTable]:
    if clean and output_dir.exists():
        shutil.rmtree(output_dir)
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    corpus_files = sorted(input_dir.rglob("*.txt"))
    all_tables: list[ExtractedTable] = []
    errors: list[dict[str, str]] = []

    for index, file_path in enumerate(corpus_files, start=1):
        try:
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            tables = extract_tables_from_document(text, str(file_path.relative_to(input_dir)))
            for table in tables:
                table.csv_path = save_table_csv(table, tables_dir, output_dir)
            all_tables.extend(tables)
            if index % 50 == 0:
                print(f"Processed {index:,}/{len(corpus_files):,} filings | {len(all_tables):,} tables")
        except Exception as exc:  # continue corpus processing, but report every failure
            errors.append({"source_file": str(file_path), "error": repr(exc)})

    catalog_path = output_dir / "catalog.csv"
    fieldnames = list(all_tables[0].catalog_row()) if all_tables else ["table_id"]
    with catalog_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table.catalog_row() for table in all_tables)

    confidence_bands = Counter(
        "high" if table.confidence >= 0.75 else "medium" if table.confidence >= 0.50 else "low"
        for table in all_tables
    )
    summary = {
        "input_directory": str(input_dir),
        "filings_found": len(corpus_files),
        "filings_succeeded": len(corpus_files) - len(errors),
        "filings_failed": len(errors),
        "tables_extracted": len(all_tables),
        "rows_extracted": sum(table.row_count for table in all_tables),
        "tables_by_category": dict(sorted(Counter(table.category for table in all_tables).items())),
        "tables_by_confidence": dict(confidence_bands),
        "catalog": str(catalog_path),
        "tables_directory": str(tables_dir),
        "errors": errors,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Extraction complete: {len(corpus_files):,} filings, {len(all_tables):,} tables, {len(errors)} errors")
    return all_tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--no-clean", action="store_true", help="Do not replace the output directory first")
    args = parser.parse_args()
    process_corpus(args.input, args.output, clean=not args.no_clean)


if __name__ == "__main__":
    main()
