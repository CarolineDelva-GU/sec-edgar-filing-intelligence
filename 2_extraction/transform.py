"""
transform.py

Convert extracted SEC table CSVs into a canonical long-form fact table.

Input:
    output/
        catalog.csv
        tables/
            *.csv

Output:
    transformed/
        facts.parquet
        tables.parquet
        table_metadata.parquet

Designed to sit directly after extract_tables.py.

Usage:
    python transform.py \
        --catalog output/catalog.csv \
        --tables output/tables \
        --output transformed
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


YEAR_PATTERN = re.compile(r"(19|20)\d{2}")
NOISE_CELLS = {"$", "€", "£", "¥", "-", "—", "–", "--"}
FACT_COLUMNS = [
    "table_id",
    "company",
    "ticker",
    "filing_type",
    "filing_date",
    "report_period",
    "quarter",
    "statement_title",
    "statement_category",
    "row_label",
    "period",
    "value",
    "source_csv",
]
TABLE_COLUMNS = [
    "table_id",
    "company",
    "ticker",
    "title",
    "category",
    "row_count",
    "period_columns",
    "fact_count",
]


# ------------------------------------------------------------------
# Parsing helpers
# ------------------------------------------------------------------


def normalize_text(value: str) -> str:
    if pd.isna(value):
        return ""

    value = str(value)

    value = value.replace("\xa0", " ")
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def normalize_column_name(name: str) -> str:
    name = normalize_text(name)

    name = name.lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    name = re.sub(r"_+", "_", name)

    return name.strip("_")


def parse_numeric(value) -> float | None:
    if value is None:
        return None

    value = normalize_text(value)

    if not value:
        return None

    if value in {"-", "—", "–", "--"}:
        return None

    value = value.replace("%", "")
    value = value.replace("$", "")
    value = value.replace("€", "")
    value = value.replace("£", "")
    value = value.replace(",", "")
    value = value.replace("−", "-")

    negative = False

    if value.startswith("(") and value.endswith(")"):
        negative = True
        value = value[1:-1]

    try:
        number = float(value)

        if negative:
            number = -number

        return number

    except Exception:
        return None


def is_noise_cell(value: str) -> bool:
    return normalize_text(value) in NOISE_CELLS


def normalize_raw_table(df: pd.DataFrame) -> pd.DataFrame:
    return df.fillna("").astype(str).map(normalize_text)


def looks_like_period_column(name: str) -> bool:
    name = normalize_text(name)

    if YEAR_PATTERN.search(name):
        return True

    lowered = name.lower()

    keywords = [
        "quarter",
        "q1",
        "q2",
        "q3",
        "q4",
        "fy",
        "fiscal",
        "three months",
        "six months",
        "nine months",
        "twelve months",
        "ended",
    ]

    return any(k in lowered for k in keywords)


def detect_header_row(df: pd.DataFrame) -> int:
    """
    SEC tables often contain 1-3 title rows before headers.
    """

    max_scan = min(10, len(df))

    best_row = 0
    best_score = -1

    for idx in range(max_scan):
        row = df.iloc[idx].fillna("").astype(str)

        score = 0

        for cell in row:
            cell = normalize_text(cell)

            if not cell:
                continue

            score += 1

            if YEAR_PATTERN.search(cell):
                score += 5

        if score > best_score:
            best_score = score
            best_row = idx

    return best_row


def load_table(csv_path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(
            csv_path,
            header=None,
            dtype=str,
            keep_default_na=False,
        )
    except Exception:
        return pd.DataFrame()


# ------------------------------------------------------------------
# Header normalization
# ------------------------------------------------------------------


def promote_header(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    header_idx = detect_header_row(df)

    headers = (
        df.iloc[header_idx]
        .fillna("")
        .astype(str)
        .map(normalize_text)
    )

    data = df.iloc[header_idx + 1 :].copy()

    normalized_headers = []

    used = {}

    for i, value in enumerate(headers):
        if not value:
            value = f"column_{i}"

        value = normalize_column_name(value)

        count = used.get(value, 0)

        if count:
            final_name = f"{value}_{count}"
        else:
            final_name = value

        used[value] = count + 1

        normalized_headers.append(final_name)

    data.columns = normalized_headers

    return data.reset_index(drop=True)


# ------------------------------------------------------------------
# Table transformation
# ------------------------------------------------------------------


def find_label_columns(df: pd.DataFrame, period_cols: list[str]) -> list[str]:
    if df.empty:
        return []

    candidates = [col for col in df.columns if col not in period_cols]
    if not candidates:
        return []

    scored: list[tuple[float, str]] = []
    for col in candidates:
        sample = [normalize_text(value) for value in df[col].head(30).tolist()]
        nonempty = [value for value in sample if value]
        if not nonempty:
            continue
        numeric_count = sum(parse_numeric(value) is not None for value in nonempty)
        text_ratio = 1 - (numeric_count / len(nonempty))
        position_bonus = 1 / (list(df.columns).index(col) + 1)
        scored.append((text_ratio + position_bonus, col))

    if not scored:
        return [candidates[0]]

    scored.sort(reverse=True)
    best = [col for score, col in scored if score >= 0.60]
    return best or [scored[0][1]]


def find_period_columns(df: pd.DataFrame) -> list[str]:
    period_cols = []

    for col in df.columns:
        if looks_like_period_column(col):
            period_cols.append(col)

    if period_cols:
        return period_cols

    for col in df.columns[1:]:
        sample = (
            df[col]
            .dropna()
            .astype(str)
            .head(20)
            .tolist()
        )

        numeric_count = sum(
            parse_numeric(v) is not None
            for v in sample
        )

        if numeric_count >= max(1, len(sample) * 0.5):
            period_cols.append(col)

    return period_cols


def build_row_label(row: pd.Series, label_cols: list[str]) -> str:
    parts = []
    for col in label_cols:
        value = normalize_text(row.get(col, ""))
        if value and parse_numeric(value) is None:
            parts.append(value)
    return " / ".join(dict.fromkeys(parts))


def row_numeric_positions(row: pd.Series) -> list[int]:
    return [
        idx
        for idx, value in enumerate(row.tolist())
        if parse_numeric(value) is not None
    ]


def is_year_value(value: str) -> bool:
    number = parse_numeric(value)
    return number is not None and number.is_integer() and 1900 <= int(number) <= 2099


def row_text_values(row: pd.Series) -> list[str]:
    return [
        normalize_text(value)
        for value in row.tolist()
        if normalize_text(value)
        and parse_numeric(value) is None
        and not is_noise_cell(value)
    ]


def looks_like_period_text(value: str) -> bool:
    text = normalize_text(value).lower()
    return bool(text and (YEAR_PATTERN.search(text) or "ended" in text or "months" in text or "fiscal" in text))


def build_raw_row_label(row: pd.Series, first_numeric_idx: int) -> str:
    candidates = []
    for value in row.iloc[:first_numeric_idx].tolist():
        text = normalize_text(value)
        if not text or is_noise_cell(text) or looks_like_period_text(text) or parse_numeric(text) is not None:
            continue
        candidates.append(text)

    if not candidates:
        candidates = [
            text
            for text in row_text_values(row)
            if not looks_like_period_text(text)
        ][:2]

    return " / ".join(dict.fromkeys(candidates))


def nearest_header_value(header_row: pd.Series, col_idx: int, max_left_scan: int = 6) -> str:
    left = max(0, col_idx - max_left_scan)
    for idx in range(col_idx, left - 1, -1):
        value = normalize_text(header_row.iloc[idx])
        if value and not value.endswith(":") and not is_noise_cell(value) and parse_numeric(value) is None:
            return value
    return ""


def header_sequence_value(header_row: pd.Series, ordinal: int) -> str:
    values = []
    for value in header_row.tolist():
        text = normalize_text(value)
        if (
            not text
            or text.endswith(":")
            or is_noise_cell(text)
            or parse_numeric(text) is not None
            or looks_like_period_text(text)
            or "in million" in text.lower()
            or "in thousand" in text.lower()
            or "in billion" in text.lower()
        ):
            continue
        values.append(text)
    if len(values) > 1 and ordinal < len(values):
        return values[ordinal]
    return ""


def build_period_label(
    col_idx: int,
    numeric_ordinal: int,
    header_rows: list[pd.Series],
    active_period: str,
) -> str:
    parts = [active_period] if active_period else []

    for header_row in header_rows[-8:]:
        value = header_sequence_value(header_row, numeric_ordinal) or nearest_header_value(header_row, col_idx)
        if value and not looks_like_period_text(value):
            parts.append(value)

    parts = list(dict.fromkeys(part for part in parts if part))
    return " | ".join(parts) if parts else f"column_{col_idx}"


def transform_raw_table(table_meta: dict, table_df: pd.DataFrame) -> tuple[list[dict], dict]:
    df = normalize_raw_table(table_df)
    facts = []
    header_rows: list[pd.Series] = []
    active_period = normalize_text(table_meta.get("report_period", ""))
    period_labels_seen: set[str] = set()

    for _, row in df.iterrows():
        numeric_positions = row_numeric_positions(row)
        texts = row_text_values(row)

        if numeric_positions and all(is_year_value(row.iloc[idx]) for idx in numeric_positions):
            header_rows.append(row)
            continue

        if not numeric_positions:
            period_texts = [text for text in texts if looks_like_period_text(text)]
            if period_texts:
                active_period = " | ".join(period_texts[:2])
            if texts and not (len(texts) == 1 and texts[0].endswith(":")):
                header_rows.append(row)
            continue

        first_numeric_idx = min(numeric_positions)
        row_label = build_raw_row_label(row, first_numeric_idx)
        if not row_label:
            header_rows.append(row)
            continue

        for numeric_ordinal, col_idx in enumerate(numeric_positions):
            value = parse_numeric(row.iloc[col_idx])
            if value is None:
                continue
            period = build_period_label(col_idx, numeric_ordinal, header_rows, active_period)
            period_labels_seen.add(period)
            facts.append(
                {
                    "table_id": table_meta["table_id"],
                    "company": table_meta["company"],
                    "ticker": table_meta["ticker"],
                    "filing_type": table_meta["filing_type"],
                    "filing_date": table_meta["filing_date"],
                    "report_period": table_meta["report_period"],
                    "quarter": table_meta["quarter"],
                    "statement_title": table_meta["title"],
                    "statement_category": table_meta["category"],
                    "row_label": row_label,
                    "period": period,
                    "value": value,
                    "source_csv": table_meta["csv_path"],
                }
            )

    if not facts:
        return facts, {}

    table_summary = {
        "table_id": table_meta["table_id"],
        "company": table_meta["company"],
        "ticker": table_meta["ticker"],
        "title": table_meta["title"],
        "category": table_meta["category"],
        "row_count": len(df),
        "period_columns": len(period_labels_seen),
        "fact_count": len(facts),
    }

    return facts, table_summary


def transform_table(
    table_meta: dict,
    table_df: pd.DataFrame,
) -> tuple[list[dict], dict]:
    raw_facts, raw_summary = transform_raw_table(table_meta, table_df)
    if raw_facts:
        return raw_facts, raw_summary

    facts = []

    table_df = promote_header(table_df)

    if table_df.empty:
        return facts, {}

    period_cols = find_period_columns(table_df)

    if not period_cols:
        return facts, {}

    label_cols = find_label_columns(table_df, period_cols)

    if not label_cols:
        return facts, {}

    for _, row in table_df.iterrows():

        row_label = build_row_label(row, label_cols)

        if not row_label:
            continue

        for period_col in period_cols:

            raw_value = row.get(period_col)

            value = parse_numeric(raw_value)

            if value is None:
                continue

            facts.append(
                {
                    "table_id": table_meta["table_id"],
                    "company": table_meta["company"],
                    "ticker": table_meta["ticker"],
                    "filing_type": table_meta["filing_type"],
                    "filing_date": table_meta["filing_date"],
                    "report_period": table_meta["report_period"],
                    "quarter": table_meta["quarter"],
                    "statement_title": table_meta["title"],
                    "statement_category": table_meta["category"],
                    "row_label": row_label,
                    "period": period_col,
                    "value": value,
                    "source_csv": table_meta["csv_path"],
                }
            )

    table_summary = {
        "table_id": table_meta["table_id"],
        "company": table_meta["company"],
        "ticker": table_meta["ticker"],
        "title": table_meta["title"],
        "category": table_meta["category"],
        "row_count": len(table_df),
        "period_columns": len(period_cols),
        "fact_count": len(facts),
    }

    return facts, table_summary


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------


def resolve_csv_path(catalog_path: Path, tables_dir: Path | None, csv_value: str) -> Path:
    csv_path = Path(normalize_text(csv_value))

    if csv_path.is_absolute():
        return csv_path

    catalog_relative = catalog_path.parent / csv_path
    if catalog_relative.exists():
        return catalog_relative

    if tables_dir is not None:
        tables_relative = tables_dir / csv_path.name
        if tables_relative.exists():
            return tables_relative

    return catalog_relative


def run_transform(
    catalog_path: Path,
    output_dir: Path,
    tables_dir: Path | None = None,
) -> dict:
    catalog = pd.read_csv(catalog_path, dtype=str, keep_default_na=False)

    output_dir.mkdir(parents=True, exist_ok=True)

    all_facts = []
    all_tables = []
    missing_csvs = []
    unreadable_csvs = []

    total_tables = len(catalog)

    for idx, row in catalog.iterrows():

        csv_path = resolve_csv_path(catalog_path, tables_dir, row.get("csv_path", ""))

        if not csv_path.exists():
            missing_csvs.append(str(csv_path))
            continue

        table_df = load_table(csv_path)
        if table_df.empty:
            unreadable_csvs.append(str(csv_path))
            continue

        facts, summary = transform_table(
            row.to_dict(),
            table_df,
        )

        all_facts.extend(facts)

        if summary:
            all_tables.append(summary)

        if (idx + 1) % 100 == 0:
            print(
                f"Processed {idx + 1:,}/{total_tables:,} tables"
            )

    facts_df = pd.DataFrame(all_facts, columns=FACT_COLUMNS)

    tables_df = pd.DataFrame(all_tables, columns=TABLE_COLUMNS)

    catalog_df = catalog.copy()

    facts_path = output_dir / "facts.parquet"
    tables_path = output_dir / "tables.parquet"
    metadata_path = output_dir / "table_metadata.parquet"

    facts_df.to_parquet(facts_path, index=False)
    tables_df.to_parquet(tables_path, index=False)
    catalog_df.to_parquet(metadata_path, index=False)

    summary = {
        "catalog": str(catalog_path),
        "tables_seen": total_tables,
        "tables_transformed": len(tables_df),
        "facts_created": len(facts_df),
        "missing_csvs": len(missing_csvs),
        "unreadable_csvs": len(unreadable_csvs),
        "output_directory": str(output_dir),
        "outputs": {
            "facts": str(facts_path),
            "tables": str(tables_path),
            "table_metadata": str(metadata_path),
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print()
    print(f"Facts: {len(facts_df):,}")
    print(f"Tables: {len(tables_df):,}")
    print(f"Missing CSVs: {len(missing_csvs):,}")
    print(f"Unreadable CSVs: {len(unreadable_csvs):,}")
    print(f"Output: {output_dir}")
    return summary


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--catalog",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--tables",
        type=Path,
        required=False,
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    run_transform(
        catalog_path=args.catalog,
        tables_dir=args.tables,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
