import csv

import pandas as pd

from conftest import load_module_from_path


transform = load_module_from_path("extraction_transform", "2_extraction/transform.py")
parse_numeric = transform.parse_numeric
resolve_csv_path = transform.resolve_csv_path
run_transform = transform.run_transform
transform_table = transform.transform_table


def _meta(**overrides):
    base = {
        "table_id": "EX__table_001",
        "company": "Example Co",
        "ticker": "EX",
        "filing_type": "10-K",
        "filing_date": "2026-02-01",
        "report_period": "2025-12-31",
        "quarter": "",
        "title": "Revenue by segment",
        "category": "revenue_detail",
        "csv_path": "tables/EX__table_001.csv",
    }
    base.update(overrides)
    return base


def test_parse_numeric_handles_accounting_formats():
    assert parse_numeric("($1,234.50)") == -1234.50
    assert parse_numeric("12.5%") == 12.5
    assert parse_numeric("—") is None


def test_transform_table_combines_text_label_columns():
    df = pd.DataFrame(
        [
            ["Segment", "Product", "2025", "2024"],
            ["North America", "Hardware", "$1,200", "$1,000"],
            ["Europe", "Services", "(250)", "200"],
        ]
    )

    facts, summary = transform_table(_meta(), df)

    assert summary["fact_count"] == 4
    assert facts[0]["row_label"] == "North America / Hardware"
    assert facts[2]["row_label"] == "Europe / Services"
    assert facts[2]["value"] == -250


def test_run_transform_writes_stable_outputs_and_resolves_tables_dir(tmp_path):
    catalog_path = tmp_path / "catalog.csv"
    tables_dir = tmp_path / "actual_tables"
    output_dir = tmp_path / "transformed"
    tables_dir.mkdir()
    table_file = tables_dir / "EX__table_001.csv"

    with table_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerows(
            [
                ["Metric", "2025", "2024"],
                ["Revenue", "10", "9"],
            ]
        )

    with catalog_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_meta()))
        writer.writeheader()
        writer.writerow(_meta(csv_path="EX__table_001.csv"))

    assert resolve_csv_path(catalog_path, tables_dir, "EX__table_001.csv") == table_file

    summary = run_transform(catalog_path, output_dir, tables_dir=tables_dir)

    assert summary["facts_created"] == 2
    facts = pd.read_parquet(output_dir / "facts.parquet")
    metadata = pd.read_parquet(output_dir / "table_metadata.parquet")
    assert facts.columns.tolist() == [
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
    assert metadata.iloc[0]["csv_path"] == "EX__table_001.csv"
