import duckdb
import pandas as pd

from conftest import load_module_from_path


load = load_module_from_path("extraction_load", "2_extraction/load.py")


def test_run_load_creates_enriched_facts_indexes_and_views(tmp_path):
    input_dir = tmp_path / "transformed"
    input_dir.mkdir()
    database_path = tmp_path / "sec_tables.duckdb"

    pd.DataFrame(
        [
            {
                "table_id": "EX__table_001",
                "company": "Example Co",
                "ticker": "EX",
                "filing_type": "10-K",
                "filing_date": "2026-02-01",
                "report_period": "2025-12-31",
                "quarter": "",
                "statement_title": "Revenue",
                "statement_category": "revenue_detail",
                "row_label": "Revenue",
                "period": "2025",
                "value": 10,
                "source_csv": "tables/EX__table_001.csv",
            }
        ]
    ).to_parquet(input_dir / "facts.parquet", index=False)

    pd.DataFrame(
        [
            {
                "table_id": "EX__table_001",
                "company": "Example Co",
                "ticker": "EX",
                "title": "Revenue",
                "category": "revenue_detail",
                "row_count": 2,
                "period_columns": 1,
                "fact_count": 1,
            }
        ]
    ).to_parquet(input_dir / "tables.parquet", index=False)

    pd.DataFrame(
        [
            {
                "table_id": "EX__table_001",
                "source_file": "EX_10K_2026-02-01_full.txt",
                "company": "Example Co",
                "ticker": "EX",
                "filing_type": "10-K",
                "filing_date": "2026-02-01",
                "report_period": "2025-12-31",
                "quarter": "",
                "title": "Revenue",
                "category": "revenue_detail",
                "confidence": "0.95",
                "quality_flags": "",
                "csv_path": "tables/EX__table_001.csv",
            }
        ]
    ).to_parquet(input_dir / "table_metadata.parquet", index=False)

    load.run_load(input_dir, database_path)

    con = duckdb.connect(str(database_path), read_only=True)
    facts = con.execute("SELECT ticker, value, source_file, extracted_title FROM facts").fetchall()
    views = {name for (name,) in con.execute("SHOW TABLES").fetchall()}

    assert facts == [("EX", 10.0, "EX_10K_2026-02-01_full.txt", "Revenue")]
    assert {"company_facts", "latest_facts", "filing_counts"} <= views
    assert con.execute("SELECT COUNT(*) FROM latest_facts").fetchone()[0] == 1
