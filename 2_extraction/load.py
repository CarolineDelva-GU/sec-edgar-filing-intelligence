"""
load.py

Load transformed SEC data into DuckDB.

Input:
    transformed/
        facts.parquet
        tables.parquet
        table_metadata.parquet

Output:
    sec.duckdb

Usage:
    python load.py \
        --input transformed \
        --database sec.duckdb
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb


TABLE_FILES = {
    "facts": "facts.parquet",
    "tables": "tables.parquet",
    "table_metadata": "table_metadata.parquet",
}


def create_indexes(con):
    for name, sql in {
        "idx_facts_ticker": "CREATE INDEX IF NOT EXISTS idx_facts_ticker ON facts(ticker)",
        "idx_facts_company": "CREATE INDEX IF NOT EXISTS idx_facts_company ON facts(company)",
        "idx_facts_filing_date": "CREATE INDEX IF NOT EXISTS idx_facts_filing_date ON facts(filing_date)",
        "idx_facts_row_label": "CREATE INDEX IF NOT EXISTS idx_facts_row_label ON facts(row_label)",
        "idx_facts_category": "CREATE INDEX IF NOT EXISTS idx_facts_category ON facts(statement_category)",
        "idx_metadata_ticker": "CREATE INDEX IF NOT EXISTS idx_metadata_ticker ON table_metadata(ticker)",
        "idx_tables_category": "CREATE INDEX IF NOT EXISTS idx_tables_category ON tables(category)",
    }.items():
        con.execute(
            sql
        )
        print(f"Created index: {name}")


def load_parquet(con, parquet_file: Path, table_name: str) -> int:
    if not parquet_file.exists():
        raise FileNotFoundError(f"Missing required parquet: {parquet_file}")

    print(f"Loading {table_name}...")

    con.execute(
        f"""
        CREATE OR REPLACE TABLE {table_name} AS
        SELECT *
        FROM read_parquet(?)
        """,
        [parquet_file.as_posix()],
    )

    if table_name == "facts":
        con.execute(
            """
            ALTER TABLE facts
            ALTER COLUMN value SET DATA TYPE DOUBLE
            """
        )
        con.execute(
            """
            ALTER TABLE facts
            ALTER COLUMN filing_date SET DATA TYPE DATE
            USING TRY_CAST(filing_date AS DATE)
            """
        )

    count = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]

    print(f"  {count:,} rows")
    return count


def validate_loaded_tables(con) -> None:
    required_columns = {
        "facts": {"table_id", "ticker", "filing_date", "statement_category", "row_label", "period", "value"},
        "tables": {"table_id", "ticker", "category", "fact_count"},
        "table_metadata": {"table_id", "ticker", "filing_type", "filing_date", "csv_path"},
    }

    for table_name, columns in required_columns.items():
        existing = {
            row[1]
            for row in con.execute(f"PRAGMA table_info('{table_name}')").fetchall()
        }
        missing = columns - existing
        if missing:
            missing_text = ", ".join(sorted(missing))
            raise ValueError(f"{table_name} is missing required columns: {missing_text}")


def add_enriched_columns(con) -> None:
    con.execute(
        """
        CREATE OR REPLACE TABLE facts AS
        SELECT
            f.*,
            m.source_file,
            m.title AS extracted_title,
            m.confidence,
            m.quality_flags
        FROM facts f
        LEFT JOIN table_metadata m USING (table_id)
        """
    )


def create_views(con):
    con.execute(
        """
        CREATE OR REPLACE VIEW company_facts AS
        SELECT
            ticker,
            company,
                statement_category,
                filing_type,
                row_label,
                period,
                filing_date,
                report_period,
                value
        FROM facts
        """
    )

    con.execute(
        """
        CREATE OR REPLACE VIEW latest_facts AS
        SELECT *
        FROM (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY
                        ticker,
                        row_label,
                        period,
                        statement_category
                    ORDER BY filing_date DESC
                ) AS rn
            FROM facts
        )
        WHERE rn = 1
        """
    )

    con.execute(
        """
        CREATE OR REPLACE VIEW filing_counts AS
        SELECT
            ticker,
            company,
            COUNT(DISTINCT source_file) AS filings,
            COUNT(*) AS extracted_tables
        FROM table_metadata
        GROUP BY
            ticker,
            company
        """
    )


def analyze_database(con):
    print("\nDatabase summary")

    facts = con.execute(
        "SELECT COUNT(*) FROM facts"
    ).fetchone()[0]

    tables = con.execute(
        "SELECT COUNT(*) FROM tables"
    ).fetchone()[0]

    metadata = con.execute(
        "SELECT COUNT(*) FROM table_metadata"
    ).fetchone()[0]

    companies = con.execute(
        """
        SELECT COUNT(DISTINCT ticker)
        FROM facts
        """
    ).fetchone()[0]

    categories = con.execute(
        """
        SELECT statement_category, COUNT(*) AS facts
        FROM facts
        GROUP BY statement_category
        ORDER BY facts DESC
        LIMIT 10
        """
    ).fetchall()

    print(f"Facts: {facts:,}")
    print(f"Tables: {tables:,}")
    print(f"Metadata Rows: {metadata:,}")
    print(f"Tickers: {companies:,}")
    print("Top fact categories:")
    for category, count in categories:
        print(f"  {category}: {count:,}")


def run_load(input_dir: Path, database_path: Path):
    parquet_files = {
        table_name: input_dir / file_name
        for table_name, file_name in TABLE_FILES.items()
    }

    print(f"Opening {database_path}")

    con = duckdb.connect(str(database_path))

    for table_name, parquet_file in parquet_files.items():
        load_parquet(con, parquet_file, table_name)

    validate_loaded_tables(con)
    add_enriched_columns(con)
    create_indexes(con)
    create_views(con)

    con.execute("CHECKPOINT")

    analyze_database(con)

    con.close()

    print("\nDone")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Directory containing parquet outputs"
    )

    parser.add_argument(
        "--database",
        required=True,
        type=Path,
        help="DuckDB database file"
    )

    args = parser.parse_args()

    run_load(
        input_dir=args.input,
        database_path=args.database
    )


if __name__ == "__main__":
    main()
