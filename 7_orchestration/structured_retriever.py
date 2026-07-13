"""Retrieve citation-ready structured facts from DuckDB."""

from __future__ import annotations

import re
from pathlib import Path

import duckdb

from evidence import Evidence
from router import QueryPlan


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATABASE = ROOT_DIR / "1_data" / "structured" / "sec_tables.duckdb"


CATEGORY_TERMS = {
    "revenue_detail": ["revenue", "sales", "net sales"],
    "income_taxes": ["tax", "taxes", "income tax", "income taxes", "effective tax"],
    "cash_flow": ["cash flow", "operating cash", "free cash"],
    "income_statement": ["income", "earnings", "margin", "profit", "eps"],
    "balance_sheet": ["assets", "liabilities", "equity", "balance sheet"],
    "debt": ["debt", "borrowings", "maturity"],
    "segments": ["segment", "segments", "geographic", "business unit", "business", "businesses", "mix"],
    "share_data": ["shares", "eps", "repurchase"],
    "fair_value": ["fair value", "level 1", "level 2"],
    "leases": ["lease", "leases"],
}

GENERIC_ROW_TERMS = {"total", "subtotal", "other", "adjustment", "adjustments", "miscellaneous"}
LOW_SIGNAL_SEGMENT_ROWS = {"depreciation", "amortization", "depreciation and amortization"}


def categories_for_question(question: str) -> list[str]:
    lowered = question.lower()
    if "tax" in lowered:
        return ["income_taxes"]
    categories = [
        category
        for category, terms in CATEGORY_TERMS.items()
        if any(term in lowered for term in terms)
    ]
    if categories:
        return categories
    return [
        "revenue_detail",
        "income_statement",
        "cash_flow",
        "balance_sheet",
        "segments",
        "other_financial",
    ]


def query_terms(question: str) -> list[str]:
    terms = re.findall(r"[a-zA-Z][a-zA-Z0-9-]{3,}", question.lower())
    stop = {
        "what",
        "were",
        "with",
        "from",
        "that",
        "this",
        "they",
        "their",
        "compare",
        "explain",
        "between",
    }
    return [term for term in terms if term not in stop][:12]


def row_specificity_penalty(row_label: str) -> float:
    label = (row_label or "").strip().lower()
    if not label:
        return 0.15
    if label in GENERIC_ROW_TERMS:
        return 0.12
    if len(label) <= 3:
        return 0.08
    return 0.0


def category_row_bonus(statement_category: str, row_label: str, question: str) -> float:
    category = statement_category or ""
    label = (row_label or "").lower()
    lowered_question = question.lower()
    bonus = 0.0
    if category == "segments":
        if any(term in label for term in ["revenue", "revenues", "earnings", "premium", "sales", "optum", "unitedhealthcare"]):
            bonus += 0.28
        if any(term in label for term in LOW_SIGNAL_SEGMENT_ROWS):
            bonus -= 0.30
    if category == "revenue_detail" and any(term in lowered_question for term in ["cloud", "azure"]):
        if "cloud" in label or "azure" in label:
            bonus += 0.35
    if category == "cash_flow" and any(term in label for term in ["operating", "capital", "expenditure", "expenditures"]):
        bonus += 0.22
    return bonus


def diversify_structured_evidence(evidence: list[Evidence], plan: QueryPlan, limit: int) -> list[Evidence]:
    """Reduce repetitive table rows while preserving company/category coverage."""
    if limit <= 0:
        return []

    evidence.sort(
        key=lambda item: (
            item.score,
            item.metadata.get("filing_date", ""),
        ),
        reverse=True,
    )

    selected: list[Evidence] = []
    seen_ids: set[str] = set()
    row_counts: dict[tuple[str, str, str], int] = {}
    filing_counts: dict[tuple[str, str], int] = {}

    max_per_row = 2
    max_per_filing = 4 if len(plan.companies) <= 1 else 3

    for item in evidence:
        meta = item.metadata
        row_key = (
            str(meta.get("ticker", "")),
            str(meta.get("statement_category", "")),
            str(meta.get("row_label", "")).lower(),
        )
        filing_key = (str(meta.get("ticker", "")), str(meta.get("source_file", "")))
        if row_counts.get(row_key, 0) >= max_per_row:
            continue
        if filing_counts.get(filing_key, 0) >= max_per_filing:
            continue
        selected.append(item)
        seen_ids.add(item.id)
        row_counts[row_key] = row_counts.get(row_key, 0) + 1
        filing_counts[filing_key] = filing_counts.get(filing_key, 0) + 1
        if len(selected) >= limit:
            return selected

    for item in evidence:
        if item.id in seen_ids:
            continue
        selected.append(item)
        if len(selected) >= limit:
            break

    return selected[:limit]


def retrieve_structured_evidence(
    plan: QueryPlan,
    database_path: Path = DEFAULT_DATABASE,
    limit: int = 24,
) -> list[Evidence]:
    if not database_path.exists():
        return []

    categories = categories_for_question(plan.question)
    terms = query_terms(plan.question)
    con = duckdb.connect(str(database_path), read_only=True)

    targets = plan.companies or [None]
    per_target_limit = max(limit * 6 // max(len(targets), 1), limit)
    rows = []

    for ticker_filter in targets:
        where = [
            "statement_category NOT IN ('table_of_contents', 'other')",
            "value IS NOT NULL",
        ]
        params: list = []

        if ticker_filter:
            where.append("ticker = ?")
            params.append(ticker_filter)

        if categories:
            placeholders = ", ".join(["?"] * len(categories))
            where.append(f"statement_category IN ({placeholders})")
            params.extend(categories)

        sql = f"""
            SELECT
                table_id,
                company,
                ticker,
                filing_type,
                CAST(filing_date AS VARCHAR) AS filing_date,
                report_period,
                statement_title,
                statement_category,
                row_label,
                period,
                value,
                source_csv,
                source_file,
                confidence,
                quality_flags
            FROM facts
            WHERE {" AND ".join(where)}
            ORDER BY filing_date DESC, statement_category, row_label
            LIMIT {per_target_limit}
        """
        rows.extend(con.execute(sql, params).fetchall())

    con.close()

    evidence: list[Evidence] = []
    seen = set()
    for row in rows:
        (
            table_id,
            company,
            ticker,
            filing_type,
            filing_date,
            report_period,
            statement_title,
            statement_category,
            row_label,
            period,
            value,
            source_csv,
            source_file,
            confidence,
            quality_flags,
        ) = row

        readable_category = str(statement_category).replace("_", " ")
        searchable = f"{statement_title} {readable_category} {statement_category} {row_label} {period}".lower()
        score = 0.5
        score += 0.30 if ticker in plan.companies else 0
        score += sum(0.08 for term in terms if term in searchable)
        score += 0.20 if statement_category in categories[:2] else 0
        score += category_row_bonus(str(statement_category), str(row_label), plan.question)
        score -= row_specificity_penalty(str(row_label))

        key = (ticker, statement_category, row_label, period, value, source_file)
        if key in seen:
            continue
        seen.add(key)

        citation = f"{ticker} {filing_type} filed {filing_date}; table {table_id}; CSV {source_csv}"
        text = (
            f"{ticker} | {readable_category} | {row_label} | {period} | value={value}\n"
            f"Statement/table title: {statement_title}\n"
            f"Source filing: {source_file}"
        )
        evidence.append(
            Evidence(
                id=f"structured:{table_id}:{len(evidence)}",
                source_type="structured",
                citation=citation,
                title=f"{ticker} {statement_category}: {row_label}",
                text=text,
                score=round(score, 4),
                metadata={
                    "table_id": table_id,
                    "company": company,
                    "ticker": ticker,
                    "filing_type": filing_type,
                    "filing_date": filing_date,
                    "report_period": report_period,
                    "statement_category": statement_category,
                    "row_label": row_label,
                    "period": period,
                    "value": value,
                    "source_csv": source_csv,
                    "source_file": source_file,
                    "confidence": confidence,
                    "quality_flags": quality_flags,
                },
            )
        )

    evidence = diversify_structured_evidence(evidence, plan, limit=max(limit * 3, limit))
    evidence.sort(key=lambda item: item.score, reverse=True)

    if not plan.companies:
        return evidence[:limit]

    balanced = []
    for ticker in plan.companies:
        balanced.extend([item for item in evidence if item.metadata.get("ticker") == ticker][: max(1, limit // len(plan.companies))])
    if len(balanced) < limit:
        seen_ids = {item.id for item in balanced}
        balanced.extend([item for item in evidence if item.id not in seen_ids][: limit - len(balanced)])
    return balanced[:limit]
