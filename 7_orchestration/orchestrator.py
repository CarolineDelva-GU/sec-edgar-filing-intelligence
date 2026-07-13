"""Hybrid structured + unstructured SEC evidence orchestration."""

from __future__ import annotations

import json
import re
from pathlib import Path

import duckdb

from answer import generate_hybrid_answer
from evidence import Evidence, source_list
from router import QueryPlan, route_question
from structured_retriever import retrieve_structured_evidence
from unstructured_retriever import retrieve_unstructured_evidence


ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "1_data" / "unstructured" / "processed"
STRUCTURED_DB = ROOT_DIR / "1_data" / "structured" / "sec_tables.duckdb"


INTENT_CATEGORY_TARGETS = {
    "financial_performance": {"revenue_detail", "income_statement", "cash_flow", "segments"},
    "trend_analysis": {"revenue_detail", "income_statement", "cash_flow", "segments"},
    "comparison": {"revenue_detail", "income_statement", "segments"},
}

STOP_TERMS = {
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
    "company",
    "companies",
    "major",
    "over",
    "last",
    "years",
}


def known_tickers() -> set[str]:
    try:
        path = PROCESSED_DIR / "ticker_lookup.json"
        return set(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return set()


def known_company_tickers() -> dict[str, str]:
    """Build a company-name to ticker map from available local artifacts."""
    company_tickers: dict[str, str] = {}

    chunks_path = PROCESSED_DIR / "chunks.json"
    if chunks_path.exists():
        try:
            chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
            for chunk in chunks:
                company = (chunk.get("company") or "").strip()
                ticker = (chunk.get("ticker") or "").strip().upper()
                if company and ticker:
                    company_tickers.setdefault(company, ticker)
        except Exception:
            pass

    if STRUCTURED_DB.exists():
        try:
            con = duckdb.connect(str(STRUCTURED_DB), read_only=True)
            rows = con.execute(
                """
                SELECT DISTINCT company, ticker
                FROM table_metadata
                WHERE company IS NOT NULL
                  AND ticker IS NOT NULL
                  AND company <> ''
                  AND ticker <> ''
                """
            ).fetchall()
            con.close()
            for company, ticker in rows:
                company_tickers.setdefault(str(company).strip(), str(ticker).strip().upper())
        except Exception:
            pass

    # High-value aliases where common user wording differs from canonical names.
    aliases = {
        "Amazon": "AMZN",
        "Boeing": "BA",
        "Disney": "DIS",
        "Walt Disney": "DIS",
        "Microsoft": "MSFT",
        "NVIDIA": "NVDA",
        "Nvidia": "NVDA",
        "Google": "GOOG",
        "Alphabet": "GOOG",
        "Meta": "META",
        "Facebook": "META",
        "Berkshire": "BRK",
        "JPMorgan": "JPM",
        "JP Morgan": "JPM",
        "Johnson & Johnson": "JNJ",
    }
    for alias, ticker in aliases.items():
        if ticker in known_tickers() or not company_tickers:
            company_tickers.setdefault(alias, ticker)

    return company_tickers


def important_query_terms(question: str) -> list[str]:
    return [
        term
        for term in re.findall(r"[a-zA-Z][a-zA-Z0-9-]{3,}", question.lower())
        if term not in STOP_TERMS
    ][:16]


def target_sections_for_plan(plan: QueryPlan) -> set[str]:
    question = plan.question.lower()
    if plan.intent == "risk_analysis":
        return {"ITEM 1A"}
    if any(term in question for term in ["cash flow", "capital expenditure", "capital expenditures", "capex", "segment", "segments"]):
        return {"ITEM 2"}
    if plan.intent in {"financial_performance", "trend_analysis", "comparison"}:
        return {"ITEM 7"}
    return set()


def evidence_relevance_score(item: Evidence, plan: QueryPlan) -> float:
    text = f"{item.title} {item.text} {json.dumps(item.metadata, default=str)}".lower()
    score = float(item.score or 0.0)

    if plan.companies and item.metadata.get("ticker") in plan.companies:
        score += 0.75

    terms = important_query_terms(plan.question)
    score += min(sum(0.12 for term in terms if term in text), 0.9)

    if item.source_type == "structured":
        category = item.metadata.get("statement_category")
        if category in INTENT_CATEGORY_TARGETS.get(plan.intent, set()):
            score += 0.55
        if category == "segments" and any(term in text for term in ["optum", "unitedhealthcare", "revenue", "earnings"]):
            score += 0.35
    else:
        section = item.metadata.get("section")
        if section in target_sections_for_plan(plan):
            score += 0.55
        if plan.intent == "risk_analysis" and any(term in text for term in ["risk", "regulatory", "litigation", "compliance"]):
            score += 0.35

    return round(score, 4)


def rerank_evidence_for_plan(evidence: list[Evidence], plan: QueryPlan, limit: int) -> list[Evidence]:
    """Lightweight final rerank for precision and evidence diversity."""
    rescored = []
    for item in evidence:
        adjusted = Evidence(
            id=item.id,
            source_type=item.source_type,
            citation=item.citation,
            title=item.title,
            text=item.text,
            score=evidence_relevance_score(item, plan),
            metadata=item.metadata,
        )
        rescored.append(adjusted)

    rescored.sort(key=lambda item: (item.score, item.metadata.get("filing_date", "")), reverse=True)

    selected: list[Evidence] = []
    seen_ids: set[str] = set()
    ticker_counts: dict[str, int] = {}
    filing_counts: dict[tuple[str, str], int] = {}
    row_counts: dict[tuple[str, str, str], int] = {}

    max_per_ticker = max(2, limit // max(len(plan.companies), 1) + 2) if plan.companies else limit

    for item in rescored:
        meta = item.metadata
        ticker = str(meta.get("ticker", ""))
        filing_key = (ticker, str(meta.get("source_file", "")))
        row_key = (
            ticker,
            str(meta.get("statement_category", "")),
            str(meta.get("row_label", "")).lower(),
        )
        if ticker and ticker_counts.get(ticker, 0) >= max_per_ticker:
            continue
        if filing_key[1] and filing_counts.get(filing_key, 0) >= 3:
            continue
        if item.source_type == "structured" and row_counts.get(row_key, 0) >= 2:
            continue
        selected.append(item)
        seen_ids.add(item.id)
        if ticker:
            ticker_counts[ticker] = ticker_counts.get(ticker, 0) + 1
        filing_counts[filing_key] = filing_counts.get(filing_key, 0) + 1
        row_counts[row_key] = row_counts.get(row_key, 0) + 1
        if len(selected) >= limit:
            return selected

    for item in rescored:
        if item.id not in seen_ids:
            selected.append(item)
            if len(selected) >= limit:
                break

    return selected[:limit]


def merge_evidence(structured: list[Evidence], unstructured: list[Evidence], limit: int = 18) -> list[Evidence]:
    combined = structured + unstructured
    combined.sort(
        key=lambda item: (
            1 if item.source_type == "structured" else 0,
            item.score,
        ),
        reverse=True,
    )
    return combined[:limit]


def merge_evidence_for_plan(structured: list[Evidence], unstructured: list[Evidence], plan: QueryPlan, limit: int = 18) -> list[Evidence]:
    return rerank_evidence_for_plan(structured + unstructured, plan, limit=limit)


def answer_question(
    question: str,
    use_llm: bool = True,
    structured_limit: int = 10,
    unstructured_limit: int = 8,
) -> dict:
    plan: QueryPlan = route_question(
        question,
        known_tickers=known_tickers(),
        company_tickers=known_company_tickers(),
    )

    structured = (
        retrieve_structured_evidence(plan, limit=structured_limit)
        if plan.use_structured
        else []
    )
    unstructured = (
        retrieve_unstructured_evidence(plan, limit=unstructured_limit)
        if plan.use_unstructured
        else []
    )
    evidence = merge_evidence_for_plan(structured, unstructured, plan)
    answer = generate_hybrid_answer(question, evidence, use_llm=use_llm)

    return {
        "question": question,
        "plan": {
            "companies": plan.companies,
            "intent": plan.intent,
            "use_structured": plan.use_structured,
            "use_unstructured": plan.use_unstructured,
        },
        "answer": answer,
        "sources": source_list(evidence),
    }
