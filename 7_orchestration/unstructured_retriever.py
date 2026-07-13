"""Retrieve citation-ready narrative evidence from filing chunks."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from evidence import Evidence
from router import QueryPlan


ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "1_data" / "unstructured" / "processed"
RETRIEVAL_DIR = ROOT_DIR / "5_retrieval"
if str(RETRIEVAL_DIR) not in sys.path:
    sys.path.insert(0, str(RETRIEVAL_DIR))


def load_chunks(processed_dir: Path = PROCESSED_DIR) -> list[dict]:
    return json.loads((processed_dir / "chunks.json").read_text(encoding="utf-8"))


def important_terms(question: str) -> list[str]:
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
        "company",
        "companies",
        "major",
        "face",
        "addressing",
    }
    return [term for term in terms if term not in stop][:18]


RISK_ANALYSIS_TERMS = {
    "regulatory": 1.4,
    "regulation": 1.4,
    "regulations": 1.4,
    "compliance": 1.5,
    "fda": 1.4,
    "government regulation": 2.0,
    "regulatory compliance": 2.0,
    "cgmp": 1.8,
    "good manufacturing practices": 2.0,
    "manufacturing": 0.8,
    "approval": 0.9,
    "approvals": 0.9,
    "marketing": 0.8,
    "pricing": 0.9,
    "reimbursement": 0.9,
    "investigations": 1.0,
    "penalties": 1.0,
    "fines": 0.9,
    "recalls": 1.0,
    "product recalls": 1.5,
    "enforcement": 1.0,
    "data protection": 0.8,
    "cybersecurity": 0.8,
}


BOILERPLATE_TERMS = {
    "title of each class",
    "trading symbol",
    "large accelerated filer",
    "indicate by check mark",
    "new york stock exchange",
}


def target_sections_for_plan(plan: QueryPlan) -> set[str]:
    question = plan.question.lower()
    if plan.intent == "risk_analysis":
        return {"ITEM 1A"}
    if any(term in question for term in ["cash flow", "capital expenditure", "capital expenditures", "capex", "segment", "segments"]):
        return {"ITEM 2"}
    if plan.intent in {"financial_performance", "trend_analysis", "comparison"}:
        return {"ITEM 7"}
    return set()


def is_boilerplate_chunk(chunk: dict) -> bool:
    text = chunk.get("text", "").lower()
    if not text:
        return True
    return sum(1 for term in BOILERPLATE_TERMS if term in text) >= 2


def section_bonus(chunk: dict, plan: QueryPlan) -> float:
    targets = target_sections_for_plan(plan)
    section = chunk.get("section", "")
    if not targets:
        return 0.0
    if section in targets:
        return 2.0
    if not section:
        return -1.0
    return -1.0


def risk_analysis_bonus(text: str) -> float:
    return min(
        sum(weight for term, weight in RISK_ANALYSIS_TERMS.items() if term in text),
        8.0,
    )


def repair_extracted_text(text: str) -> str:
    """Clean common SEC text-conversion artifacts before answer generation."""
    replacements = {
        r"\bb\s+i\s+l\s+l\s+i\s+o\s+n\b": "billion",
        r"\bm\s+i\s+l\s+l\s+i\s+o\s+n\b": "million",
        r"\bt\s+h\s+o\s+u\s+s\s+a\s+n\s+d\b": "thousand",
        r"\bu\s+p\b": "up",
        r"\bd\s+o\s+w\s+n\b": "down",
        r"\by\s+e\s+a\s+r\b": "year",
    }
    cleaned = text
    for pattern, replacement in replacements.items():
        cleaned = re.sub(pattern, replacement, cleaned, flags=re.I)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"(?<=\d)\s+(?=%)", "", cleaned)
    cleaned = re.sub(r"\$\s+", "$", cleaned)
    return cleaned.strip()


def lexical_search(plan: QueryPlan, processed_dir: Path = PROCESSED_DIR, limit: int = 8) -> list[dict]:
    chunks = load_chunks(processed_dir)
    terms = important_terms(plan.question)
    scored_by_ticker: dict[str, list[tuple[float, dict]]] = {}

    for chunk in chunks:
        if plan.companies and chunk.get("ticker") not in plan.companies:
            continue
        if is_boilerplate_chunk(chunk):
            continue
        text = f"{chunk.get('section', '')} {chunk.get('text', '')}".lower()
        score = sum(1.0 for term in terms if term in text)
        if plan.intent == "risk_analysis" and "risk" in text:
            score += 2.0
        if plan.intent == "risk_analysis":
            score += risk_analysis_bonus(text)
        if plan.intent == "financial_performance" and any(term in text for term in ["revenue", "sales", "earnings", "cash flow"]):
            score += 1.5
        if plan.intent == "trend_analysis" and any(term in text for term in ["increase", "decrease", "growth", "decline", "outlook"]):
            score += 1.5
        score += section_bonus(chunk, plan)
        if score > 0:
            scored_by_ticker.setdefault(chunk.get("ticker", ""), []).append((score, chunk))

    for scored in scored_by_ticker.values():
        scored.sort(key=lambda item: (item[0], item[1].get("filing_date", "")), reverse=True)

    ordered: list[tuple[float, dict]] = []
    if plan.companies:
        per_company = max(1, limit // len(plan.companies))
        for ticker in plan.companies:
            ordered.extend(scored_by_ticker.get(ticker, [])[:per_company])

    if len(ordered) < limit:
        existing = {chunk.get("id") for _, chunk in ordered}
        leftovers = [
            item
            for scored in scored_by_ticker.values()
            for item in scored
            if item[1].get("id") not in existing
        ]
        leftovers.sort(key=lambda item: (item[0], item[1].get("filing_date", "")), reverse=True)
        ordered.extend(leftovers[: limit - len(ordered)])

    return [
        {**chunk, "retrieval_score": round(score, 4), "retrieval_method": "lexical"}
        for score, chunk in ordered[:limit]
    ]


def improve_chunk_precision(chunks: list[dict], plan: QueryPlan, limit: int) -> list[dict]:
    """Apply conservative Pass 1 filters/boosts to narrative candidates.

    This keeps the retrieval model unchanged but suppresses boilerplate, boosts
    intent-appropriate SEC sections, and avoids overloading the final context
    with multiple chunks from the same filing.
    """
    targets = target_sections_for_plan(plan)
    filtered: list[dict] = []
    for chunk in chunks:
        if plan.companies and chunk.get("ticker") not in plan.companies:
            continue
        if is_boilerplate_chunk(chunk):
            continue
        candidate = dict(chunk)
        score = float(candidate.get("retrieval_score", 0.0))
        score += section_bonus(candidate, plan)
        if plan.intent == "risk_analysis":
            score += risk_analysis_bonus(f"{candidate.get('section', '')} {candidate.get('text', '')}".lower())
        candidate["retrieval_score"] = round(score, 4)
        filtered.append(candidate)

    if not filtered:
        return chunks[:limit]

    # If we have enough on-target SEC sections, keep off-target sections out of
    # the final evidence pool. This is intentionally conservative to avoid
    # lowering recall when filings have imperfect section labels.
    section_matched = [chunk for chunk in filtered if chunk.get("section") in targets]
    if targets and len(section_matched) >= min(limit, max(1, len(plan.companies) or 1)):
        filtered = section_matched + [chunk for chunk in filtered if chunk.get("section") not in targets]

    filtered.sort(key=lambda item: (float(item.get("retrieval_score", 0.0)), item.get("filing_date", "")), reverse=True)

    max_per_filing = 1 if len(plan.companies) > 1 else 2
    by_filing: dict[tuple[str, str], int] = {}
    selected: list[dict] = []
    for chunk in filtered:
        filing_key = (chunk.get("ticker", ""), chunk.get("source_file", "") or chunk.get("filing_date", ""))
        if by_filing.get(filing_key, 0) >= max_per_filing:
            continue
        selected.append(chunk)
        by_filing[filing_key] = by_filing.get(filing_key, 0) + 1
        if len(selected) >= limit:
            break

    if len(selected) < limit:
        seen_ids = {str(chunk.get("id", chunk.get("chunk_id", ""))) for chunk in selected}
        for chunk in filtered:
            chunk_id = str(chunk.get("id", chunk.get("chunk_id", "")))
            if chunk_id not in seen_ids:
                selected.append(chunk)
                seen_ids.add(chunk_id)
            if len(selected) >= limit:
                break

    return selected[:limit]


def balance_chunks_by_company(chunks: list[dict], companies: list[str], limit: int) -> list[dict]:
    """Preserve peer-group coverage before answer generation.

    Vector retrieval can return many high-scoring chunks from one issuer. For
    peer-group questions, a slightly lower-scoring chunk from a missing company
    is usually more useful than a fourth near-duplicate from the same company.
    """
    if not companies or limit <= 0:
        return chunks[:limit]

    by_ticker: dict[str, list[dict]] = {ticker: [] for ticker in companies}
    extras: list[dict] = []
    seen_ids: set[str] = set()

    for chunk in chunks:
        chunk_id = str(chunk.get("id", chunk.get("chunk_id", "")))
        if chunk_id in seen_ids:
            continue
        seen_ids.add(chunk_id)
        ticker = chunk.get("ticker", "")
        if ticker in by_ticker:
            by_ticker[ticker].append(chunk)
        else:
            extras.append(chunk)

    for ticker in by_ticker:
        by_ticker[ticker].sort(key=lambda item: (float(item.get("retrieval_score", 0.0)), item.get("filing_date", "")), reverse=True)

    balanced: list[dict] = []
    per_company = max(1, limit // len(companies))
    for ticker in companies:
        balanced.extend(by_ticker[ticker][:per_company])

    used = {str(chunk.get("id", chunk.get("chunk_id", ""))) for chunk in balanced}
    leftovers = [
        chunk
        for ticker in companies
        for chunk in by_ticker[ticker][per_company:]
        if str(chunk.get("id", chunk.get("chunk_id", ""))) not in used
    ]
    leftovers.extend(chunk for chunk in extras if str(chunk.get("id", chunk.get("chunk_id", ""))) not in used)
    leftovers.sort(key=lambda item: (float(item.get("retrieval_score", 0.0)), item.get("filing_date", "")), reverse=True)
    balanced.extend(leftovers[: max(0, limit - len(balanced))])

    return balanced[:limit]


def merge_chunk_candidates(*candidate_lists: list[dict]) -> list[dict]:
    merged: list[dict] = []
    best_by_id: dict[str, dict] = {}
    for candidates in candidate_lists:
        for chunk in candidates:
            chunk_id = str(chunk.get("id", chunk.get("chunk_id", "")))
            existing = best_by_id.get(chunk_id)
            if existing is None or float(chunk.get("retrieval_score", 0.0)) > float(existing.get("retrieval_score", 0.0)):
                best_by_id[chunk_id] = chunk
    merged.extend(best_by_id.values())
    merged.sort(key=lambda item: (float(item.get("retrieval_score", 0.0)), item.get("filing_date", "")), reverse=True)
    return merged


def vector_search(plan: QueryPlan, limit: int = 8) -> list[dict]:
    from search import load_artifacts, retrieve_chunks

    artifacts = load_artifacts(require_index=True)
    return retrieve_chunks(
        query=plan.question,
        companies=plan.companies,
        intent=plan.intent,
        artifacts=artifacts,
        k=limit,
    )


def retrieve_unstructured_evidence(
    plan: QueryPlan,
    processed_dir: Path = PROCESSED_DIR,
    limit: int = 8,
    prefer_vector: bool = True,
) -> list[Evidence]:
    chunks: list[dict]
    candidate_limit = max(limit * 4, len(plan.companies) * 4 if plan.companies else limit)
    if prefer_vector:
        try:
            chunks = vector_search(plan, limit=candidate_limit)
            method = "vector"
            if plan.intent == "risk_analysis":
                lexical_chunks = lexical_search(plan, processed_dir=processed_dir, limit=candidate_limit)
                chunks = merge_chunk_candidates(lexical_chunks, chunks)
                method = "hybrid_vector_lexical"
        except Exception:
            chunks = lexical_search(plan, processed_dir=processed_dir, limit=candidate_limit)
            method = "lexical_fallback"
    else:
        chunks = lexical_search(plan, processed_dir=processed_dir, limit=candidate_limit)
        method = "lexical"

    chunks = improve_chunk_precision(chunks, plan, limit=candidate_limit)
    chunks = balance_chunks_by_company(chunks, plan.companies, limit)

    evidence = []
    for chunk in chunks:
        ticker = chunk.get("ticker", "")
        filing_type = chunk.get("filing_type", "")
        filing_date = chunk.get("filing_date", "")
        section = chunk.get("section") or "unknown section"
        source_file = chunk.get("source_file", "")
        chunk_id = chunk.get("chunk_id")
        citation = f"{ticker} {filing_type} filed {filing_date}; {section}; chunk {chunk_id}; {source_file}"
        text = repair_extracted_text(chunk.get("text", ""))
        evidence.append(
            Evidence(
                id=f"unstructured:{chunk.get('id', chunk_id)}",
                source_type="unstructured",
                citation=citation,
                title=f"{ticker} {section} narrative excerpt",
                text=text,
                score=float(chunk.get("retrieval_score", 0.0)),
                metadata={**chunk, "text": text, "retrieval_method": chunk.get("retrieval_method", method)},
            )
        )

    return evidence
