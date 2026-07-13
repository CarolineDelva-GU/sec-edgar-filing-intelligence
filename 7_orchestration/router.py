"""Route questions to structured, unstructured, or hybrid retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


ROOT_DIR = Path(__file__).resolve().parent.parent


NUMERIC_TERMS = {
    "revenue",
    "sales",
    "income",
    "earnings",
    "cash flow",
    "assets",
    "liabilities",
    "debt",
    "margin",
    "eps",
    "share",
    "segment",
    "segments",
    "tax",
    "taxes",
    "balance sheet",
    "statement",
    "how much",
    "amount",
    "total",
    "growth",
}
NARRATIVE_TERMS = {
    "why",
    "say",
    "said",
    "disclose",
    "disclosed",
    "describe",
    "described",
    "driver",
    "drivers",
    "risk",
    "risks",
    "explain",
    "strategy",
    "outlook",
    "guidance",
    "management",
    "discussion",
    "changed",
    "change",
    "mix",
    "business",
    "businesses",
    "factor",
    "factors",
    "litigation",
    "regulatory",
}
PEER_GROUPS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "pharmaceuticals": (
        (
            "pharmaceutical",
            "pharmaceuticals",
            "pharma",
            "drug maker",
            "drug makers",
            "biopharma",
            "biopharmaceutical",
            "medicine companies",
        ),
        ("JNJ", "PFE", "LLY", "MRK", "ABBV"),
    ),
    "technology": (
        ("technology companies", "tech companies", "large tech", "megacap tech"),
        ("AAPL", "MSFT", "GOOG", "AMZN", "META", "NVDA"),
    ),
    "banks": (
        ("banks", "major banks", "large banks", "banking companies"),
        ("JPM", "BAC", "GS", "MS"),
    ),
}


@dataclass
class QueryPlan:
    question: str
    companies: list[str]
    intent: str
    use_structured: bool
    use_unstructured: bool


def extract_tickers(question: str, known_tickers: set[str] | None = None) -> list[str]:
    candidates = re.findall(r"\b[A-Z]{1,5}\b", question)
    ignore = {"SEC", "GAAP", "EPS", "CEO", "CFO", "MD", "US", "AI"}
    tickers = []
    for candidate in candidates:
        if candidate in ignore:
            continue
        if known_tickers and candidate not in known_tickers:
            continue
        if candidate not in tickers:
            tickers.append(candidate)
    return tickers


def normalize_company_name(name: str) -> str:
    """Normalize company names for matching user text to corpus tickers."""
    name = name.lower()
    name = name.replace("’s", " ").replace("'s", " ")
    name = re.sub(r"^\s*the\s+", "", name)
    suffixes = [
        " incorporated",
        " corporation",
        " company",
        " holdings",
        " platforms",
        " technologies",
        " inc",
        " corp",
        "& co",
        " co",
        " ltd",
        " plc",
    ]
    for suffix in suffixes:
        name = name.replace(suffix, " ")
    return re.sub(r"[^a-z0-9\s]", " ", name).strip()


def extract_company_tickers(question: str, company_tickers: Mapping[str, str] | None = None) -> list[str]:
    """Resolve company names in the question to ticker symbols.

    The processed corpus stores canonical names such as "NVIDIA Corporation".
    Users naturally ask for "NVIDIA", so routing needs fuzzy canonical-name
    matching before retrieval starts.
    """
    if not company_tickers:
        return []

    normalized_question = f" {normalize_company_name(question)} "
    matches: list[tuple[int, str]] = []
    for company, ticker in company_tickers.items():
        normalized_company = normalize_company_name(company)
        if not normalized_company:
            continue
        aliases = {normalized_company}
        first_token = normalized_company.split()[0]
        if len(first_token) >= 4:
            aliases.add(first_token)
        if "walt disney" in normalized_company:
            aliases.add("disney")

        for alias in aliases:
            if f" {alias} " in normalized_question:
                # Prefer longer, more specific matches when multiple aliases hit.
                matches.append((len(alias), ticker))
                break

    matches.sort(reverse=True)
    tickers = []
    for _, ticker in matches:
        if ticker not in tickers:
            tickers.append(ticker)
    return tickers


def extract_peer_group_tickers(question: str, known_tickers: set[str] | None = None) -> list[str]:
    """Map sector/peer-group wording to available tickers.

    This handles questions like "major pharmaceutical companies" where the user
    is asking for an industry peer set rather than naming each issuer.
    """
    lowered = question.lower()
    tickers: list[str] = []

    for _, (triggers, group_tickers) in PEER_GROUPS.items():
        if not any(trigger in lowered for trigger in triggers):
            continue
        for ticker in group_tickers:
            if known_tickers and ticker not in known_tickers:
                continue
            if ticker not in tickers:
                tickers.append(ticker)

    return tickers


def infer_intent(question: str) -> str:
    lowered = question.lower()
    if any(term in lowered for term in ["risk", "litigation", "regulatory", "cyber"]):
        return "risk_analysis"
    if any(term in lowered for term in ["compare", "versus", " vs "]):
        return "comparison"
    if any(term in lowered for term in ["growth", "trend", "outlook", "guidance", "changed", "change", "mix"]):
        return "trend_analysis"
    if any(term in lowered for term in ["revenue", "earnings", "income", "cash flow", "margin"]):
        return "financial_performance"
    return "general_research"


def route_question(
    question: str,
    known_tickers: set[str] | None = None,
    company_tickers: Mapping[str, str] | None = None,
) -> QueryPlan:
    lowered = question.lower()
    numeric = any(term in lowered for term in NUMERIC_TERMS)
    narrative = any(term in lowered for term in NARRATIVE_TERMS)

    # Most investment questions benefit from both: numbers plus filing language.
    if numeric and narrative:
        use_structured = True
        use_unstructured = True
    elif numeric:
        use_structured = True
        use_unstructured = "explain" in lowered or "why" in lowered
    elif narrative:
        use_structured = False
        use_unstructured = True
    else:
        use_structured = True
        use_unstructured = True

    companies = extract_tickers(question, known_tickers=known_tickers)
    for ticker in extract_company_tickers(question, company_tickers=company_tickers):
        if ticker not in companies:
            companies.append(ticker)
    if not companies:
        companies.extend(extract_peer_group_tickers(question, known_tickers=known_tickers))

    return QueryPlan(
        question=question,
        companies=companies,
        intent=infer_intent(question),
        use_structured=use_structured,
        use_unstructured=use_unstructured,
    )
