"""Lightweight query routing for retrieval."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

VALID_INTENTS = {
    "comparison",
    "risk_analysis",
    "trend_analysis",
    "financial_performance",
    "general_research",
}
PEER_GROUPS = {
    "pharmaceuticals": {
        "triggers": [
            "pharmaceutical",
            "pharmaceuticals",
            "pharma",
            "drug maker",
            "drug makers",
            "biopharma",
            "biopharmaceutical",
            "medicine companies",
        ],
        "tickers": ["JNJ", "PFE", "LLY", "MRK", "ABBV"],
    },
    "technology": {
        "triggers": ["technology companies", "tech companies", "large tech", "megacap tech"],
        "tickers": ["AAPL", "MSFT", "GOOG", "AMZN", "META", "NVDA"],
    },
    "banks": {
        "triggers": ["banks", "major banks", "large banks", "banking companies"],
        "tickers": ["JPM", "BAC", "GS", "MS"],
    },
}
COMPANY_ALIASES = {
    "amazon": "AMZN",
    "boeing": "BA",
    "disney": "DIS",
    "walt disney": "DIS",
    "microsoft": "MSFT",
    "nvidia": "NVDA",
    "google": "GOOG",
    "alphabet": "GOOG",
    "meta": "META",
    "facebook": "META",
    "jpmorgan": "JPM",
    "jp morgan": "JPM",
}


def heuristic_intent(question: str) -> str:
    lowered = question.lower()
    if any(word in lowered for word in ["compare", "versus", " vs ", "relative to"]):
        return "comparison"
    if any(word in lowered for word in ["risk", "litigation", "regulatory", "cybersecurity"]):
        return "risk_analysis"
    if any(word in lowered for word in ["trend", "growth", "decline", "outlook", "guidance"]):
        return "trend_analysis"
    if any(word in lowered for word in ["revenue", "earnings", "margin", "cash flow", "income"]):
        return "financial_performance"
    return "general_research"


def heuristic_companies(question: str, ticker_lookup_path: Path | None = None) -> list[str]:
    known = None
    if ticker_lookup_path and ticker_lookup_path.exists():
        known = set(json.loads(ticker_lookup_path.read_text(encoding="utf-8")))

    tickers = sorted(set(re.findall(r"\b[A-Z]{1,5}\b", question)))
    ignore = {"SEC", "GAAP", "CEO", "CFO", "EPS", "MD", "AI", "US"}
    tickers = [ticker for ticker in tickers if ticker not in ignore]

    if known is not None:
        tickers = [ticker for ticker in tickers if ticker in known]

    if not tickers:
        lowered = question.lower()
        for alias, ticker in COMPANY_ALIASES.items():
            if alias in lowered and (known is None or ticker in known) and ticker not in tickers:
                tickers.append(ticker)

    if not tickers:
        lowered = question.lower()
        for group in PEER_GROUPS.values():
            if any(trigger in lowered for trigger in group["triggers"]):
                tickers.extend(ticker for ticker in group["tickers"] if known is None or ticker in known)

    deduped = []
    for ticker in tickers:
        if ticker not in deduped:
            deduped.append(ticker)

    return deduped


def parse_json_response(content: str) -> dict:
    content = content.strip()
    if content.startswith("```json"):
        content = content.removeprefix("```json").removesuffix("```").strip()
    elif content.startswith("```"):
        content = content.removeprefix("```").removesuffix("```").strip()
    return json.loads(content)


def analyze_query(question: str, use_llm: bool = True) -> dict:
    fallback = {
        "companies": heuristic_companies(
            question,
            Path(__file__).resolve().parent.parent / "1_data" / "unstructured" / "processed" / "ticker_lookup.json",
        ),
        "intent": heuristic_intent(question),
    }

    if not use_llm or not os.getenv("OPENAI_API_KEY"):
        return fallback

    prompt = f"""
You are helping route financial research questions over SEC filings.

Extract:
1. Companies or tickers mentioned. Prefer tickers when explicit.
2. Intent.

Valid intents:
- comparison
- risk_analysis
- trend_analysis
- financial_performance
- general_research

Return ONLY valid JSON with keys "companies" and "intent".

Question:
{question}
"""

    try:
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        response = client.chat.completions.create(
            model=os.getenv("QUERY_MODEL", "gpt-4.1-mini"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        parsed = parse_json_response(response.choices[0].message.content or "")
        intent = parsed.get("intent", fallback["intent"])
        if intent not in VALID_INTENTS:
            intent = fallback["intent"]
        companies = parsed.get("companies") or fallback["companies"]
        return {"companies": companies, "intent": intent}
    except Exception:
        return fallback
