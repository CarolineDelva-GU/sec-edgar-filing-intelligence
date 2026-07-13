"""Evaluate hybrid retrieval/orchestration quality.

Metrics:
- precision@k: share of retrieved evidence items that match expected facets.
- recall: share of expected facets covered by at least one retrieved item.
- latency: wall-clock seconds per query.
- reliability: whether the query completed without exception and returned sources.
- groundedness: citation-label coverage in the generated/evidence-only answer.

This is intentionally deterministic by default. Use --retrieval-mode vector to
exercise semantic retrieval; that requires network access for query embeddings.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
ORCHESTRATION_DIR = ROOT_DIR / "7_orchestration"
if str(ORCHESTRATION_DIR) not in sys.path:
    sys.path.insert(0, str(ORCHESTRATION_DIR))

from answer import generate_hybrid_answer  # noqa: E402
from evidence import Evidence, source_list  # noqa: E402
from orchestrator import known_company_tickers, known_tickers, merge_evidence_for_plan  # noqa: E402
from router import route_question  # noqa: E402
from sample_questions import GOLDEN_QUESTIONS  # noqa: E402
from structured_retriever import retrieve_structured_evidence  # noqa: E402
from unstructured_retriever import retrieve_unstructured_evidence  # noqa: E402


DEFAULT_OUTPUT_DIR = ROOT_DIR / "6_evaluation" / "results"


@dataclass
class CaseResult:
    id: str
    question: str
    success: bool
    error: str
    latency_seconds: float
    sources_returned: int
    precision_at_k: float
    recall: float
    groundedness: float
    expected_facets: dict
    covered_facets: dict
    source_summary: list[dict]


def evidence_text(item: Evidence) -> str:
    return f"{item.title} {item.text} {json.dumps(item.metadata, default=str)}".lower()


def source_matches_expected(item: Evidence, case: dict) -> bool:
    meta = item.metadata
    if case.get("expected_tickers") and meta.get("ticker") not in case["expected_tickers"]:
        return False

    source_type_ok = not case.get("expected_source_types") or item.source_type in case["expected_source_types"]
    category_ok = (
        item.source_type != "structured"
        or not case.get("expected_categories")
        or meta.get("statement_category") in case["expected_categories"]
    )
    section_ok = (
        item.source_type != "unstructured"
        or not case.get("expected_sections")
        or meta.get("section") in case["expected_sections"]
    )
    terms = case.get("expected_terms", [])
    text = evidence_text(item)
    term_ok = not terms or any(term.lower() in text for term in terms)

    return source_type_ok and category_ok and section_ok and term_ok


def coverage_for_case(evidence: list[Evidence], case: dict) -> tuple[float, dict, dict]:
    expected = {
        "tickers": case.get("expected_tickers", []),
        "source_types": case.get("expected_source_types", []),
        "categories": case.get("expected_categories", []),
        "sections": case.get("expected_sections", []),
        "terms": case.get("expected_terms", []),
    }
    covered = {
        "tickers": sorted({item.metadata.get("ticker") for item in evidence if item.metadata.get("ticker")}),
        "source_types": sorted({item.source_type for item in evidence}),
        "categories": sorted({item.metadata.get("statement_category") for item in evidence if item.metadata.get("statement_category")}),
        "sections": sorted({item.metadata.get("section") for item in evidence if item.metadata.get("section")}),
        "terms": [],
    }

    joined_text = "\n".join(evidence_text(item) for item in evidence)
    covered["terms"] = [term for term in expected["terms"] if term.lower() in joined_text]

    checks = []
    for key, values in expected.items():
        if not values:
            continue
        for value in values:
            checks.append(value in covered[key])

    recall = sum(checks) / len(checks) if checks else 1.0
    return round(recall, 4), expected, covered


def citation_groundedness(answer: str, sources: list[dict]) -> float:
    labels = set(re.findall(r"\[E\d+\]", answer))
    valid = {f"[{source['label']}]" for source in sources}
    if not labels:
        return 0.0 if sources else 1.0
    return round(len(labels & valid) / len(labels), 4)


def retrieve_for_case(case: dict, retrieval_mode: str, structured_limit: int, unstructured_limit: int) -> list[Evidence]:
    plan = route_question(
        case["question"],
        known_tickers=known_tickers(),
        company_tickers=known_company_tickers(),
    )
    structured = retrieve_structured_evidence(plan, limit=structured_limit) if plan.use_structured else []

    if plan.use_unstructured:
        prefer_vector = retrieval_mode in {"vector", "auto"}
        unstructured = retrieve_unstructured_evidence(plan, limit=unstructured_limit, prefer_vector=prefer_vector)
    else:
        unstructured = []

    return merge_evidence_for_plan(structured, unstructured, plan, limit=structured_limit + unstructured_limit)


def evaluate_case(case: dict, retrieval_mode: str, use_llm: bool, structured_limit: int, unstructured_limit: int) -> CaseResult:
    start = time.perf_counter()
    try:
        evidence = retrieve_for_case(case, retrieval_mode, structured_limit, unstructured_limit)
        answer = generate_hybrid_answer(case["question"], evidence, use_llm=use_llm)
        sources = source_list(evidence)

        relevant = [item for item in evidence if source_matches_expected(item, case)]
        precision = len(relevant) / len(evidence) if evidence else 0.0
        recall, expected, covered = coverage_for_case(evidence, case)
        groundedness = citation_groundedness(answer, sources)

        return CaseResult(
            id=case["id"],
            question=case["question"],
            success=bool(evidence),
            error="",
            latency_seconds=round(time.perf_counter() - start, 4),
            sources_returned=len(evidence),
            precision_at_k=round(precision, 4),
            recall=recall,
            groundedness=groundedness,
            expected_facets=expected,
            covered_facets=covered,
            source_summary=sources,
        )
    except Exception as exc:
        return CaseResult(
            id=case["id"],
            question=case["question"],
            success=False,
            error=repr(exc),
            latency_seconds=round(time.perf_counter() - start, 4),
            sources_returned=0,
            precision_at_k=0.0,
            recall=0.0,
            groundedness=0.0,
            expected_facets={},
            covered_facets={},
            source_summary=[],
        )


def summarize(results: list[CaseResult]) -> dict:
    count = len(results)
    success_count = sum(result.success for result in results)
    return {
        "cases": count,
        "success_rate": round(success_count / count, 4) if count else 0.0,
        "avg_precision_at_k": round(sum(result.precision_at_k for result in results) / count, 4) if count else 0.0,
        "avg_recall": round(sum(result.recall for result in results) / count, 4) if count else 0.0,
        "avg_groundedness": round(sum(result.groundedness for result in results) / count, 4) if count else 0.0,
        "avg_latency_seconds": round(sum(result.latency_seconds for result in results) / count, 4) if count else 0.0,
        "p95_latency_seconds": sorted(result.latency_seconds for result in results)[int(max(count - 1, 0) * 0.95)] if count else 0.0,
        "failed_cases": [result.id for result in results if not result.success],
    }


def run_evaluation(
    retrieval_mode: str = "lexical",
    use_llm: bool = False,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    structured_limit: int = 10,
    unstructured_limit: int = 8,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    results = [
        evaluate_case(case, retrieval_mode, use_llm, structured_limit, unstructured_limit)
        for case in GOLDEN_QUESTIONS
    ]
    summary = summarize(results)
    payload = {
        "retrieval_mode": retrieval_mode,
        "use_llm": use_llm,
        "summary": summary,
        "results": [asdict(result) for result in results],
    }

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"retrieval_eval_{retrieval_mode}_{timestamp}.json"
    latest_path = output_dir / "latest_retrieval_eval.json"
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    latest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-mode", choices=["lexical", "vector", "auto"], default="lexical")
    parser.add_argument("--use-llm", action="store_true", help="Generate final answers with the answer model")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--structured-limit", type=int, default=10)
    parser.add_argument("--unstructured-limit", type=int, default=8)
    args = parser.parse_args()

    payload = run_evaluation(
        retrieval_mode=args.retrieval_mode,
        use_llm=args.use_llm,
        output_dir=args.output,
        structured_limit=args.structured_limit,
        unstructured_limit=args.unstructured_limit,
    )
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
