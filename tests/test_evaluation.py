from conftest import load_module_from_path


retrieval_eval = load_module_from_path("retrieval_eval_test_module", "6_evaluation/retrieval_eval.py")
Evidence = retrieval_eval.Evidence
CaseResult = retrieval_eval.CaseResult


def test_coverage_for_case_tracks_expected_facets():
    evidence = [
        Evidence(
            id="fact-1",
            source_type="structured",
            citation="AAPL 10-K table",
            title="Revenue table",
            text="Revenue was 100",
            metadata={"ticker": "AAPL", "statement_category": "revenue_detail"},
        ),
        Evidence(
            id="chunk-1",
            source_type="unstructured",
            citation="AAPL 10-K Item 7",
            title="Management discussion",
            text="Management said services growth was a driver.",
            metadata={"ticker": "AAPL", "section": "ITEM 7"},
        ),
    ]
    case = {
        "expected_tickers": ["AAPL"],
        "expected_source_types": ["structured", "unstructured"],
        "expected_categories": ["revenue_detail"],
        "expected_sections": ["ITEM 7"],
        "expected_terms": ["services growth"],
    }

    recall, expected, covered = retrieval_eval.coverage_for_case(evidence, case)

    assert recall == 1.0
    assert expected["tickers"] == ["AAPL"]
    assert covered["source_types"] == ["structured", "unstructured"]


def test_source_matching_and_groundedness_are_strict_enough():
    case = {
        "expected_tickers": ["AAPL"],
        "expected_source_types": ["structured"],
        "expected_categories": ["revenue_detail"],
        "expected_terms": ["revenue"],
    }
    matching = Evidence(
        id="fact-1",
        source_type="structured",
        citation="AAPL 10-K table",
        title="Revenue table",
        text="Revenue was 100",
        metadata={"ticker": "AAPL", "statement_category": "revenue_detail"},
    )
    wrong_ticker = Evidence(
        id="fact-2",
        source_type="structured",
        citation="MSFT 10-K table",
        title="Revenue table",
        text="Revenue was 50",
        metadata={"ticker": "MSFT", "statement_category": "revenue_detail"},
    )
    sources = [{"label": "E1"}, {"label": "E2"}]

    assert retrieval_eval.source_matches_expected(matching, case)
    assert not retrieval_eval.source_matches_expected(wrong_ticker, case)
    assert retrieval_eval.citation_groundedness("Answer cites [E1] and [E3].", sources) == 0.5


def test_summarize_reports_success_rates_and_failures():
    results = [
        CaseResult("case-1", "Q1", True, "", 0.1, 3, 1.0, 1.0, 1.0, {}, {}, []),
        CaseResult("case-2", "Q2", False, "error", 0.3, 0, 0.0, 0.0, 0.0, {}, {}, []),
    ]

    summary = retrieval_eval.summarize(results)

    assert summary["cases"] == 2
    assert summary["success_rate"] == 0.5
    assert summary["avg_latency_seconds"] == 0.2
    assert summary["failed_cases"] == ["case-2"]
