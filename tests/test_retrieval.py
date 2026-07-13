import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from conftest import load_module_from_path


MODULE_PATH = Path(__file__).resolve().parents[1] / "5_retrieval" / "search.py"
spec = importlib.util.spec_from_file_location("retrieval_search", MODULE_PATH)
search = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = search
spec.loader.exec_module(search)
query_understanding = load_module_from_path("retrieval_query_understanding", "5_retrieval/query_understanding.py")


def _artifacts():
    chunks = [
        {
            "id": "a",
            "ticker": "AAPL",
            "company": "Apple Inc.",
            "filing_type": "10-K",
            "filing_date": "2025-10-31",
            "section": "ITEM 7",
            "chunk_id": 0,
            "text": "Apple revenue increased because services revenue grew.",
        },
        {
            "id": "b",
            "ticker": "MSFT",
            "company": "Microsoft Corporation",
            "filing_type": "10-K",
            "filing_date": "2025-07-30",
            "section": "ITEM 1A",
            "chunk_id": 1,
            "text": "Microsoft discusses cybersecurity and regulatory risk factors.",
        },
    ]
    return search.RetrievalArtifacts(
        chunks=chunks,
        embeddings=np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32"),
        index=None,
        company_lookup={"Apple Inc.": ["a"], "Microsoft Corporation": ["b"]},
        ticker_lookup={"AAPL": ["a"], "MSFT": ["b"]},
        chunk_id_to_index={"a": 0, "b": 1},
    )


def test_match_requested_entities_accepts_ticker_and_company():
    artifacts = _artifacts()

    matches = search.match_requested_entities(
        ["AAPL", "Microsoft"],
        artifacts.company_lookup,
        artifacts.ticker_lookup,
    )

    assert matches[0][0] == "AAPL"
    assert matches[1][0] == "Microsoft Corporation"


def test_retrieve_chunks_filters_by_stable_chunk_ids(monkeypatch):
    artifacts = _artifacts()
    monkeypatch.setattr(search, "embed_texts", lambda texts: [[1.0, 0.0]])

    results = search.retrieve_chunks(
        "How did Apple revenue perform?",
        companies=["AAPL"],
        intent="financial_performance",
        artifacts=artifacts,
        k=1,
    )

    assert len(results) == 1
    assert results[0]["ticker"] == "AAPL"
    assert results[0]["matched_entity"] == "AAPL"
    assert "retrieval_score" in results[0]


def test_load_artifacts_rejects_stale_embeddings(tmp_path):
    processed = tmp_path / "processed"
    vector = tmp_path / "vector"
    processed.mkdir()
    vector.mkdir()

    (processed / "chunks.json").write_text(json.dumps([{"id": "a", "text": "one"}, {"id": "b", "text": "two"}]))
    (processed / "company_lookup.json").write_text(json.dumps({}))
    (processed / "ticker_lookup.json").write_text(json.dumps({}))
    np.save(vector / "embeddings.npy", np.array([[1.0, 0.0]], dtype="float32"))

    try:
        search.load_artifacts(processed_dir=processed, vector_dir=vector)
    except ValueError as exc:
        assert "Vector store is stale" in str(exc)
    else:
        raise AssertionError("Expected stale vector store validation to fail")


def test_heuristic_companies_resolves_pharmaceutical_peer_group(tmp_path):
    lookup = tmp_path / "ticker_lookup.json"
    lookup.write_text(json.dumps({"JNJ": [], "PFE": [], "LLY": [], "MRK": [], "ABBV": [], "AAPL": []}))

    companies = query_understanding.heuristic_companies(
        "What regulatory risks do the major pharmaceutical companies face?",
        ticker_lookup_path=lookup,
    )

    assert companies == ["JNJ", "PFE", "LLY", "MRK", "ABBV"]


def test_heuristic_companies_resolves_common_company_aliases(tmp_path):
    lookup = tmp_path / "ticker_lookup.json"
    lookup.write_text(json.dumps({"DIS": [], "BA": [], "AMZN": []}))

    assert query_understanding.heuristic_companies("Disney revenue mix", ticker_lookup_path=lookup) == ["DIS"]
    assert query_understanding.heuristic_companies("Boeing liquidity risks", ticker_lookup_path=lookup) == ["BA"]
    assert query_understanding.heuristic_companies("Amazon segment disclosures", ticker_lookup_path=lookup) == ["AMZN"]
