import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ORCH_DIR = ROOT / "7_orchestration"
if str(ORCH_DIR) not in sys.path:
    sys.path.insert(0, str(ORCH_DIR))


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, ORCH_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


router = load_module("router")
orchestrator = load_module("orchestrator")
structured_retriever = load_module("structured_retriever")
unstructured_retriever = load_module("unstructured_retriever")


def test_router_chooses_hybrid_for_numeric_explanation():
    plan = router.route_question("Compare AAPL and MSFT revenue growth and explain the drivers", {"AAPL", "MSFT"})

    assert plan.companies == ["AAPL", "MSFT"]
    assert plan.intent == "comparison"
    assert plan.use_structured
    assert plan.use_unstructured


def test_router_resolves_company_name_to_ticker():
    plan = router.route_question(
        "How has NVIDIA's revenue and growth outlook changed over the last two years?",
        known_tickers={"NVDA"},
        company_tickers={"NVIDIA Corporation": "NVDA"},
    )

    assert plan.companies == ["NVDA"]
    assert plan.intent == "trend_analysis"
    assert plan.use_structured
    assert plan.use_unstructured


def test_router_resolves_pharmaceutical_peer_group():
    plan = router.route_question(
        "What regulatory risks do the major pharmaceutical companies face, and how are they addressing them?",
        known_tickers={"JNJ", "PFE", "LLY", "MRK", "ABBV", "AAPL"},
    )

    assert plan.companies == ["JNJ", "PFE", "LLY", "MRK", "ABBV"]
    assert plan.intent == "risk_analysis"
    assert not plan.use_structured
    assert plan.use_unstructured


def test_router_keeps_risk_comparisons_narrative_only():
    plan = router.route_question(
        "What are the primary risk factors facing Apple, Tesla, and JPMorgan, and how do they compare?",
        known_tickers={"AAPL", "TSLA", "JPM"},
        company_tickers={
            "Apple Inc.": "AAPL",
            "Tesla Inc": "TSLA",
            "JPMorgan Chase & Co": "JPM",
        },
    )

    assert set(plan.companies) == {"AAPL", "TSLA", "JPM"}
    assert plan.intent == "risk_analysis"
    assert not plan.use_structured
    assert plan.use_unstructured


def test_router_resolves_short_names_for_demo_companies():
    company_tickers = {
        "The Walt Disney Company": "DIS",
        "The Boeing Company": "BA",
        "Amazon.com Inc": "AMZN",
    }

    disney = router.route_question(
        "How has Disney's revenue mix changed across its major businesses?",
        known_tickers={"DIS", "BA", "AMZN"},
        company_tickers=company_tickers,
    )
    boeing = router.route_question(
        "What debt or liquidity risks does Boeing disclose?",
        known_tickers={"DIS", "BA", "AMZN"},
        company_tickers=company_tickers,
    )

    assert disney.companies == ["DIS"]
    assert disney.intent == "trend_analysis"
    assert disney.use_structured
    assert disney.use_unstructured
    assert boeing.companies == ["BA"]


def test_structured_retriever_returns_citation_ready_evidence():
    plan = router.route_question("AAPL revenue", {"AAPL"})

    evidence = structured_retriever.retrieve_structured_evidence(plan, limit=3)

    assert evidence
    assert evidence[0].source_type == "structured"
    assert "AAPL" in evidence[0].citation
    assert "value=" in evidence[0].text


def test_orchestrator_no_llm_returns_sources():
    result = orchestrator.answer_question("What does AAPL say about revenue?", use_llm=False, structured_limit=2, unstructured_limit=2)

    assert result["sources"]
    assert "Evidence Summary" in result["answer"]
    assert result["plan"]["companies"] == ["AAPL"]


def test_orchestrator_resolves_nvidia_and_filters_sources():
    result = orchestrator.answer_question(
        "How has NVIDIA's revenue and growth outlook changed over the last two years?",
        use_llm=False,
        structured_limit=4,
        unstructured_limit=4,
    )

    assert result["plan"]["companies"] == ["NVDA"]
    assert result["sources"]
    assert {source["metadata"].get("ticker") for source in result["sources"]} == {"NVDA"}


def test_unstructured_evidence_repairs_letter_spaced_units():
    text = "Revenue was 26.0 b i l l i o n , u p 262 % from a year ago."

    cleaned = unstructured_retriever.repair_extracted_text(text)

    assert "26.0 billion" in cleaned
    assert "up 262%" in cleaned
    assert "b i l l i o n" not in cleaned


def test_unstructured_balancer_preserves_peer_group_coverage():
    chunks = [
        {"id": "jnj-1", "ticker": "JNJ", "retrieval_score": 10.0},
        {"id": "jnj-2", "ticker": "JNJ", "retrieval_score": 9.0},
        {"id": "jnj-3", "ticker": "JNJ", "retrieval_score": 8.0},
        {"id": "pfe-1", "ticker": "PFE", "retrieval_score": 4.0},
        {"id": "lly-1", "ticker": "LLY", "retrieval_score": 3.0},
        {"id": "mrk-1", "ticker": "MRK", "retrieval_score": 2.0},
        {"id": "abbv-1", "ticker": "ABBV", "retrieval_score": 1.0},
    ]

    balanced = unstructured_retriever.balance_chunks_by_company(
        chunks,
        ["JNJ", "PFE", "LLY", "MRK", "ABBV"],
        limit=5,
    )

    assert {chunk["ticker"] for chunk in balanced} == {"JNJ", "PFE", "LLY", "MRK", "ABBV"}


def test_risk_analysis_bonus_prioritizes_regulatory_specific_language():
    strong = (
        "The company faces FDA regulatory compliance obligations, cGMP manufacturing "
        "requirements, pricing investigations, penalties, enforcement actions, and product recalls."
    ).lower()
    weak = "The company faces general business risks and uncertainty.".lower()

    assert unstructured_retriever.risk_analysis_bonus(strong) > unstructured_retriever.risk_analysis_bonus(weak)
