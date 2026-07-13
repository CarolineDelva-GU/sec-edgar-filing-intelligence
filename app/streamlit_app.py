"""SEC Filing Intelligence Streamlit interface."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parent.parent
ORCHESTRATION_DIR = ROOT_DIR / "7_orchestration"

if str(ORCHESTRATION_DIR) not in sys.path:
    sys.path.insert(0, str(ORCHESTRATION_DIR))

from orchestrator import answer_question  # noqa: E402


load_dotenv(ROOT_DIR / ".env")

st.set_page_config(
    page_title="SEC Filing Intelligence",
    page_icon="📊",
    layout="wide",
)


def render_sources(sources: list[dict]) -> None:
    if not sources:
        st.warning("No sources returned.")
        return

    source_rows = []
    for source in sources:
        metadata = source.get("metadata", {})
        source_rows.append(
            {
                "label": source.get("label"),
                "type": source.get("source_type"),
                "ticker": metadata.get("ticker"),
                "filing_date": metadata.get("filing_date"),
                "section/category": metadata.get("section") or metadata.get("statement_category"),
                "title": source.get("title"),
                "score": source.get("score"),
                "citation": source.get("citation"),
            }
        )

    st.dataframe(pd.DataFrame(source_rows), use_container_width=True, hide_index=True)

    with st.expander("Evidence details", expanded=False):
        for source in sources:
            metadata = source.get("metadata", {})
            st.markdown(f"#### [{source.get('label')}] {source.get('source_type')} — {source.get('title')}")
            st.caption(source.get("citation"))

            if source.get("source_type") == "structured":
                st.json(
                    {
                        "ticker": metadata.get("ticker"),
                        "category": metadata.get("statement_category"),
                        "row_label": metadata.get("row_label"),
                        "period": metadata.get("period"),
                        "value": metadata.get("value"),
                        "source_csv": metadata.get("source_csv"),
                        "source_file": metadata.get("source_file"),
                    }
                )
            else:
                text = metadata.get("text", "")
                st.write(text[:2500] + ("..." if len(text) > 2500 else ""))


def run_question(question: str, use_llm: bool, structured_limit: int, unstructured_limit: int) -> dict:
    start = time.perf_counter()
    result = answer_question(
        question,
        use_llm=use_llm,
        structured_limit=structured_limit,
        unstructured_limit=unstructured_limit,
    )
    result["latency_seconds"] = round(time.perf_counter() - start, 3)
    return result


def render_question_tab() -> None:
    with st.container(border=True):
        st.subheader("Ask a Question")
        st.caption("Enter an investment research question. The system will route across structured filing tables and narrative disclosures.")

        examples = [
            "What does JPM disclose about commercial banking revenue?",
            "Compare AAPL and MSFT revenue growth and explain the drivers",
            "What regulatory risks do the major pharmaceutical companies face, and how are they addressing them?",
            "How has NVIDIA's revenue and growth outlook changed over the last two years?",
            "What debt or liquidity risks does Boeing disclose?",
        ]

        selected = st.selectbox("Try an example", [""] + examples)
        default_question = selected or "What does JPM disclose about commercial banking revenue?"
        question = st.text_area("Question", value=default_question, height=90)

    with st.sidebar:
        st.header("Settings")
        api_present = bool(os.getenv("OPENAI_API_KEY"))
        use_llm = st.toggle("Generate final LLM answer", value=api_present, help="If off, returns an evidence summary with citations.")
        if use_llm and not api_present:
            st.warning("OPENAI_API_KEY is not set. The app will return an evidence summary.")
        structured_limit = st.slider("Structured evidence limit", 2, 20, 10)
        unstructured_limit = st.slider("Unstructured evidence limit", 2, 20, 8)

        st.divider()
        st.caption("Hybrid retrieval over structured tables and narrative filing sections.")

    with st.container(border=True):
        if st.button("Run hybrid query", type="primary", use_container_width=True):
            if not question.strip():
                st.warning("Enter a question first.")
                return

            with st.spinner("Retrieving structured facts, narrative chunks, and citations..."):
                try:
                    result = run_question(question, use_llm=use_llm, structured_limit=structured_limit, unstructured_limit=unstructured_limit)
                except Exception as exc:
                    st.error(f"Query failed: {exc}")
                    return

            st.session_state["last_result"] = result

    result = st.session_state.get("last_result")
    if not result:
        return

    with st.container(border=True):
        st.subheader("Results")
        st.caption(f"Latency: {result.get('latency_seconds')}s")

        plan = result.get("plan", {})
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Companies", ", ".join(plan.get("companies", [])) or "None")
        p2.metric("Intent", plan.get("intent", ""))
        p3.metric("Structured", str(plan.get("use_structured")))
        p4.metric("Unstructured", str(plan.get("use_unstructured")))

        st.markdown("### Answer")
        st.markdown(result.get("answer", ""))

        st.markdown("### Sources")
        render_sources(result.get("sources", []))

        with st.expander("Raw result JSON"):
            st.json(result)


def main() -> None:
    st.title("SEC Filing Intelligence")
    st.caption("Hybrid RAG over financial tables and filing narrative for evidence-based investment research.")

    render_question_tab()


if __name__ == "__main__":
    main()
