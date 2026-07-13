"""End-to-end retrieve-then-generate interface."""

from __future__ import annotations

import sys
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from generate import generate_answer  # noqa: E402
from query_understanding import analyze_query  # noqa: E402
from search import RetrievalArtifacts, retrieve_chunks  # noqa: E402


def build_context(retrieved_chunks: list[dict], max_chars: int = 18000) -> str:
    blocks = []
    total = 0

    for chunk in retrieved_chunks:
        source = (
            f"[{chunk.get('ticker', '')} | {chunk.get('company', '')} | "
            f"{chunk.get('filing_type', '')} | {chunk.get('filing_date', '')} | "
            f"{chunk.get('section', 'unknown')} | chunk {chunk.get('chunk_id')}]"
        )
        block = f"SOURCE: {source}\nSCORE: {chunk.get('retrieval_score', '')}\n\n{chunk['text']}\n"
        if total + len(block) > max_chars:
            break
        blocks.append(block)
        total += len(block)

    return "\n--------------------------------------------------\n".join(blocks)


def answer_question(
    question: str,
    artifacts: RetrievalArtifacts | None = None,
    k: int = 6,
) -> dict:
    analysis = analyze_query(question)
    retrieved_chunks = retrieve_chunks(
        query=question,
        companies=analysis.get("companies", []),
        intent=analysis.get("intent", "general_research"),
        artifacts=artifacts,
        k=k,
    )
    context = build_context(retrieved_chunks)
    answer = generate_answer(question=question, context=context)

    return {
        "question": question,
        "analysis": analysis,
        "answer": answer,
        "sources": [
            {
                "ticker": chunk.get("ticker"),
                "company": chunk.get("company"),
                "filing_type": chunk.get("filing_type"),
                "filing_date": chunk.get("filing_date"),
                "section": chunk.get("section"),
                "source_file": chunk.get("source_file"),
                "chunk_id": chunk.get("chunk_id"),
                "score": chunk.get("retrieval_score"),
            }
            for chunk in retrieved_chunks
        ],
    }
