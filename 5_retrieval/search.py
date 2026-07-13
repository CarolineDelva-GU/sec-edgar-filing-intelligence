"""Search helpers for SEC filing chunks."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import faiss
import numpy as np


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from embeddings import embed_texts  # noqa: E402
from build_index import normalize_vectors  # noqa: E402


ROOT_DIR = CURRENT_DIR.parent
PROCESSED_DIR = ROOT_DIR / "1_data" / "unstructured" / "processed"
VECTOR_DIR = ROOT_DIR / "1_data" / "vector_store"


INTENT_KEYWORDS = {
    "risk_analysis": ["risk", "risk factors", "cybersecurity", "litigation", "regulatory", "material adverse"],
    "trend_analysis": ["growth", "decline", "increase", "decrease", "outlook", "guidance", "trend"],
    "financial_performance": ["revenue", "operating income", "cash flow", "earnings", "margin", "sales"],
    "comparison": ["compared", "versus", "relative", "higher", "lower", "increase", "decrease"],
}


@dataclass
class RetrievalArtifacts:
    chunks: list[dict]
    embeddings: np.ndarray
    index: faiss.Index | None
    company_lookup: dict[str, list[str]]
    ticker_lookup: dict[str, list[str]]
    chunk_id_to_index: dict[str, int]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_artifacts(
    processed_dir: Path = PROCESSED_DIR,
    vector_dir: Path = VECTOR_DIR,
    require_index: bool = False,
) -> RetrievalArtifacts:
    chunks = load_json(processed_dir / "chunks.json")
    company_lookup = load_json(processed_dir / "company_lookup.json")
    ticker_lookup = load_json(processed_dir / "ticker_lookup.json")

    embeddings_file = vector_dir / "embeddings.npy"
    index_file = vector_dir / "index.faiss"

    if not embeddings_file.exists():
        raise FileNotFoundError(f"Missing embeddings file: {embeddings_file}. Run 5_retrieval/build_index.py first.")

    embeddings = np.load(embeddings_file)
    if len(embeddings) != len(chunks):
        raise ValueError(
            f"Vector store is stale: {embeddings_file} has {len(embeddings):,} vectors "
            f"but {processed_dir / 'chunks.json'} has {len(chunks):,} chunks. "
            "Rebuild with: python 5_retrieval/build_index.py"
        )

    index = faiss.read_index(str(index_file)) if index_file.exists() else None
    if require_index and index is None:
        raise FileNotFoundError(f"Missing FAISS index: {index_file}. Run 5_retrieval/build_index.py first.")
    if index is not None and index.ntotal != len(chunks):
        raise ValueError(
            f"FAISS index is stale: {index_file} has {index.ntotal:,} vectors "
            f"but chunks.json has {len(chunks):,} chunks. Rebuild with: python 5_retrieval/build_index.py"
        )
    if index is not None and type(index).__name__ != "IndexFlatIP":
        raise ValueError(
            f"FAISS index uses {type(index).__name__}; expected IndexFlatIP cosine index. "
            "Rebuild with: python 5_retrieval/build_index.py"
        )

    return RetrievalArtifacts(
        chunks=chunks,
        embeddings=embeddings,
        index=index,
        company_lookup=company_lookup,
        ticker_lookup=ticker_lookup,
        chunk_id_to_index={chunk.get("id", str(idx)): idx for idx, chunk in enumerate(chunks)},
    )


def normalize_company_name(name: str) -> str:
    name = name.lower()
    suffixes = [
        " incorporated",
        " corporation",
        " company",
        " holdings",
        " inc",
        " corp",
        "& co",
        " co",
        " ltd",
        " plc",
    ]
    for suffix in suffixes:
        name = name.replace(suffix, "")
    return re.sub(r"[^a-z0-9\s]", "", name).strip()


def extract_companies(query: str, company_lookup: dict[str, list[str]]) -> list[str]:
    normalized_query = normalize_company_name(query)
    matches = []
    for company in company_lookup:
        normalized_company = normalize_company_name(company)
        if normalized_company and normalized_company in normalized_query:
            matches.append(company)
    return matches


def match_requested_entities(
    requested: Iterable[str],
    company_lookup: dict[str, list[str]],
    ticker_lookup: dict[str, list[str]],
) -> list[tuple[str, list[str]]]:
    matches: list[tuple[str, list[str]]] = []
    company_by_normalized = {
        normalize_company_name(company): company
        for company in company_lookup
    }

    for raw in requested:
        value = raw.strip()
        if not value:
            continue

        ticker = value.upper()
        if ticker in ticker_lookup:
            matches.append((ticker, ticker_lookup[ticker]))
            continue

        normalized = normalize_company_name(value)
        exact_company = company_by_normalized.get(normalized)
        if exact_company:
            matches.append((exact_company, company_lookup[exact_company]))
            continue

        for normalized_company, company in company_by_normalized.items():
            if normalized and (normalized in normalized_company or normalized_company in normalized):
                matches.append((company, company_lookup[company]))
                break

    seen = set()
    unique = []
    for label, ids in matches:
        if label not in seen:
            unique.append((label, ids))
            seen.add(label)
    return unique


def keyword_bonus(chunk: dict, query: str, intent: str) -> float:
    text = f"{chunk.get('section', '')} {chunk.get('text', '')}".lower()
    query_terms = [term for term in re.findall(r"[a-zA-Z][a-zA-Z0-9-]{3,}", query.lower())[:12]]
    bonus = sum(0.03 for term in query_terms if term in text)
    bonus += sum(0.08 for keyword in INTENT_KEYWORDS.get(intent, []) if keyword in text)
    return min(bonus, 0.45)


def score_indices(
    query_embedding: np.ndarray,
    indices: Iterable[int],
    artifacts: RetrievalArtifacts,
    query: str,
    intent: str,
    k: int,
) -> list[dict]:
    scored = []
    for idx in indices:
        if idx < 0 or idx >= len(artifacts.chunks):
            continue
        score = float(np.dot(query_embedding, artifacts.embeddings[idx]))
        score += keyword_bonus(artifacts.chunks[idx], query=query, intent=intent)
        scored.append((score, idx))

    scored.sort(reverse=True)
    results = []
    for score, idx in scored[:k]:
        chunk = dict(artifacts.chunks[idx])
        chunk["retrieval_score"] = round(score, 4)
        results.append(chunk)
    return results


def retrieve_chunks(
    query: str,
    companies: list[str] | None = None,
    intent: str = "general_research",
    artifacts: RetrievalArtifacts | None = None,
    index=None,
    chunks: list[dict] | None = None,
    k: int = 5,
) -> list[dict]:
    artifacts = artifacts or load_artifacts(require_index=False)

    # Backward compatibility for older callers that pass index/chunks directly.
    if chunks is not None:
        artifacts.chunks = chunks
    if index is not None:
        artifacts.index = index

    query_embedding = normalize_vectors(np.array(embed_texts([query]), dtype="float32"))[0]

    requested = companies or extract_companies(query, artifacts.company_lookup)
    entity_matches = match_requested_entities(requested, artifacts.company_lookup, artifacts.ticker_lookup)

    if entity_matches:
        results = []
        per_entity_k = max(k, 1)
        for label, chunk_ids in entity_matches:
            indices = [artifacts.chunk_id_to_index[chunk_id] for chunk_id in chunk_ids if chunk_id in artifacts.chunk_id_to_index]
            for chunk in score_indices(query_embedding, indices, artifacts, query=query, intent=intent, k=per_entity_k):
                chunk["matched_entity"] = label
                results.append(chunk)
        results.sort(key=lambda chunk: chunk["retrieval_score"], reverse=True)
        return results[: max(k, len(entity_matches) * per_entity_k)]

    if artifacts.index is None:
        return score_indices(
            query_embedding,
            range(len(artifacts.chunks)),
            artifacts,
            query=query,
            intent=intent,
            k=k,
        )

    distances, indices = artifacts.index.search(query_embedding.reshape(1, -1), k)
    results = []
    for score, idx in zip(distances[0], indices[0]):
        if idx < 0:
            continue
        chunk = dict(artifacts.chunks[int(idx)])
        chunk["retrieval_score"] = round(float(score) + keyword_bonus(chunk, query, intent), 4)
        results.append(chunk)
    results.sort(key=lambda chunk: chunk["retrieval_score"], reverse=True)
    return results[:k]
