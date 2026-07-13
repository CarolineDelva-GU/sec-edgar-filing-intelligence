from retrieval.embeddings import embed_texts
import numpy as np
import json
from pathlib import Path

import re

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "1_data" / "unstructured" / "processed"
VECTOR_DIR = ROOT_DIR / "1_data" / "vector_store"

INTENT_KEYWORDS = {
    "risk_analysis": [
        "risk",
        "risk factors",
        "cybersecurity",
        "litigation",
        "regulatory"
    ],
    "trend_analysis": [
        "growth",
        "revenue",
        "outlook",
        "guidance"
    ],
    "financial_performance": [
        "revenue",
        "operating income",
        "cash flow",
        "earnings"
    ]
}

def rank_company_chunks(
    query_embedding,
    chunk_ids,
    chunks,
    embeddings,
    intent,
    k=3
):
    scores = []

    query_embedding = np.array(
        query_embedding,
        dtype="float32"
    )

    chunk_by_id = {
        chunk.get("id", idx): (idx, chunk)
        for idx, chunk in enumerate(chunks)
    }

    for chunk_id in chunk_ids:
        if chunk_id in chunk_by_id:
            numeric_idx, chunk = chunk_by_id[chunk_id]
        else:
            numeric_idx = int(chunk_id)
            chunk = chunks[numeric_idx]

        chunk_embedding = embeddings[numeric_idx]

        score = np.dot(
            query_embedding,
            chunk_embedding
        )

        for keyword in INTENT_KEYWORDS.get(
            intent,
            []
        ):
            if keyword.lower() in chunk["text"].lower():
                score += 0.25

        scores.append(
            (score, numeric_idx)
        )

    scores.sort(
        reverse=True
    )

    top_ids = [
        chunk_id
        for _, chunk_id in scores[:k]
    ]

    return [
        chunks[idx]
        for idx in top_ids
    ]

def normalize_company_name(name):

    name = name.lower()

    suffixes = [
        " inc",
        " corporation",
        " company",
        " corp",
        "& co",
        " co",
        " ltd"
    ]

    for suffix in suffixes:
        name = name.replace(suffix, "")

    name = re.sub(
        r"[^a-z0-9\s]",
        "",
        name
    )

    return name.strip()


def extract_companies(
    query,
    company_lookup
):

    query = query.lower()

    matches = []

    for company in company_lookup.keys():

        normalized_company = (
            normalize_company_name(company)
        )

        if normalized_company in query:
            matches.append(company)

    return matches
def retrieve_chunks(
    query,
    companies,
    intent,
    index,
    chunks,
    k=3
):
    query_embedding = embed_texts(
        [query]
    )[0]

    embeddings = np.load(
        VECTOR_DIR / "embeddings.npy"
    )

    with open(
        PROCESSED_DIR / "company_lookup.json",
        "r"
    ) as f:
        company_lookup = json.load(f)

    print("\nQuery Companies:\n")
    print(companies)

    results = []

    for company_name in companies:

        matching_company = None

        for company in company_lookup.keys():

            normalized = normalize_company_name(
                company
            )

            if company_name.lower() in normalized:
                matching_company = company
                break

        if not matching_company:
            continue

        chunk_ids = company_lookup[
            matching_company
        ]

        company_chunks = rank_company_chunks(
            query_embedding=query_embedding,
            chunk_ids=chunk_ids,
            chunks=chunks,
            embeddings=embeddings,
            intent=intent,
            k=k
        )

        results.extend(
            company_chunks
        )

    print("\nRetrieved Companies:\n")

    for chunk in results:
        print(chunk["company"])

    return results
