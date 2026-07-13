"""Shared evidence format for structured + unstructured retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Evidence:
    id: str
    source_type: str
    citation: str
    title: str
    text: str
    score: float = 0.0
    metadata: dict = field(default_factory=dict)


def format_evidence_for_prompt(evidence: list[Evidence], max_chars: int = 24000) -> str:
    blocks = []
    total = 0

    for idx, item in enumerate(evidence, start=1):
        label = f"E{idx}"
        block = (
            f"[{label}] {item.source_type.upper()} | {item.citation}\n"
            f"Title: {item.title}\n"
            f"Score: {item.score:.4f}\n"
            f"{item.text}\n"
        )
        if total + len(block) > max_chars:
            break
        blocks.append(block)
        total += len(block)

    return "\n---\n".join(blocks)


def source_list(evidence: list[Evidence]) -> list[dict]:
    return [
        {
            "label": f"E{idx}",
            "id": item.id,
            "source_type": item.source_type,
            "citation": item.citation,
            "title": item.title,
            "score": item.score,
            "metadata": item.metadata,
        }
        for idx, item in enumerate(evidence, start=1)
    ]
