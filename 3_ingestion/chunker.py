"""Chunk SEC filing text for retrieval."""

from __future__ import annotations

import re

from langchain_text_splitters import RecursiveCharacterTextSplitter


SECTION_RE = re.compile(r"\b(?:PART\s+[IVX]+|ITEM\s+\d+[A-Z]?)\b", re.I)


def infer_section(text: str) -> str:
    match = SECTION_RE.search(text[:600])
    return match.group(0).upper() if match else ""


def section_spans(text: str) -> list[tuple[int, str]]:
    return [(match.start(), match.group(0).upper()) for match in SECTION_RE.finditer(text)]


def section_at_offset(spans: list[tuple[int, str]], offset: int, fallback: str = "") -> str:
    section = fallback
    for start, label in spans:
        if start > offset:
            break
        section = label
    return section


def chunk_text(text: str, chunk_size: int = 1600, chunk_overlap: int = 250) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\nITEM ", "\n\nPART ", "\n\n", "\n", ". ", " ", ""],
    )

    return [chunk.strip() for chunk in splitter.split_text(text) if chunk.strip()]


def chunk_records(text: str, chunk_size: int = 1600, chunk_overlap: int = 250) -> list[dict]:
    records = []
    cursor = 0
    spans = section_spans(text)

    for idx, chunk in enumerate(chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)):
        start = text.find(chunk[:80], cursor)
        if start == -1:
            start = cursor
        end = start + len(chunk)
        cursor = max(start + 1, end - chunk_overlap)
        records.append(
            {
                "chunk_id": idx,
                "section": section_at_offset(spans, start, infer_section(chunk)),
                "char_start": start,
                "char_end": end,
                "text": chunk,
            }
        )

    return records
