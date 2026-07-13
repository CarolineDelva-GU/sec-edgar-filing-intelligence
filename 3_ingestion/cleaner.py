"""Normalize filing narrative text while preserving section boundaries."""

from __future__ import annotations

import re


PAGE_FURNITURE_RE = re.compile(
    r"^\s*(?:table of contents|\d+\s*\|\s*(?:form\s+)?10-[kq].*|\w[\w .,&-]{1,80}\s*\|\s*(?:form\s+)?10-[kq]\s*\|\s*\d+)\s*$",
    re.I,
)
SEC_ITEM_RE = re.compile(r"\b(PART\s+[IVX]+|ITEM\s+\d+[A-Z]?)\.?\s+", re.I)


def normalize_section_breaks(text: str) -> str:
    """Put common SEC section markers on their own line for cleaner chunking."""
    return SEC_ITEM_RE.sub(lambda match: f"\n\n{match.group(1).upper()} ", text)


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")

    # Remove URLs but leave surrounding prose intact.
    text = re.sub(r"https?://\S+", " ", text)

    text = normalize_section_breaks(text)

    cleaned_lines = []
    for raw_line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            cleaned_lines.append("")
            continue
        if PAGE_FURNITURE_RE.match(line):
            continue
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
