"""Hybrid answer generation over normalized evidence."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from evidence import Evidence, format_evidence_for_prompt


load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PROMPT = ROOT_DIR / "4_prompts" / "hybrid_answer_prompt.txt"


def load_prompt(path: Path = DEFAULT_PROMPT) -> str:
    return path.read_text(encoding="utf-8")


def draft_evidence_only_answer(question: str, evidence: list[Evidence]) -> str:
    if not evidence:
        return "I could not find enough structured or unstructured filing evidence to answer this question."

    lines = [
        "## Evidence Summary",
        "",
        "I found the following citation-ready evidence. Generate a final narrative answer with the LLM once the prompt/API step is enabled.",
        "",
    ]
    for idx, item in enumerate(evidence, start=1):
        snippet = item.text.replace("\n", " ")
        if len(snippet) > 350:
            snippet = snippet[:350].rstrip() + "..."
        lines.append(f"- [E{idx}] {item.source_type}: {item.title}. {snippet}")
    return "\n".join(lines)


def generate_hybrid_answer(question: str, evidence: list[Evidence], use_llm: bool = True) -> str:
    context = format_evidence_for_prompt(evidence)

    if not use_llm or not os.getenv("OPENAI_API_KEY"):
        return draft_evidence_only_answer(question, evidence)

    prompt = load_prompt().format(question=question, evidence=context)
    response = OpenAI(api_key=os.getenv("OPENAI_API_KEY")).chat.completions.create(
        model=os.getenv("ANSWER_MODEL", "gpt-4.1"),
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content or ""
