"""Answer generation over retrieved SEC filing context."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PROMPT_FILE = ROOT_DIR / "4_prompts" / "final_prompt.txt"


def load_prompt(prompt_file: Path = DEFAULT_PROMPT_FILE) -> str:
    if prompt_file.exists():
        return prompt_file.read_text(encoding="utf-8")
    return "Answer the question using only the context.\n\nQuestion:\n{question}\n\nContext:\n{context}"


def generate_answer(question: str, context: str, prompt_file: Path = DEFAULT_PROMPT_FILE) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set; cannot generate an answer.")

    formatted_prompt = load_prompt(prompt_file).format(
        question=question,
        context=context,
    )

    response = OpenAI(api_key=api_key).chat.completions.create(
        model=os.getenv("ANSWER_MODEL", "gpt-4.1"),
        messages=[{"role": "user", "content": formatted_prompt}],
        temperature=0,
    )
    return response.choices[0].message.content or ""
