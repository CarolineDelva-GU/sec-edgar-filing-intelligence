"""Run a hybrid SEC filing question over structured + unstructured evidence."""

from __future__ import annotations

import argparse
import json

from orchestrator import answer_question


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--no-llm", action="store_true", help="Return evidence summary without calling the answer model")
    parser.add_argument("--json", action="store_true", help="Print full JSON response")
    args = parser.parse_args()

    result = answer_question(args.question, use_llm=not args.no_llm)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    print(result["answer"])
    print("\nSources:")
    for source in result["sources"]:
        print(f"- [{source['label']}] {source['source_type']}: {source['citation']}")


if __name__ == "__main__":
    main()
