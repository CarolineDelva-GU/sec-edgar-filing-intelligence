"""Build the unstructured SEC filing corpus used by retrieval.

The repository now uses numbered top-level folders:

    1_data/raw/edgar_corpus                  input filing text
    1_data/unstructured/processed            chunk outputs

This script intentionally keeps the unstructured corpus separate from the
structured table extraction outputs under 1_data/structured.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from chunker import chunk_records
from cleaner import clean_text
from parser import parse_filing


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = ROOT_DIR / "1_data" / "raw" / "edgar_corpus"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "1_data" / "unstructured" / "processed"


def stable_id(*parts: str) -> str:
    payload = "|".join(parts).encode("utf-8", errors="ignore")
    return hashlib.sha1(payload).hexdigest()[:16]


def build_chunk_record(doc: dict, chunk: dict, source_path: Path) -> dict:
    chunk_uid = stable_id(source_path.name, str(chunk["chunk_id"]), chunk["text"][:120])
    return {
        "id": chunk_uid,
        "chunk_id": chunk["chunk_id"],
        "company": doc["company"],
        "ticker": doc["ticker"],
        "filing_type": doc["filing_type"],
        "filing_date": doc["filing_date"],
        "report_period": doc["report_period"],
        "quarter": doc["quarter"],
        "cik": doc["cik"],
        "section": chunk["section"],
        "source_file": source_path.name,
        "source_path": str(source_path),
        "char_start": chunk["char_start"],
        "char_end": chunk["char_end"],
        "text": chunk["text"],
    }


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_corpus(
    input_dir: Path = DEFAULT_INPUT_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    chunk_size: int = 1600,
    chunk_overlap: int = 250,
    limit: int | None = None,
) -> dict:
    start = perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    filing_files = sorted(input_dir.glob("*.txt"))
    if limit is not None:
        filing_files = filing_files[:limit]

    all_chunks: list[dict] = []
    company_lookup: dict[str, list[str]] = defaultdict(list)
    ticker_lookup: dict[str, list[str]] = defaultdict(list)
    filing_manifest: list[dict] = []
    errors: list[dict] = []

    for index, file_path in enumerate(filing_files, start=1):
        try:
            doc = parse_filing(str(file_path))
            raw_text = doc["text"]
            cleaned = clean_text(raw_text)
            chunks = chunk_records(cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

            filing_chunk_ids = []
            for chunk in chunks:
                record = build_chunk_record(doc, chunk, file_path)
                all_chunks.append(record)
                filing_chunk_ids.append(record["id"])

                if doc["company"]:
                    company_lookup[doc["company"]].append(record["id"])
                if doc["ticker"]:
                    ticker_lookup[doc["ticker"]].append(record["id"])

            filing_manifest.append(
                {
                    "source_file": file_path.name,
                    "company": doc["company"],
                    "ticker": doc["ticker"],
                    "filing_type": doc["filing_type"],
                    "filing_date": doc["filing_date"],
                    "report_period": doc["report_period"],
                    "raw_characters": len(raw_text),
                    "cleaned_characters": len(cleaned),
                    "chunks": len(chunks),
                    "chunk_ids": filing_chunk_ids,
                }
            )

            if index % 50 == 0:
                print(f"Processed {index:,}/{len(filing_files):,} filings | {len(all_chunks):,} chunks")

        except Exception as exc:
            errors.append({"source_file": file_path.name, "error": repr(exc)})

    chunks_path = output_dir / "chunks.json"
    company_lookup_path = output_dir / "company_lookup.json"
    ticker_lookup_path = output_dir / "ticker_lookup.json"
    manifest_path = output_dir / "filing_manifest.json"
    summary_path = output_dir / "summary.json"

    write_json(chunks_path, all_chunks)
    write_json(company_lookup_path, dict(sorted(company_lookup.items())))
    write_json(ticker_lookup_path, dict(sorted(ticker_lookup.items())))
    write_json(manifest_path, filing_manifest)

    summary = {
        "input_directory": str(input_dir),
        "output_directory": str(output_dir),
        "filings_found": len(filing_files),
        "filings_succeeded": len(filing_manifest),
        "filings_failed": len(errors),
        "chunks_created": len(all_chunks),
        "companies": len(company_lookup),
        "tickers": len(ticker_lookup),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "chunks_by_filing_type": dict(Counter(chunk["filing_type"] for chunk in all_chunks)),
        "chunks_by_section": dict(Counter(chunk["section"] or "unknown" for chunk in all_chunks).most_common(25)),
        "outputs": {
            "chunks": str(chunks_path),
            "company_lookup": str(company_lookup_path),
            "ticker_lookup": str(ticker_lookup_path),
            "filing_manifest": str(manifest_path),
        },
        "errors": errors,
        "elapsed_seconds": round(perf_counter() - start, 2),
    }
    write_json(summary_path, summary)

    print(
        f"Unstructured ingestion complete: {len(filing_manifest):,} filings, "
        f"{len(all_chunks):,} chunks, {len(errors)} errors"
    )
    print(f"Output: {output_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--chunk-size", type=int, default=1600)
    parser.add_argument("--chunk-overlap", type=int, default=250)
    parser.add_argument("--limit", type=int, default=None, help="Optional filing limit for quick tests")
    args = parser.parse_args()

    build_corpus(
        input_dir=args.input,
        output_dir=args.output,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
