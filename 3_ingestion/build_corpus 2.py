import json
from pathlib import Path

from ingestion.parser import parse_filing
from ingestion.cleaner import clean_text
from ingestion.chunker import chunk_text


ROOT_DIR = Path(__file__).resolve().parent.parent

FILINGS_DIR = ROOT_DIR / "data" / "filings" / "edgar_corpus"

OUTPUT_FILE = (
    ROOT_DIR
    / "data"
    / "processed"
    / "chunks.json"
)

LOOKUP_FILE = (
    ROOT_DIR
    / "data"
    / "processed"
    / "company_lookup.json"
)


def build_corpus():

    all_chunks = []
    company_lookup = {}

    filing_files = FILINGS_DIR.glob("*.txt")

    for file_path in filing_files:

        try:

            doc = parse_filing(str(file_path))

            cleaned = clean_text(
                doc["text"]
            )

            chunks = chunk_text(
                cleaned
            )

            for idx, chunk in enumerate(chunks):

                global_chunk_id = len(
                    all_chunks
                )

                chunk_data = {
                    "company": doc["company"],
                    "ticker": doc["ticker"],
                    "filing_type": doc["filing_type"],
                    "filing_date": doc["filing_date"],
                    "chunk_id": idx,
                    "source_file": file_path.name,
                    "text": chunk,
                }

                all_chunks.append(
                    chunk_data
                )

                company_lookup.setdefault(
                    doc["company"],
                    []
                ).append(
                    global_chunk_id
                )

        except Exception as e:

            print(
                f"Failed: {file_path.name} - {e}"
            )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w"
    ) as f:

        json.dump(
            all_chunks,
            f
        )

    with open(
        LOOKUP_FILE,
        "w"
    ) as f:

        json.dump(
            company_lookup,
            f
        )

    print(
        f"Saved {len(all_chunks)} chunks"
    )

    print(
        f"Saved {len(company_lookup)} companies"
    )


if __name__ == "__main__":
    build_corpus()