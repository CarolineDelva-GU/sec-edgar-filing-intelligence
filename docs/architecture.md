# SEC Filing Intelligence Architecture

This project is a hybrid SEC filing intelligence system. It combines two complementary evidence layers:

- Structured evidence from extracted filing tables loaded into DuckDB.
- Unstructured evidence from cleaned filing narrative chunks indexed with FAISS/OpenAI embeddings.

The orchestration layer routes each question across one or both layers, normalizes results into citation-ready evidence objects, and generates either an evidence summary or an LLM answer.

## Current pipeline scale

As of the latest generated artifacts:

| Layer | Count |
| --- | ---: |
| Raw filings | 246 |
| Extracted tables | 17,344 |
| Structured facts | 446,720 |
| Unstructured chunks | 64,459 |
| Vector-indexed chunks | 64,459 |
| Golden evaluation cases | 8 |

## End-to-end flow

```mermaid
flowchart LR
    A["Raw EDGAR text filings<br/>1_data/raw/edgar_corpus"] --> B["Structured extraction<br/>2_extraction/extract.py"]
    B --> C["Canonical fact transform<br/>2_extraction/transform.py"]
    C --> D["DuckDB load<br/>2_extraction/load.py"]
    D --> E["Structured database<br/>1_data/structured/sec_tables.duckdb"]

    A --> F["Unstructured ingestion<br/>3_ingestion/build_corpus.py"]
    F --> G["Cleaned chunks + lookups<br/>1_data/unstructured/processed"]
    G --> H["Embedding + FAISS build<br/>5_retrieval/build_index.py"]
    H --> I["Vector store<br/>1_data/vector_store"]

    E --> J["Structured retriever<br/>7_orchestration/structured_retriever.py"]
    I --> K["Unstructured retriever<br/>7_orchestration/unstructured_retriever.py"]
    G --> K

    J --> L["Evidence normalizer<br/>7_orchestration/evidence.py"]
    K --> L
    L --> M["Question orchestration<br/>7_orchestration/orchestrator.py"]
    M --> N["Streamlit app<br/>app/streamlit_app.py"]
    M --> O["Evaluation<br/>6_evaluation/retrieval_eval.py"]
    O --> P["Notebook/report artifacts<br/>8_notebooks"]
```

## Repository layout

| Path | Purpose |
| --- | --- |
| `1_data/raw/edgar_corpus` | Source `.txt` filings. |
| `1_data/structured` | Extracted/transformed structured outputs and DuckDB database. |
| `1_data/unstructured/processed` | Cleaned filing records, chunks, and lookup maps. |
| `1_data/vector_store` | FAISS index, normalized embedding matrix, and index metadata. |
| `2_extraction` | Table extraction, transformation, and DuckDB loading. |
| `3_ingestion` | Narrative parsing, cleaning, chunking, and corpus build. |
| `4_prompts` | Final answer and hybrid answer prompts. |
| `5_retrieval` | Embeddings, vector index build, query understanding, and chunk search. |
| `6_evaluation` | Golden question set and retrieval/orchestration evaluation. |
| `7_orchestration` | Router, structured/unstructured retrievers, evidence format, and answer generation. |
| `8_notebooks` | Exploration notebooks, generated charts, tables, HTML, and Markdown report. |
| `app` | Streamlit interface. |
| `tests` | Unit, smoke, integration, and artifact tests. |

## Structured data architecture

The structured side turns pipe-delimited tables inside filing text into long-form facts.

### `2_extraction/extract.py`

Responsibilities:

- Parse filing metadata from headers.
- Detect pipe-delimited table rows.
- Avoid page footers and collapsed narrative lines.
- Infer table titles from nearby context.
- Classify tables into categories such as `revenue_detail`, `balance_sheet`, `cash_flow`, `segments`, `debt`, `fair_value`, and `income_taxes`.
- Score extraction confidence and record quality flags.
- Write extracted table CSVs and a catalog.

Primary outputs:

- `1_data/structured/extracted_tables/catalog.csv`
- `1_data/structured/extracted_tables/tables/*.csv`
- `1_data/structured/extracted_tables/summary.json`

### `2_extraction/transform.py`

Responsibilities:

- Convert raw extracted table CSVs into canonical long-form financial facts.
- Parse numeric values, including accounting negatives such as `(1,234)`.
- Detect period columns and label columns.
- Preserve source table IDs, source CSV paths, filing dates, categories, and row labels.

Primary outputs:

- `1_data/structured/transformed_tables/facts.parquet`
- `1_data/structured/transformed_tables/tables.parquet`
- `1_data/structured/transformed_tables/table_metadata.parquet`
- `1_data/structured/transformed_tables/summary.json`

### `2_extraction/load.py`

Responsibilities:

- Load transformed parquet files into DuckDB.
- Enrich facts with table metadata.
- Create indexes for common filters.
- Create summary views.

Primary output:

- `1_data/structured/sec_tables.duckdb`

Important DuckDB tables/views:

| Object | Description |
| --- | --- |
| `facts` | Canonical long-form structured values with source metadata. |
| `tables` | One row per transformed table summary. |
| `table_metadata` | Extraction catalog metadata. |
| `company_facts` | Convenience view for ticker/category/fact exploration. |
| `latest_facts` | Most recent fact per ticker/row/category/period grouping. |
| `filing_counts` | Filing/table counts by ticker and company. |

## Unstructured data architecture

The unstructured side turns filing narrative into citation-ready chunks.

### `3_ingestion/parser.py`

Parses source files into normalized filing records. It reads explicit headers when present and falls back to filename metadata when needed.

### `3_ingestion/cleaner.py`

Cleans filing text while preserving SEC section labels. It removes page furniture, noisy URLs, repeated whitespace, and other artifacts that hurt retrieval.

### `3_ingestion/chunker.py`

Splits cleaned filing text into overlapping chunks and attaches:

- stable chunk ID,
- section label,
- character offsets,
- filing metadata.

### `3_ingestion/build_corpus.py`

Coordinates parsing, cleaning, chunking, and lookup generation.

Primary outputs:

- `1_data/unstructured/processed/filings.json`
- `1_data/unstructured/processed/chunks.json`
- `1_data/unstructured/processed/company_lookup.json`
- `1_data/unstructured/processed/ticker_lookup.json`
- `1_data/unstructured/processed/summary.json`

## Vector index architecture

### `5_retrieval/build_index.py`

Builds the semantic retrieval layer.

Key decisions:

- Uses OpenAI embeddings from `5_retrieval/embeddings.py`.
- Normalizes vectors before indexing.
- Uses FAISS `IndexFlatIP`, which gives cosine similarity over normalized vectors.
- Writes chunk IDs into metadata to detect alignment issues.
- Supports cached embedding batches so a failed build can resume.

Primary outputs:

- `1_data/vector_store/embeddings.npy`
- `1_data/vector_store/index.faiss`
- `1_data/vector_store/index_metadata.json`
- `1_data/vector_store/embedding_batches/*.npy`

Reliability invariant:

```text
len(chunks.json) == embeddings.shape[0] == faiss_index.ntotal == index_metadata["chunks_indexed"]
```

The app and tests check this invariant because stale vector stores are one of the easiest ways to silently degrade retrieval quality.

## Retrieval and orchestration architecture

The project has two retrieval levels:

1. `5_retrieval` handles lower-level chunk search and vector/lexical retrieval utilities.
2. `7_orchestration` combines structured and unstructured evidence for question answering.

### Routing

`7_orchestration/router.py` classifies questions into:

- `comparison`
- `risk_analysis`
- `trend_analysis`
- `financial_performance`
- `general_research`

It also decides whether to use:

- structured retrieval,
- unstructured retrieval,
- or both.

Numeric questions such as “What was revenue?” favor structured facts. Narrative questions such as “What risks did the company disclose?” favor unstructured chunks. Most investment-style questions use both.

### Evidence format

`7_orchestration/evidence.py` defines the shared evidence object:

```python
Evidence(
    id="...",
    source_type="structured" | "unstructured",
    citation="...",
    title="...",
    text="...",
    score=0.0,
    metadata={...},
)
```

This is the central abstraction. The answer layer should not care whether a source came from DuckDB or FAISS; it receives normalized evidence with citation metadata.

### Structured retriever

`7_orchestration/structured_retriever.py` queries DuckDB facts by ticker, intent, category, row label, and question terms. It returns structured evidence containing numeric values, periods, categories, source files, and source CSV paths.

### Unstructured retriever

`7_orchestration/unstructured_retriever.py` retrieves filing chunks using the retrieval layer. It can prefer vector retrieval or fall back to lexical scoring depending on settings and available artifacts.

### Answer generation

`7_orchestration/answer.py` supports two modes:

- No-LLM evidence summary mode, useful for deterministic tests and debugging.
- LLM answer mode using `OPENAI_API_KEY`, the hybrid prompt, and citation-ready evidence.

The Streamlit app exposes this as the “Generate final LLM answer” toggle.

## Evaluation architecture

`6_evaluation/sample_questions.py` defines the golden question set.

`6_evaluation/retrieval_eval.py` measures:

- success/reliability,
- precision@k,
- recall,
- latency,
- groundedness proxy.

Evaluation output:

- timestamped JSON files in `6_evaluation/results`,
- `6_evaluation/results/latest_retrieval_eval.json`.

The latest lexical baseline has passed successfully across all golden cases. The evaluation is not a full financial correctness benchmark yet; it is designed to catch routing, retrieval, citation, and latency regressions.

## Interface architecture

`app/streamlit_app.py` provides three tabs:

- Ask: hybrid Q&A over structured and unstructured evidence.
- Pipeline status: database, chunk, vector, and evaluation status.
- Evaluation: latest golden-question evaluation results.

The app reads existing artifacts. It does not rebuild extraction, ingestion, embeddings, or evaluation.

## Notebook/report architecture

`8_notebooks/generate_deep_dive_artifacts.py` regenerates presentation artifacts without starting a Jupyter kernel. This avoids notebook execution issues and makes the report reproducible in constrained environments.

Outputs:

- `8_notebooks/sec_filing_intelligence_deep_dive.ipynb`
- `8_notebooks/outputs/sec_filing_intelligence_deep_dive.html`
- `8_notebooks/outputs/sec_filing_intelligence_deep_dive.md`
- `8_notebooks/outputs/figures/*.png`
- `8_notebooks/outputs/tables/*.csv`

The report covers raw files, structured facts, unstructured chunks, vector index alignment, orchestration, evaluation, quality risks, and presentation conclusions.

## Testing architecture

Tests are in `tests/`.

Because the pipeline folders are numbered, tests use `tests/conftest.py` to load modules directly from file paths.

Coverage includes:

- parser, cleaner, and chunker behavior,
- table extraction heuristics,
- transform pipeline,
- DuckDB load pipeline,
- vector index normalization and alignment,
- retrieval behavior,
- orchestration routing and no-LLM answers,
- evaluation metrics,
- notebook/report artifacts.

Run:

```bash
pytest -q
```

Current suite:

```text
40 passed
```

## Main design decisions

### 1. Hybrid evidence, not one retrieval source

Structured tables are strong for exact values. Unstructured chunks are strong for explanations, drivers, risks, and management language. The orchestration layer intentionally combines them.

### 2. Citation-first architecture

Every retriever returns evidence with source metadata before answer generation. This keeps the answer layer grounded and inspectable.

### 3. DuckDB for structured facts

DuckDB is lightweight, local, fast enough for this corpus, and easy to inspect from Python, SQL, notebooks, and Streamlit.

### 4. FAISS for local vector search

FAISS keeps semantic retrieval local and simple. The index is currently rebuilt from OpenAI embeddings and stored beside chunk metadata.

### 5. Deterministic fallback paths

No-LLM answer mode, lexical retrieval, and artifact-based reports make the system testable without network calls.

## Known limitations and next improvements

- Structured table extraction is heuristic and should not be treated as authoritative XBRL.
- Some broad categories such as `other_financial` need better reranking.
- Source deduplication should be improved before final answer generation.
- Groundedness evaluation is currently citation-label based; claim-level groundedness would be stronger.
- The golden question set should expand from 8 cases to 30–50 cases.
- A hybrid reranker should combine vector score, lexical score, ticker, source type, category/section, recency, and diversity.
