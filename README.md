# SEC Filing Intelligence

Hybrid SEC filing question answering over:

- extracted financial tables,
- DuckDB structured facts,
- cleaned filing narrative chunks,
- FAISS/OpenAI vector search,
- citation-ready orchestration,
- evaluation,
- Streamlit interface,
- notebook/report artifacts.

The system is designed for private-equity-style filing research: ask a financial or narrative question, retrieve both numbers and filing language, and return evidence with real citations.

## Current project status

The pipeline is built and tested.

| Layer | Current count |
| --- | ---: |
| Raw EDGAR filings | 246 |
| Extracted tables | 17,344 |
| Structured facts | 446,720 |
| Unstructured chunks | 64,459 |
| Vector-indexed chunks | 64,459 |
| Evaluation cases | 8 |
| Tests | 40 passing |

## Project layout

```text
1_data/
  raw/edgar_corpus/              Raw SEC filing .txt files
  structured/                    Extracted tables, transformed facts, DuckDB
  unstructured/processed/         Cleaned filings, chunks, lookup JSONs
  vector_store/                  FAISS index, embeddings, metadata

2_extraction/                    Structured table extraction/transform/load
3_ingestion/                     Unstructured parsing/cleaning/chunking
4_prompts/                       Answer prompts
5_retrieval/                     Embeddings, FAISS index, chunk retrieval
6_evaluation/                    Golden questions and retrieval evaluation
7_orchestration/                 Hybrid routing, retrieval, evidence, answer generation
8_notebooks/                     Deep-dive notebooks, charts, tables, HTML report
app/                             Streamlit interface
docs/                            Architecture documentation
tests/                           Test suite
```

For the full system design, see [docs/architecture.md](docs/architecture.md).

## Setup

Create and activate a Python environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file if you want LLM answers or fresh embeddings:

```bash
cp .env.example .env
```

Then edit `.env`:

```text
OPENAI_API_KEY=your_key_here
```

The project can still run many deterministic paths without an API key:

- no-LLM orchestration summaries,
- lexical retrieval evaluation,
- DuckDB inspection,
- notebook/report generation from existing artifacts,
- tests.

## Run the full pipeline

Run commands from the project root:

```bash
cd "/Users/carolinedelva/Desktop/Private Equity Firm /sec-filing-intelligence"
```

### 1. Extract structured tables

```bash
python 2_extraction/extract.py \
  --input 1_data/raw/edgar_corpus \
  --output 1_data/structured/extracted_tables
```

Outputs:

- `1_data/structured/extracted_tables/catalog.csv`
- `1_data/structured/extracted_tables/tables/*.csv`
- `1_data/structured/extracted_tables/summary.json`

### 2. Transform tables into facts

```bash
python 2_extraction/transform.py \
  --catalog 1_data/structured/extracted_tables/catalog.csv \
  --tables 1_data/structured/extracted_tables/tables \
  --output 1_data/structured/transformed_tables
```

Outputs:

- `1_data/structured/transformed_tables/facts.parquet`
- `1_data/structured/transformed_tables/tables.parquet`
- `1_data/structured/transformed_tables/table_metadata.parquet`
- `1_data/structured/transformed_tables/summary.json`

### 3. Load structured facts into DuckDB

```bash
python 2_extraction/load.py \
  --input 1_data/structured/transformed_tables \
  --database 1_data/structured/sec_tables.duckdb
```

Output:

- `1_data/structured/sec_tables.duckdb`

### 4. Build the unstructured chunk corpus

```bash
python 3_ingestion/build_corpus.py \
  --input 1_data/raw/edgar_corpus \
  --output 1_data/unstructured/processed
```

Outputs:

- `1_data/unstructured/processed/filings.json`
- `1_data/unstructured/processed/chunks.json`
- `1_data/unstructured/processed/company_lookup.json`
- `1_data/unstructured/processed/ticker_lookup.json`
- `1_data/unstructured/processed/summary.json`

### 5. Build the vector index

Requires `OPENAI_API_KEY`.

```bash
python 5_retrieval/build_index.py \
  --chunks 1_data/unstructured/processed/chunks.json \
  --output 1_data/vector_store \
  --batch-size 100
```

Outputs:

- `1_data/vector_store/embeddings.npy`
- `1_data/vector_store/index.faiss`
- `1_data/vector_store/index_metadata.json`
- `1_data/vector_store/embedding_batches/*.npy`

The vector index should align one-to-one with `chunks.json`.

## Ask questions from the command line

No-LLM evidence summary:

```bash
python 7_orchestration/run_query.py \
  "Compare AAPL and MSFT revenue growth and explain the drivers" \
  --no-llm
```

LLM answer mode requires `OPENAI_API_KEY`:

```bash
python 7_orchestration/run_query.py \
  "What risks did TSLA disclose about automotive operations?"
```

The orchestration layer returns:

- query plan,
- answer or evidence summary,
- structured sources,
- unstructured sources,
- citation metadata.

## Run the Streamlit app

```bash
streamlit run app/streamlit_app.py
```

The app has three tabs:

- Ask: hybrid structured/unstructured Q&A.
- Pipeline status: facts, tables, chunks, vector index, evaluation metrics.
- Evaluation: latest golden-question results.

## Run evaluation

Lexical/deterministic mode:

```bash
python 6_evaluation/retrieval_eval.py --retrieval-mode lexical
```

Vector mode:

```bash
python 6_evaluation/retrieval_eval.py --retrieval-mode vector
```

Outputs:

- `6_evaluation/results/retrieval_eval_<mode>_<timestamp>.json`
- `6_evaluation/results/latest_retrieval_eval.json`

Metrics:

- success rate,
- precision@k,
- recall,
- groundedness proxy,
- average latency,
- p95 latency,
- failed cases.

## Regenerate notebook/report artifacts

```bash
python 8_notebooks/generate_deep_dive_artifacts.py
```

Outputs:

- `8_notebooks/sec_filing_intelligence_deep_dive.ipynb`
- `8_notebooks/outputs/sec_filing_intelligence_deep_dive.html`
- `8_notebooks/outputs/sec_filing_intelligence_deep_dive.md`
- `8_notebooks/outputs/figures/*.png`
- `8_notebooks/outputs/tables/*.csv`

The deep-dive report includes:

- raw file exploration,
- structured database exploration,
- unstructured corpus exploration,
- vector index checks,
- orchestration sample,
- evaluation metrics,
- quality risks,
- presentation-ready conclusions.

## Run tests

```bash
pytest -q
```

Current result:

```text
40 passed
```

The tests cover:

- ingestion parser/cleaner/chunker,
- table extraction,
- transform and load pipeline,
- vector index creation/alignment,
- retrieval,
- orchestration,
- evaluation metrics,
- notebook/report artifacts.

## Inspect the DuckDB database

Quick summary from Python:

```bash
python - <<'PY'
import duckdb

con = duckdb.connect("1_data/structured/sec_tables.duckdb", read_only=True)
print(con.execute("SHOW TABLES").fetchall())
print(con.execute("SELECT COUNT(*) FROM facts").fetchone())
print(con.execute("""
    SELECT ticker, statement_category, COUNT(*) AS facts
    FROM facts
    GROUP BY ticker, statement_category
    ORDER BY facts DESC
    LIMIT 20
""").df())
PY
```

Useful tables/views:

- `facts`
- `tables`
- `table_metadata`
- `company_facts`
- `latest_facts`
- `filing_counts`

## Important design notes

### Structured + unstructured is intentional

The structured layer answers “what number/value/period?” questions. The unstructured layer answers “why/how/what did management say?” questions. Most useful investment questions need both.

### Citations are first-class

Retrievers return normalized evidence objects before answer generation. Evidence includes source type, citation, title, score, text, and metadata.

### The no-LLM mode is useful

No-LLM mode is not just a fallback. It makes debugging, testing, and evaluation deterministic.

### Vector index alignment matters

The vector store is considered healthy only when:

```text
chunks_indexed == number of chunks == number of embedding rows == FAISS index size
```

If these drift, rebuild the index.

## Known limitations

- Table extraction is heuristic and should not be treated as authoritative XBRL.
- Some broad table categories need stronger reranking.
- Structured evidence can contain duplicates from repeated table layouts.
- Groundedness evaluation currently checks citation-label coverage, not claim-level entailment.
- The golden question set should be expanded from 8 cases to 30–50.

## Recommended next steps

1. Add hybrid reranking across structured and unstructured sources.
2. Deduplicate structured facts before final answer generation.
3. Expand evaluation cases and include harder multi-company questions.
4. Add claim-level groundedness evaluation.
5. Use the generated notebook/report charts in the final presentation.
