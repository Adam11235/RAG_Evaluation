# LiteratureExplorer RAG Evaluation (Assignment 2)

Black-box evaluation suite for XYZ Inc.'s **LiteratureExplorer** RAG API combining:
1. **Output quality evaluation** using **Ragas** (`Faithfulness`, `ResponseRelevancy`, `LLMContextPrecisionWithReference`, `LLMContextRecall`, `FactualCorrectness`) with Lehmus AI models.
2. **End-to-end system tests** (document indexing coverage, latency median/IQR/p95, edge cases & error handling).

## Prerequisites
- Python 3.10+
- Active University of Oulu network or VPN connection (required for Lehmus AI evaluation models)
- Source document list exported from Google Sheets as `data/documents.csv`
- Source articles (`papers.zip`) extracted into `data/papers/`

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```
Edit `.env` and fill in the API URLs and keys from `assignment-2.md`. **Never commit `.env`.**

## Execution Pipeline

Run scripts in order:

```bash
# 1. Verify VPN, Lehmus AI, and RAG endpoint connectivity (2 endpoint calls)
python scripts/01_smoke_test.py

# 2. Generate balanced test set (~50 questions across 5 categories)
python scripts/02_build_testset.py --papers-dir data/papers --n-papers 14 --n-multihop 6 --out data/testset.json
# -> Review and filter data/testset.csv before continuing!

# 3. Run black-box system tests (coverage, latency, edge cases; no stress testing)
python scripts/03_system_tests.py --docs-csv data/documents.csv --coverage-n 30

# 4. Query /v1/context and /v1/chat/completions with caching (max 2 workers)
#    Pass --testset data/testset.csv if you edited the CSV
python scripts/04_query_endpoint.py --testset data/testset.csv --workers 2

# 5. Run Ragas evaluation with the primary (large) judge
python scripts/05_run_ragas.py --judge large --max-workers 4 --out outputs/ragas_scores_large.csv

# 5b. Judge reliability check on a subset using the smaller model
python scripts/05_run_ragas.py --judge small --subset 15 --max-workers 4 --out outputs/ragas_scores_small.csv

# 6. Produce Markdown tables and worst-case examples for the report
python scripts/06_analyze_results.py
```

## Outputs & Deliverables
- `data/testset.csv` / `data/testset.json`: Final filtered test set with question types, reference answers, and source documents.
- `outputs/raw_responses.jsonl`: Cached raw responses and latencies from the RAG endpoint.
- `outputs/system_tests.json`: Indexing coverage and edge-case test results.
- `outputs/ragas_scores_large.csv` & `outputs/ragas_scores_small.csv`: Per-question Ragas scores.
- `outputs/analysis_summary.md`: Aggregated tables, inter-judge agreement, and concrete failure cases ready for `Evaluation-report.docx`.
