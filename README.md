# Parsely AI

[![CI](https://github.com/darshhannnn/Parsely-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/darshhannnn/Parsely-AI/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com)
[![Gemini](https://img.shields.io/badge/Gemini-2.0%20Flash-orange.svg)](https://ai.google.dev)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)](https://docker.com)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **LLM-powered multi-format document processing and insurance claim evaluation platform**

## Overview

**Parsely AI** is an end-to-end intelligent document processing and insurance claim evaluation platform built around a modular **6-stage pipeline** and **clause-aware RAG retrieval**. It ingests unstructured documents (**PDF**, **DOCX**, and **Email `.eml`**) from blob URLs or direct file uploads, retrieves exact policy clauses with a sentence-window embedding re-ranker (Reciprocal Rank Fusion), and produces grounded, auditable answers and structured claim decisions.

## Key Features

- **6-Stage Document Processing Pipeline**: Input extraction -> LLM parsing & chunking -> Embedding search (FAISS / Pinecone) -> Clause matching -> Logic evaluation -> Structured JSON output.
- **High-Accuracy Clause Retrieval (`97.3%` hit rate)**: Clause-aware semantic chunking + sentence-window `all-MiniLM-L6-v2` re-ranking fused with TF-IDF via Reciprocal Rank Fusion (with automatic TF-IDF fallback when embeddings are unavailable).
- **Multi-Format Document Support**: PDF, DOCX, and Email (`.eml`) with magic-byte detection, metadata extraction, and content normalization.
- **Unified FastAPI Server**:
  - Hackathon webhook endpoints (`POST /hackrx/run`, `POST /hackrx/upload`) protected with constant-time Bearer Token verification.
  - Full 6-stage pipeline & insurance claim evaluation endpoints (`/process`, `/process_claim`, `/batch_process_claims`, `/search_clauses`, `/analyze_query`, `/policy_summary`, `/formats`, `/health`).
  - Built-in interactive web UIs served at `/ui` and `/demo` plus Swagger docs at `/docs`.
- **Production & CI Ready**: Multi-stage Docker image, Railway configuration, GitHub Actions CI (linting, Bandit security scanning, pytest + coverage), and a reproducible retrieval evaluation harness (`eval/`).

## Architecture

```text
Document (URL or Upload: PDF / DOCX / EML)
   │
   ▼
[Stage 1: Input Documents]      Download, magic-byte format detection, text + metadata extraction
   │
   ▼
[Stage 2: LLM Parser]           Structure analysis, semantic chunking, clause identification
   │
   ▼
[Stage 3: Embedding Search]     Sentence-transformer embeddings + FAISS / Pinecone vector search
   │
   ▼
[Stage 4: Clause Matching]      Semantic & exact clause matching, categorization, obligation extraction
   │
   ▼
[Stage 5: Logic Evaluation]     Grounded reasoning, evidence citation, conflict resolution, confidence
   │
   ▼
[Stage 6: JSON Output]          Schema validation, metadata enrichment, snippet optimization
```

## Retrieval Evaluation

Answer accuracy depends on retrieving the right clause for each question. The repository includes a reproducible evaluation harness (`eval/`) that measures **retrieval hit rate** on real insurance policy documents:

> **Improved RAG retrieval hit rate from 89.2% to 97.3% by replacing fixed character-window chunks with clause-aware semantic chunking and a sentence-window embedding re-ranker (Reciprocal Rank Fusion), validated against a 37-question eval set** built from four real insurance policy documents.

| Retriever | Hit rate |
|---|---|
| Fixed char-window chunks + TF-IDF (baseline) | 33/37 (**89.2%**) |
| Semantic clause-aware chunking + TF-IDF | 32/37 (86.5%) |
| Semantic chunking + embedding re-ranker (RRF) | **36/37 (97.3%)** |

**How it works**

- **Eval set** (`eval/eval_set.json`): 37 questions across 4 policy documents (Bajaj Allianz Global Health Care, HDFC Ergo, ICICI Lombard, Edelweiss add-on wording). Each question carries a gold answer plus an *evidence string* validated against the source document at load time.
- **Metric**: hit rate — the fraction of questions whose evidence clause is contained in the retrieved context within a fixed 6,000-character budget per question.
- **Design**: clause-aware semantic chunking (1,000-char chunks split at numbered clause headers, never mid-clause) plus a sentence-window embedding re-ranker (~300-char windows embedded with `all-MiniLM-L6-v2`, max-sim per chunk, fused with TF-IDF via Reciprocal Rank Fusion).

**Reproduce the benchmark**

```bash
python eval/run_eval.py                                 # all retrievers
python eval/run_eval.py --out eval/RESULTS.md           # regenerate results table
python eval/run_eval.py --retrievers baseline semantic  # TF-IDF only (no model download)
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

Required variables for the `/hackrx/run` and `/hackrx/upload` endpoints:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
HACKATHON_API_TOKEN=your_secure_hackathon_token_here
LLM_MODEL=gemini-2.0-flash
MAX_CONTEXT_CHARS=120000
```

> Never commit `.env` or real tokens to source control.

### 3. Run the Server

**Unified API Server (all pipeline, claim evaluation, webhook, and UI routes):**

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

**Dedicated Hackathon Webhook Server:**

```bash
python start_hackathon_api.py
# or
python main.py
```

Once running, open:
- **Interactive Swagger Docs**: `http://localhost:8000/docs`
- **API Testing UI**: `http://localhost:8000/ui`
- **Landing & File Upload Demo UI**: `http://localhost:8000/demo`
- **Health Check**: `http://localhost:8000/health`

## API Reference

### Hackathon Webhook & UI Endpoints (available on both `src.api.main` and `src.api.hackathon_main`)

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `POST` | `/hackrx/run` | Bearer Token | Download PDF/DOCX/EML from URL and answer 1–10 questions |
| `POST` | `/hackrx/upload` | Bearer Token | Upload a local PDF/DOCX/EML file and answer 1–10 questions |
| `GET` | `/ui` | None | Browser-based API testing interface |
| `GET` | `/demo` | None | Interactive landing page with URL & file-upload tabs |
| `GET` | `/health` | None | Service health check and pipeline status |

**Example `/hackrx/run` request:**

```bash
curl -X POST "http://localhost:8000/hackrx/run" \
  -H "Authorization: Bearer $HACKATHON_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "documents": "https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf",
    "questions": ["What is this document about?"]
  }'
```

### 6-Stage Pipeline & Claim Evaluation Endpoints (`src.api.main`)

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/process` | Run the full 6-stage pipeline on a document URL and question list |
| `GET` | `/formats` | List supported document formats (`pdf`, `docx`, `email`) |
| `POST` | `/process_claim` | Evaluate a natural-language insurance claim query with clause mapping |
| `POST` | `/batch_process_claims` | Batch-evaluate up to 50 claim queries |
| `GET` | `/analyze_query` | Inspect extracted entities and candidate policy clauses for a query |
| `GET` | `/search_clauses` | Search indexed policy clauses by query and optional clause type |
| `GET` | `/policy_summary` | Retrieve summary statistics for loaded policy clauses |
| `POST` | `/rebuild_index` | Rebuild the policy clause index |
| `GET` | `/classify_intent` | Classify claim query intent and complexity |
| `GET` | `/expand_query` | Generate expanded search queries for retrieval |

**Example Python usage:**

```python
from src.insurance_claim_processor import InsuranceClaimProcessor

processor = InsuranceClaimProcessor()
result = processor.process_claim("46-year-old male, knee surgery in Pune, 12-month-old policy")
print(result["decision"], result["amount"], result["justification"])
```

## Project Structure

```text
.
├── config/                         # Settings, Gemini config, and security config
├── data/                           # Sample policy PDFs and clause index storage
├── eval/                           # 37-question retrieval eval set, harness, and RESULTS.md
├── src/
│   ├── api/
│   │   ├── hackathon_main.py       # Hackathon webhook API (/hackrx/run, /hackrx/upload, /ui, /demo)
│   │   └── main.py                 # Unified API (6-stage pipeline, claim processor, webhook & UI)
│   ├── decision_engine/            # Rule-based & Gemini claim evaluators
│   ├── document_processing/        # PDF, DOCX, EML, and universal document processors
│   ├── pipeline/
│   │   ├── core/                   # Interfaces, models, config, TTL cache, logging, metrics
│   │   ├── stages/
│   │   │   ├── stage1_input_documents.py
│   │   │   ├── extractors/         # Enhanced PDF, DOCX, and Email extractors
│   │   │   ├── preprocessing/      # Metadata extraction, normalization, temp file manager
│   │   │   ├── stage2_llm_parser/  # LLM providers, semantic chunking, clause identification
│   │   │   ├── stage3_embedding_search/  # Embeddings, FAISS, Pinecone, unified search engine
│   │   │   ├── stage4_clause_matching/   # Clause matcher & obligation extractor
│   │   │   ├── stage5_logic_evaluation/  # Explainable decision engine
│   │   │   └── stage6_json_output/       # Schema validation & response formatter
│   │   └── pipeline_orchestrator.py
│   ├── query_parsing/              # Rule-based & Gemini natural language query parsers
│   ├── retrieval/                  # Clause-aware chunking & RRF embedding re-ranker
│   ├── semantic_search/            # Policy clause retriever
│   └── insurance_claim_processor.py
├── tests/                          # Unit and integration test suites
├── Dockerfile                      # Multi-stage production container
├── Procfile & railway.json         # Railway deployment configuration
├── index.html & web_interface.html # Browser UIs served at /demo and /ui
├── main.py                         # Production/Railway entrypoint
├── start_hackathon_api.py          # Local startup script with env validation
├── test_api_simple.py              # Smoke test script for live endpoints
├── validate_hackathon_requirements.py  # End-to-end compliance validator
└── requirements.txt
```

## Testing & Quality Checks

```bash
# Run full unit test suite with coverage
python -m pytest tests --ignore=tests/integration --cov=src

# Run integration tests
python -m pytest tests/integration -v

# Lint with flake8
flake8 src tests main.py --count --select=E9,F63,F7,F82 --show-source --statistics

# Security scan with bandit
bandit -r src -ll

# Validate a running server against hackathon specs
API_BASE_URL=http://localhost:8000 python validate_hackathon_requirements.py
```

## Deployment

### Docker

```bash
docker build -t parsely-ai .
docker run --rm -p 8000:8000 \
  -e GOOGLE_API_KEY="your-key" \
  -e HACKATHON_API_TOKEN="your-token" \
  parsely-ai
```

### Railway

Configure `GOOGLE_API_KEY` and `HACKATHON_API_TOKEN` in your Railway project environment variables (see `.env.railway` for the template). Railway automatically uses `railway.json` / `Procfile` and performs health checks on `/health`.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
