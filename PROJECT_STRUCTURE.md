# Parsely AI - Project Structure

## Overview

Parsely AI is organized into a modular 6-stage document processing pipeline, a clause-aware RAG retrieval subsystem with a reproducible evaluation harness, an insurance claim evaluation subsystem, and unified FastAPI entrypoints.

## Directory Layout

### Core Entrypoints & Deployment

```text
main.py                            # Production / Railway entry point (runs hackathon_main)
start_hackathon_api.py             # Local server startup with environment checks
simple_start.py                    # Minimal local startup script
Dockerfile                         # Multi-stage Docker image (runs unified src.api.main)
Procfile                           # Process configuration for PaaS hosting
railway.json                       # Railway deployment and healthcheck config
deploy.py                          # Multi-platform deployment instructions helper
requirements.txt                   # Python dependencies
pyproject.toml                     # Packaging, Black, isort, and mypy configuration
```

### Configuration & Environment

```text
.env.example                       # Environment variable template (safe for git)
.env.railway                       # Railway environment variable template
.flake8                            # Flake8 lint rules
pytest.ini                         # Pytest configuration and markers
conftest.py                        # Root pytest path setup
config/
├── settings.py                    # Paths, model defaults, and insurance rule constants
├── gemini_config.py               # Google Gemini model & generation config
└── security.py                    # Security configuration constants
```

### Source Code (`src/`)

```text
src/
├── api/
│   ├── hackathon_main.py          # Hackathon webhook API (/hackrx/run, /hackrx/upload, /ui, /demo)
│   └── main.py                    # Unified API combining pipeline, claim evaluator, webhook & UI
├── retrieval/
│   └── context_retrieval.py       # Clause-aware SemanticChunker + TF-IDF + RRF EmbeddingReranker
├── pipeline/
│   ├── pipeline_orchestrator.py   # 6-stage DocumentProcessingPipeline orchestrator
│   ├── core/                      # Interfaces, models, config, TTL cache, logging, metrics, utils
│   └── stages/
│       ├── stage1_input_documents.py
│       ├── extractors/            # Enhanced PDF, DOCX, and Email extractors
│       ├── preprocessing/         # Metadata extraction, normalization, temp file manager
│       ├── stage2_llm_parser/     # LLM providers, content chunker, clause identifier, prompts
│       ├── stage3_embedding_search/  # Embedding generator, FAISS, Pinecone, unified engine
│       ├── stage4_clause_matching/   # Semantic clause matcher & obligation extractor
│       ├── stage5_logic_evaluation/  # Explainable decision engine
│       └── stage6_json_output/       # Schema validator & JSON response formatter
├── document_processing/           # PDF, DOCX, EML, and universal policy processors
├── query_parsing/                 # Rule-based & Gemini claim query parsers
├── semantic_search/               # Policy clause semantic retriever
├── decision_engine/               # Rule-based & Gemini insurance claim evaluators
└── insurance_claim_processor.py   # High-level InsuranceClaimProcessor facade
```

### Evaluation Harness & Data

```text
eval/
├── eval_set.json                  # 37 labelled questions + verified evidence strings
├── documents/                     # Plain-text policy extracts used by the eval harness
├── run_eval.py                    # Reproducible hit-rate benchmark runner
└── RESULTS.md                     # Recorded evaluation results (89.2% -> 97.3%)
data/
├── policies/                      # Local policy PDFs (ignored by git)
└── vector_db/policy_clauses.json  # Structured insurance policy clause database
```

### Web Interfaces & Testing Utilities

```text
web_interface.html                 # Browser API tester (served at /ui)
index.html                         # Landing page with URL & file-upload demo (served at /demo)
test_api_simple.py                 # Smoke test script for live endpoints
test_deployed_api.py               # Interactive deployed API checker
validate_hackathon_requirements.py # Comprehensive API compliance validator
update_api_key.py                  # Helper to update GOOGLE_API_KEY locally and on Railway
tests/                             # Unit and integration test suites (340+ tests)
```

### CI/CD & Specifications

```text
.github/workflows/ci.yml           # GitHub Actions CI (Python 3.10/3.11, flake8, bandit, pytest)
.kiro/specs/                       # Architecture, requirements, and task specifications
```
