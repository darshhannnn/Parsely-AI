"""Configuration package for the insurance claim processor."""

from .gemini_config import GeminiConfig
from .settings import (
    BASE_DIR,
    DOCUMENTS_DIR,
    MODELS_DIR,
    SAMPLE_DOCS_DIR,
    VECTOR_DB_DIR,
    EMBEDDING_MODEL,
    SPACY_MODEL,
    GEMINI_MODEL,
    MAX_CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K_RETRIEVAL,
    SIMILARITY_THRESHOLD,
    API_HOST,
    API_PORT,
    API_TITLE,
    API_VERSION,
)

__all__ = [
    "GeminiConfig",
    "BASE_DIR",
    "DOCUMENTS_DIR",
    "MODELS_DIR",
    "SAMPLE_DOCS_DIR",
    "VECTOR_DB_DIR",
    "EMBEDDING_MODEL",
    "SPACY_MODEL",
    "GEMINI_MODEL",
    "MAX_CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "TOP_K_RETRIEVAL",
    "SIMILARITY_THRESHOLD",
    "API_HOST",
    "API_PORT",
    "API_TITLE",
    "API_VERSION",
]
