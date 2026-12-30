"""Configuration settings for the Insurance Claim Processing System."""

from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent
DOCUMENTS_DIR = BASE_DIR / "data" / "policies"
MODELS_DIR = BASE_DIR / "models"
SAMPLE_DOCS_DIR = BASE_DIR / "data" / "sample_docs"
VECTOR_DB_DIR = BASE_DIR / "data" / "vector_db"

# Create data directories if they don't exist
SAMPLE_DOCS_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)

# Model configurations
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SPACY_MODEL = "en_core_web_sm"
GEMINI_MODEL = "gemini-1.5-flash"

# Search and processing parameters
MAX_CHUNK_SIZE = 512
CHUNK_OVERLAP = 50
TOP_K_RETRIEVAL = 5
SIMILARITY_THRESHOLD = 0.5

# API Configuration
API_HOST = "0.0.0.0"  # nosec B104
API_PORT = 8000
API_TITLE = "Insurance Claim Processing API"
API_VERSION = "2.0.0"

# Supported insurance procedures and keywords
SUPPORTED_PROCEDURES = [
    "knee surgery", "hip replacement", "cataract surgery", "heart surgery",
    "appendectomy", "gallbladder surgery", "hernia repair", "spinal surgery",
    "arthroscopy", "angioplasty", "bypass surgery", "maternity", "dental",
    "physiotherapy", "diagnostic tests", "emergency treatment", "hospitalization",
]

# Policy constraint types
CONSTRAINT_TYPES = [
    "age_limit", "waiting_period", "pre_existing_condition", "location_coverage",
    "sub_limit", "co_payment", "deductible", "annual_limit", "lifetime_limit",
    "network_hospital", "pre_authorization", "exclusion",
]
