"""Security configuration settings for the Insurance Claim Processor."""

import os
from typing import List


class SecurityConfig:
    """Centralized security configuration."""

    API_KEY_HEADER = "X-API-Key"
    REQUIRE_AUTH = os.getenv("REQUIRE_AUTH", "false").lower() == "true"
    ALLOWED_ORIGINS: List[str] = os.getenv("ALLOWED_ORIGINS", "*").split(",")
    MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))
    RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))
