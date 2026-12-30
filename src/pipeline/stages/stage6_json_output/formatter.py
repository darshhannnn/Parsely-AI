"""
Stage 6: JSON Output - Structured response formatting and validation
"""

import time
from typing import List, Dict, Any, Optional
from datetime import datetime

from ...core.interfaces import IResponseFormatter
from ...core.models import Evaluation, JSONResponse, ProcessingMetadata
from ...core.logging_utils import get_pipeline_logger
from ...core.utils import timing_decorator


class ResponseFormatter(IResponseFormatter):
    """
    Structured JSON response formatter and validator.
    
    Features:
    - Schema validation
    - Metadata injection
    - Response optimization
    """
    
    def __init__(self):
        self.logger = get_pipeline_logger()

    @timing_decorator
    def format_response(self, evaluation: Evaluation) -> JSONResponse:
        """Format evaluation into structured JSON response"""
        self.logger.info(f"Formatting response for query: {evaluation.query}")
        
        return JSONResponse(
            success=True,
            processing_id=str(evaluation.evaluation_timestamp.timestamp()),
            timestamp=datetime.now(),
            document_info={},  # Will be populated by include_metadata
            results=[{
                "query": evaluation.query,
                "answer": evaluation.answer,
                "confidence": evaluation.confidence,
                "evidence": [
                    {
                        "source": e.source_chunk.id,
                        "relevance": e.relevance_score,
                        "snippet": e.source_chunk.content[:200]
                    } for e in evaluation.evidence
                ]
            }],
            metadata=ProcessingMetadata(
                correlation_id="",
                start_time=evaluation.evaluation_timestamp,
                end_time=datetime.now()
            )
        )

    def include_metadata(self, response: JSONResponse, metadata: ProcessingMetadata) -> JSONResponse:
        """Include processing metadata in response"""
        response.metadata = metadata
        if metadata.document_info:
            response.document_info = metadata.document_info
        return response

    def validate_schema(self, response: JSONResponse) -> bool:
        """Validate response structure against expected output schema."""
        if not isinstance(response, JSONResponse):
            return False
        if not isinstance(response.success, bool):
            return False
        if not response.processing_id or not isinstance(response.processing_id, str):
            return False
        if not isinstance(response.results, list):
            return False
        if response.success:
            for item in response.results:
                if not isinstance(item, dict):
                    return False
                if "query" not in item or "answer" not in item:
                    return False
        return True

    def optimize_response(self, response: JSONResponse, max_snippet_chars: int = 200) -> JSONResponse:
        """Optimize response size by trimming overly long evidence snippets and empty fields."""
        for item in response.results:
            if not isinstance(item, dict):
                continue
            evidence_list = item.get("evidence")
            if isinstance(evidence_list, list):
                for ev in evidence_list:
                    if isinstance(ev, dict) and isinstance(ev.get("snippet"), str):
                        snippet = ev["snippet"].strip()
                        if len(snippet) > max_snippet_chars:
                            ev["snippet"] = snippet[: max_snippet_chars - 3] + "..."
                        else:
                            ev["snippet"] = snippet
        return response
