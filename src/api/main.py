"""Main FastAPI Application for Document Processing Pipeline & Insurance Claim Processing."""

import os
import logging
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, HTTPException, status, Query, Depends, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ..pipeline.pipeline_orchestrator import DocumentProcessingPipeline
from ..pipeline.core.models import JSONResponse as PipelineResponse
from ..insurance_claim_processor import InsuranceClaimProcessor
from .hackathon_main import (
    HackathonRequest,
    HackathonResponse,
    verify_bearer_token,
    hackrx_run as _hackrx_run,
    hackrx_upload as _hackrx_upload,
    web_interface as _web_interface,
    demo_interface as _demo_interface,
)

logger = logging.getLogger(__name__)

# Optional rate limiting - gracefully handle if slowapi is not available
try:
    from slowapi import Limiter, _rate_limit_exceeded_handler
    from slowapi.util import get_remote_address
    from slowapi.errors import RateLimitExceeded

    RATE_LIMITING_AVAILABLE = True
except ImportError:
    logger.warning("slowapi not available - rate limiting disabled")
    RATE_LIMITING_AVAILABLE = False

app = FastAPI(
    title="Parsely AI - Document & Insurance Claim Processing API",
    description="Advanced 6-stage document analysis pipeline and LLM-powered insurance claim processor",
    version="2.0.0",
)

if RATE_LIMITING_AVAILABLE:
    limiter = Limiter(key_func=get_remote_address)
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline and claim processor instances
pipeline = DocumentProcessingPipeline()
claim_processor = InsuranceClaimProcessor()


class ProcessRequest(BaseModel):
    """Request model for 6-stage document processing."""

    url: str = Field(..., description="URL of the document to process")
    questions: List[str] = Field(..., description="List of questions to answer based on the document")
    options: Optional[Dict[str, Any]] = Field(None, description="Additional processing options")


class ClaimRequest(BaseModel):
    """Request model for single claim processing."""

    query: str = Field(
        ...,
        description="Natural language insurance claim query",
        min_length=3,
        max_length=1000,
    )
    include_debug: bool = Field(default=False, description="Include debug information in response")


class BatchClaimRequest(BaseModel):
    """Request model for batch claim processing."""

    queries: List[str] = Field(
        ...,
        description="List of natural language claim queries",
        min_length=1,
        max_length=50,
    )


@app.get("/", tags=["General"])
def root():
    """Root endpoint with API overview."""
    return {
        "message": "Insurance Claim & Document Processing System API",
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/health",
        "webhook": "/hackrx/run",
        "upload": "/hackrx/upload",
        "web_interface": "/ui",
        "demo_interface": "/demo",
    }


@app.post("/hackrx/run", response_model=HackathonResponse, tags=["Hackathon Webhook"])
async def hackrx_run(
    request: HackathonRequest,
    token: str = Depends(verify_bearer_token),
) -> HackathonResponse:
    """Process a multi-format document from URL and answer questions (bearer-token protected)."""
    return await _hackrx_run(request=request, token=token)


@app.post("/hackrx/upload", response_model=HackathonResponse, tags=["Hackathon Webhook"])
async def hackrx_upload(
    file: UploadFile = File(..., description="PDF, DOCX, or EML document file"),
    questions: str = Form(..., description="JSON array or newline-separated list of questions"),
    token: str = Depends(verify_bearer_token),
) -> HackathonResponse:
    """Upload a local PDF, DOCX, or EML document and answer questions (bearer-token protected)."""
    return await _hackrx_upload(file=file, questions=questions, token=token)


@app.get("/ui", tags=["Web Interface"])
def web_interface():
    """Serve the browser-based API testing interface."""
    return _web_interface()


@app.get("/demo", tags=["Web Interface"])
def demo_interface():
    """Serve the full landing page and interactive demo interface."""
    return _demo_interface()


@app.get("/health", tags=["General"])
def health_check():
    """Service health check."""
    status_info = pipeline.get_pipeline_status()
    status_info["total_clauses_loaded"] = len(claim_processor.semantic_retriever.clauses)
    return status_info


@app.post("/process", response_model=PipelineResponse, tags=["Pipeline"])
async def process_document(request: ProcessRequest):
    """Process a document through the 6-stage pipeline."""
    try:
        response = pipeline.process_document(
            document_url=request.url,
            queries=request.questions,
            options=request.options,
        )
        if not response.success:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=response.error_message or "Unknown processing error",
            )
        return response
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@app.get("/formats", tags=["Pipeline"])
def get_formats():
    """Get list of supported document formats."""
    return {"supported_formats": [f.value for f in pipeline.get_supported_formats()]}


@app.post("/process_claim", tags=["Claims"])
async def process_claim(request: ClaimRequest):
    """Process a single insurance claim query."""
    try:
        result = claim_processor.process_claim(
            query=request.query,
            include_debug_info=request.include_debug,
        )
        if result.get("decision") == "error":
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=result.get("error", "Unknown error occurred"),
            )
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process claim: {str(e)}",
        )


@app.post("/batch_process_claims", tags=["Claims"])
async def batch_process_claims(request: BatchClaimRequest):
    """Process multiple insurance claim queries in batch."""
    try:
        results = claim_processor.batch_process_claims(request.queries)
        return {
            "total_processed": len(results),
            "results": results,
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process batch claims: {str(e)}",
        )


@app.get("/analyze_query", tags=["Analysis"])
async def analyze_query(
    query: str = Query(..., description="Query to analyze", min_length=3),
):
    """Analyze a query in detail for debugging and understanding."""
    try:
        return claim_processor.analyze_query_details(query)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to analyze query: {str(e)}",
        )


@app.get("/policy_summary", tags=["System"])
async def get_policy_summary():
    """Get summary statistics of loaded policy documents and clauses."""
    try:
        summary = claim_processor.get_policy_summary()
        if "error" in summary:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=summary["error"],
            )
        return summary
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get policy summary: {str(e)}",
        )


@app.post("/rebuild_index", tags=["System"])
async def rebuild_index():
    """Rebuild the semantic search index from policy documents."""
    result = claim_processor.rebuild_index()
    if result.get("status") == "error":
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=result.get("message", "Rebuild failed"),
        )
    return result


@app.get("/search_clauses", tags=["Analysis"])
async def search_clauses(
    query: str = Query(..., description="Search query for policy clauses"),
    top_k: int = Query(default=5, description="Number of top results to return", ge=1, le=20),
    clause_type: Optional[str] = Query(default=None, description="Filter by clause type"),
):
    """Search for relevant policy clauses directly."""
    try:
        claim_query = claim_processor.query_parser.parse_query(query)
        relevant_clauses = claim_processor.semantic_retriever.search_relevant_clauses(claim_query, top_k=top_k)
        if clause_type:
            relevant_clauses = [
                (clause, score) for clause, score in relevant_clauses if clause.clause_type == clause_type
            ]
        return {
            "query": query,
            "parsed_query": claim_query.to_dict(),
            "total_results": len(relevant_clauses),
            "clauses": [
                {
                    "clause": clause.to_dict(),
                    "similarity_score": float(score),
                }
                for clause, score in relevant_clauses
            ],
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to search clauses: {str(e)}",
        )


@app.get("/classify_intent", tags=["Gemini AI"])
async def classify_query_intent(
    query: str = Query(..., description="Query to classify", min_length=3),
):
    """Classify query intent and complexity."""
    if hasattr(claim_processor.query_parser, "classify_query_intent"):
        intent_info = claim_processor.query_parser.classify_query_intent(query)
    else:
        intent_info = {
            "intent": "claim_processing",
            "complexity": "medium",
            "urgency": "normal",
            "requires_human_review": False,
        }
    return {"query": query, "classification": intent_info}


@app.get("/expand_query", tags=["Gemini AI"])
async def expand_query_context(
    query: str = Query(..., description="Query to expand", min_length=3),
):
    """Generate expanded search queries for better semantic retrieval."""
    claim_query = claim_processor.query_parser.parse_query(query)
    if hasattr(claim_processor.query_parser, "expand_query_context"):
        expanded_queries = claim_processor.query_parser.expand_query_context(claim_query)
    else:
        expanded_queries = [
            query,
            f"{claim_query.procedure} coverage eligibility" if claim_query.procedure else query,
        ]
    return {
        "original_query": query,
        "parsed_entities": claim_query.to_dict(),
        "expanded_queries": expanded_queries,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))  # nosec B104 - container hosting
