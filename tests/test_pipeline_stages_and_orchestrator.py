"""Unit tests for Stages 2, 4, 5, 6, DocumentProcessingPipeline, Cache, and Monitoring."""

from datetime import datetime
from unittest.mock import patch

from src.pipeline.core.interfaces import ClauseType, DocumentType
from src.pipeline.core.models import (
    DocumentContent,
    ExtractedContent,
    Clause,
    ContentChunk,
    Evaluation,
    Explanation,
    ProcessingMetadata,
)
from src.pipeline.stages.stage2_llm_parser.llm_parser import Stage2LLMParser
from src.pipeline.stages.stage4_clause_matching.clause_matcher import ClauseMatcher
from src.pipeline.stages.stage5_logic_evaluation.decision_engine import DecisionEngine
from src.pipeline.stages.stage6_json_output import ResponseFormatter
from src.pipeline.pipeline_orchestrator import DocumentProcessingPipeline
from src.pipeline.core.cache import MemoryCacheManager, get_cache_manager
from src.pipeline.core.metrics import MetricsService, get_metrics_service


SAMPLE_POLICY_TEXT = """
1. COVERAGE AND SURGICAL BENEFITS
Knee surgery and orthopedic procedures are covered up to Rs. 200,000 per policy year.
The policyholder must obtain prior approval before scheduled hospitalization.

2. WAITING PERIOD
A waiting period of 30 days applies from the policy commencement date.

3. EXCLUSIONS
Cosmetic surgery and experimental treatments are not covered and are permanently excluded.
"""


def _make_extracted_content(text: str = SAMPLE_POLICY_TEXT) -> ExtractedContent:
    return ExtractedContent(
        document_id="doc_test_1",
        document_type="pdf",
        text_content=text,
        pages=[text],
        sections={"Coverage": "Knee surgery is covered.", "Exclusions": "Cosmetic surgery is excluded."},
        metadata={"format": "pdf"},
    )


def test_stage2_llm_parser_end_to_end():
    parser = Stage2LLMParser()
    extracted = _make_extracted_content()
    parsed = parser.parse_content(extracted)

    assert parsed is not None
    assert len(parsed.chunks) > 0
    assert isinstance(parsed.clauses, list)
    assert isinstance(parsed.structured_data, dict)
    assert "sections" in parsed.structured_data
    assert bool(parsed.metadata.correlation_id)


def test_stage4_clause_matcher():
    matcher = ClauseMatcher()
    clauses = [
        Clause(
            id="c1",
            content="The policyholder shall submit claim documents within 30 days. Knee surgery is covered.",
            clause_type="rights",
            section="Benefits",
            confidence=0.9,
        ),
        Clause(
            id="c2",
            content="Cosmetic surgery shall not be covered under any circumstances.",
            clause_type="penalties",
            section="Exclusions",
            confidence=0.9,
        ),
    ]

    matches = matcher.match_clauses("Is knee surgery covered?", clauses)
    assert len(matches) >= 1
    assert matches[0].clause.id == "c1"

    related = matcher.find_related_clauses(clauses[0], clauses)
    assert all(c.id != "c1" for c in related)

    categorized = matcher.categorize_clauses(clauses)
    assert ClauseType.RIGHTS in categorized
    assert ClauseType.PENALTIES in categorized

    obligations = matcher.extract_obligations(clauses)
    assert len(obligations) >= 1


def test_stage5_decision_engine():
    engine = DecisionEngine()
    chunks = [
        ContentChunk(
            id="chunk_1",
            content="Knee surgery is covered under surgical benefits up to Rs. 200,000.",
            document_id="doc_1",
            section="Surgical Benefits",
            page_number=1,
        )
    ]

    evaluation = engine.evaluate_query("Is knee surgery covered?", chunks)
    assert isinstance(evaluation, Evaluation)
    assert evaluation.confidence > 0
    assert len(evaluation.evidence) == 1

    explanation = engine.generate_explanation(evaluation)
    assert isinstance(explanation, Explanation)
    assert len(explanation.reasoning_chain) > 0

    conflicts = engine.resolve_conflicts([chunks[0]])
    assert "resolved_value" in conflicts


def test_stage6_response_formatter():
    formatter = ResponseFormatter()
    evaluation = Evaluation(
        query="Is knee surgery covered?",
        answer="Yes, knee surgery is covered.",
        confidence=0.9,
        evidence=[],
        reasoning_steps=["Checked coverage section."],
    )
    metadata = ProcessingMetadata(
        correlation_id="test_corr_1",
        start_time=datetime.now(),
        document_info={"url": "https://example.com/policy.pdf"},
    )
    response = formatter.format_response(evaluation)

    assert response.success is True
    assert len(response.results) == 1
    assert formatter.validate_schema(response) is True

    enriched = formatter.include_metadata(response, metadata)
    assert enriched.document_info["url"] == "https://example.com/policy.pdf"

    enriched.results[0]["evidence"] = [{"source": "c1", "relevance": 0.9, "snippet": "x" * 250}]
    optimized = formatter.optimize_response(enriched, max_snippet_chars=50)
    assert optimized.success is True
    assert len(optimized.results[0]["evidence"][0]["snippet"]) == 50
    assert optimized.results[0]["evidence"][0]["snippet"].endswith("...")

    # Schema validator rejects malformed results
    enriched.results = [{"missing_answer": True}]
    assert formatter.validate_schema(enriched) is False


def test_pipeline_orchestrator_end_to_end():
    pipeline = DocumentProcessingPipeline()
    status = pipeline.get_pipeline_status()
    assert status["status"] == "healthy"

    formats = pipeline.get_supported_formats()
    assert DocumentType.PDF in formats

    mock_doc = DocumentContent(
        url="https://example.com/policy.pdf",
        content_type="application/pdf",
        raw_content=SAMPLE_POLICY_TEXT.encode("utf-8"),
    )

    with patch.object(pipeline.downloader, "download_document", return_value=mock_doc), patch.object(
        pipeline.downloader, "extract_content", return_value=_make_extracted_content()
    ), patch.object(pipeline.search_engine, "create_embeddings", return_value=[]):
        result = pipeline.process_document(
            document_url="https://example.com/policy.pdf",
            queries=["Is knee surgery covered?", "What is the waiting period?"],
        )

    assert result.success is True
    assert len(result.results) == 2
    assert result.results[0]["query"] == "Is knee surgery covered?"


def test_memory_cache_and_metrics_service():
    cache = MemoryCacheManager()
    cache.set("k1", {"val": 42}, ttl=60)
    assert cache.get("k1") == {"val": 42}
    cache.set("k_expired", "gone", ttl=1)
    # Force expiry check without sleeping
    val, _ = cache._cache["k_expired"]
    cache._cache["k_expired"] = (val, 0.0)
    assert cache.get("k_expired") is None
    cache.delete("k1")
    assert cache.get("k1") is None
    cache.set("k2", "v2")
    cache.clear()
    assert cache.get("k2") is None

    factory_cache = get_cache_manager()
    assert factory_cache is not None

    metrics = get_metrics_service()
    assert isinstance(metrics, MetricsService)
    metrics.record_processing_start()
    metrics.record_stage_duration("stage1", 0.125)
    metrics.record_llm_usage("gemini", "gemini-1.5-flash", "prompt", 100)
    metrics.record_processing_complete("success", "pdf")


def test_circuit_breaker_raises_typed_open_error_and_clause_analyzer_fails_fast():
    from unittest.mock import MagicMock
    import pytest
    from src.pipeline.core.utils import CircuitBreaker, CircuitBreakerOpenError
    from src.pipeline.stages.stage2_llm_parser.clause_identifier import LLMClauseAnalyzer

    breaker = CircuitBreaker(failure_threshold=2, recovery_timeout=60)

    def always_fail():
        raise RuntimeError("boom")

    for _ in range(2):
        with pytest.raises(RuntimeError):
            breaker.call(always_fail)

    with pytest.raises(CircuitBreakerOpenError):
        breaker.call(always_fail)

    mock_llm = MagicMock()
    mock_llm.generate.side_effect = RuntimeError("invalid key")
    analyzer = LLMClauseAnalyzer(mock_llm, max_consecutive_failures=2)

    for _ in range(5):
        res = analyzer.analyze_clause_content("The insurer shall pay admissible claims within 30 days.")
        assert res["clause_type"] == "other"

    # Must stop calling the LLM after max_consecutive_failures instead of hammering it
    assert mock_llm.generate.call_count == 2
