"""
Stage 2: LLM Parser - Intelligent content parsing and structuring
"""

import time
from datetime import datetime
from typing import List, Dict, Any, Optional, Union
import asyncio

from ...core.interfaces import ILLMParser, DocumentType
from ...core.models import ExtractedContent, ParsedContent, ContentChunk as CoreContentChunk, Clause, ProcessingMetadata
from ...core.logging_utils import get_pipeline_logger
from ...core.utils import timing_decorator, generate_correlation_id
from .llm_integration import LLMManager, LLMRequest
from .content_chunker import IntelligentContentChunker, ChunkingConfig, ContentChunk
from .clause_identifier import ClauseStructureIdentifier, IdentifiedClause, DocumentStructure
from .prompt_templates import PromptTemplateManager, PromptType
from .response_parser import LLMResponseParser, ResponseFormat


class Stage2LLMParser(ILLMParser):
    """
    Orchestrates the LLM parsing stage of the pipeline.
    
    Responsibilities:
    1. Document structure analysis
    2. Semantic content chunking
    3. Legal/Policy clause identification
    4. Relationship mapping between clauses
    """
    
    def __init__(self, llm_manager: Optional[LLMManager] = None, chunking_config: Optional[ChunkingConfig] = None):
        self.llm_manager = llm_manager
        self.logger = get_pipeline_logger()
        if chunking_config is None:
            # Default to non-LLM semantic boundary chunking when no real LLM key is configured
            use_llm_boundaries = bool(
                llm_manager
                and getattr(llm_manager, "primary_config", None)
                and getattr(llm_manager.primary_config, "api_key", "") not in ("", "test-key")
            )
            chunking_config = ChunkingConfig(use_llm_for_semantic_boundaries=use_llm_boundaries)
        self.chunking_config = chunking_config
        self.chunker = IntelligentContentChunker(self.chunking_config, llm_manager)
        # Only pass llm_manager to ClauseStructureIdentifier if a real API key is configured
        clause_llm = (
            llm_manager
            if (
                llm_manager
                and getattr(llm_manager, "primary_config", None)
                and getattr(llm_manager.primary_config, "api_key", "") not in ("", "test-key")
            )
            else None
        )
        self.clause_identifier = ClauseStructureIdentifier(clause_llm)
        self.prompt_manager = PromptTemplateManager()
        self.response_parser = LLMResponseParser()

    @timing_decorator
    def parse_content(self, content: ExtractedContent) -> ParsedContent:
        """Parse content using LLM for structure understanding"""
        self.logger.info(f"Starting LLM parsing for document {content.document_id}")
        start_time = time.time()
        start_dt = datetime.now()

        # Step 1 & 2: Analyze document structure and identify clauses in a single pass
        text = (content.text_content or "").strip()
        if text:
            doc_structure = self.clause_identifier.identify_clauses_and_structure(
                text, content.document_id or "doc"
            )
            structure_info = self._format_structure_info(doc_structure)
            clauses = self._convert_identified_clauses(doc_structure.clauses)
        else:
            structure_info = {"title": None, "sections": [], "metadata": {}}
            clauses = []

        # Step 3: Create semantic chunks
        chunks = self.create_chunks(content)
        
        processing_time = (time.time() - start_time) * 1000
        end_dt = datetime.now()
        
        metadata = ProcessingMetadata(
            correlation_id=generate_correlation_id(),
            start_time=start_dt,
            end_time=end_dt,
            total_duration_ms=processing_time,
            stage_durations={"Stage 2: LLM Parser": processing_time},
            document_info={
                "document_id": content.document_id,
                "document_type": content.document_type,
                "clause_count": len(clauses),
                "chunk_count": len(chunks),
                "structure_elements": len(structure_info.get("sections", [])),
            },
        )
        
        summary = (content.text_content or "")[:200].strip()
        key_topics = list({c.clause_type for c in clauses if c.clause_type})
        
        return ParsedContent(
            document_id=content.document_id,
            structured_content=structure_info,
            identified_sections=structure_info.get("sections", []),
            document_summary=summary,
            key_topics=key_topics,
            parsing_confidence=0.9,
            chunks=chunks,
            clauses=clauses,
            structured_data=structure_info,
            metadata=metadata,
        )

    def create_chunks(self, content: Union[ExtractedContent, ParsedContent, str]) -> List[ContentChunk]:
        """Create semantic chunks from content"""
        if isinstance(content, ExtractedContent):
            text = content.text_content or ""
            doc_id = content.document_id or "doc"
            doc_meta = content.metadata
        elif isinstance(content, ParsedContent):
            if content.chunks:
                return content.chunks
            text = content.structured_content.get("text_content", "") or content.document_summary or ""
            doc_id = content.document_id or "doc"
            doc_meta = None
        else:
            text = str(content or "")
            doc_id = "doc"
            doc_meta = None

        if not text.strip():
            return []

        chunks = self.chunker.chunk_content(text, doc_id, doc_meta)
        return [c for c in chunks if (getattr(c, "content", "") or "").strip()]

    def _format_structure_info(self, doc_structure: DocumentStructure) -> Dict[str, Any]:
        """Convert DocumentStructure sections into serializable structure dictionary."""
        sections = []
        for s in doc_structure.sections:
            if isinstance(s, dict):
                sections.append({
                    "title": s.get("title", ""),
                    "level": s.get("level", 1),
                    "start_index": s.get("line_number", 0),
                    "structure_type": s.get("structure_type", "section"),
                    "numbering": s.get("numbering"),
                })
            else:
                sections.append({
                    "title": getattr(s, "title", ""),
                    "level": getattr(s, "level", 1),
                    "start_index": getattr(s, "start_index", getattr(s, "line_number", 0)),
                })

        return {
            "title": doc_structure.title,
            "sections": sections,
            "metadata": doc_structure.metadata,
        }

    def _convert_identified_clauses(self, identified_clauses: List[IdentifiedClause]) -> List[Clause]:
        """Convert IdentifiedClause objects into core Clause models."""
        clauses = []
        for id_clause in identified_clauses:
            section_name = (
                id_clause.section_path[0]
                if id_clause.section_path
                else (id_clause.title or id_clause.metadata.get("section_title", ""))
            )
            clauses.append(Clause(
                id=id_clause.id,
                content=id_clause.content,
                clause_type=id_clause.clause_type.value,
                obligations=list(id_clause.obligations),
                conditions=list(id_clause.conditions),
                references=list(id_clause.references),
                confidence=id_clause.confidence,
                document_id=id_clause.document_id,
                page_number=id_clause.metadata.get("page_number"),
                section=section_name,
            ))
        return clauses

    def extract_structure(self, content: ExtractedContent) -> Dict[str, Any]:
        """Extract document structure (headings, sections, etc.) using LLM and pattern matching"""
        text = (content.text_content or "").strip()
        if not text:
            return {"title": None, "sections": [], "metadata": {}}

        doc_structure = self.clause_identifier.identify_clauses_and_structure(
            text, content.document_id or "doc"
        )
        return self._format_structure_info(doc_structure)

    def identify_clauses(self, content: ExtractedContent) -> List[Clause]:
        """Identify clauses in legal/policy documents"""
        text = (content.text_content or "").strip()
        if not text:
            return []

        doc_structure = self.clause_identifier.identify_clauses_and_structure(
            text, content.document_id or "doc"
        )
        return self._convert_identified_clauses(doc_structure.clauses)

    async def parse_content_async(self, content: ExtractedContent) -> ParsedContent:
        """Asynchronous version of parse_content"""
        return await asyncio.to_thread(self.parse_content, content)
