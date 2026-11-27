"""Main Insurance Claim Processing System.

Integrates query parsing, semantic search, and decision evaluation.
"""

import logging
from datetime import datetime
from typing import Dict, Any, Optional, List

from src.query_parsing.query_parser import QueryParser
from src.query_parsing.gemini_query_parser import GeminiQueryParser
from src.semantic_search.semantic_retriever import SemanticRetriever
from src.decision_engine.claim_evaluator import ClaimEvaluator
from src.decision_engine.gemini_claim_evaluator import GeminiClaimEvaluator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InsuranceClaimProcessor:
    """Main class that orchestrates the complete insurance claim processing pipeline."""

    def __init__(
        self,
        initialize_index: bool = True,
        use_gemini: bool = False,
        gemini_api_key: Optional[str] = None,
    ):
        logger.info("Initializing Insurance Claim Processing System...")
        self.use_gemini = use_gemini

        if use_gemini:
            try:
                self.query_parser = GeminiQueryParser(api_key=gemini_api_key)
            except Exception as e:
                logger.warning(f"Failed to initialize GeminiQueryParser: {e}. Using rule-based QueryParser.")
                self.query_parser = QueryParser()
        else:
            self.query_parser = QueryParser()

        self.semantic_retriever = SemanticRetriever()
        if initialize_index:
            self.semantic_retriever.initialize_index()

        if use_gemini:
            try:
                self.claim_evaluator = GeminiClaimEvaluator(self.semantic_retriever)
            except Exception as e:
                logger.warning(f"Failed to initialize GeminiClaimEvaluator: {e}. Using rule-based ClaimEvaluator.")
                self.claim_evaluator = ClaimEvaluator(self.semantic_retriever)
        else:
            self.claim_evaluator = ClaimEvaluator(self.semantic_retriever)

    def process_claim(self, query: str, include_debug_info: bool = False) -> Dict[str, Any]:
        """Process a natural language insurance claim query and return structured decision."""
        start_time = datetime.now()
        try:
            claim_query = self.query_parser.parse_query(query)
            claim_decision = self.claim_evaluator.evaluate_claim(claim_query)

            response: Dict[str, Any] = {
                "decision": claim_decision.decision,
                "amount": claim_decision.amount,
                "justification": claim_decision.justification,
                "mapped_clauses": [
                    {
                        "clause_id": clause["clause_id"],
                        "title": clause.get("title", ""),
                        "text": clause.get("content", clause.get("text", "")),
                        "section": clause.get("section", "General"),
                        "document_source": clause.get("document_source", ""),
                        "page_number": clause.get("page_number", 1),
                        "relevance_score": clause.get("similarity_score", 0.0),
                        "relevance_reason": clause.get("relevance_reason", ""),
                    }
                    for clause in claim_decision.mapped_clauses
                ],
                "confidence_score": claim_decision.confidence_score,
                "processing_time_ms": int((datetime.now() - start_time).total_seconds() * 1000),
            }

            if claim_decision.rejection_reasons:
                response["rejection_reasons"] = claim_decision.rejection_reasons
            if claim_decision.conditions:
                response["conditions"] = claim_decision.conditions
            if claim_decision.required_documents:
                response["required_documents"] = claim_decision.required_documents
            if include_debug_info:
                response["debug_info"] = {
                    "parsed_query": claim_query.to_dict(),
                    "timestamp": start_time.isoformat(),
                    "total_clauses_in_db": len(self.semantic_retriever.clauses),
                }
            return response
        except Exception as e:
            logger.error(f"Error processing claim: {e}")
            return {
                "decision": "error",
                "amount": None,
                "justification": f"System error occurred while processing claim: {str(e)}",
                "mapped_clauses": [],
                "confidence_score": 0.0,
                "processing_time_ms": int((datetime.now() - start_time).total_seconds() * 1000),
                "error": str(e),
            }

    def batch_process_claims(self, queries: List[str]) -> List[Dict[str, Any]]:
        """Process multiple claim queries in batch."""
        results = []
        for i, query in enumerate(queries):
            result = self.process_claim(query)
            result["batch_index"] = i
            results.append(result)
        return results

    def analyze_query_details(self, query: str) -> Dict[str, Any]:
        """Detailed analysis of a query for debugging and understanding."""
        claim_query = self.query_parser.parse_query(query)
        relevant_clauses = self.semantic_retriever.search_relevant_clauses(claim_query, top_k=10)
        return {
            "raw_query": query,
            "parsed_entities": claim_query.to_dict(),
            "relevant_clauses": [
                {
                    "clause": clause.to_dict(),
                    "similarity_score": float(score),
                }
                for clause, score in relevant_clauses
            ],
            "search_query_used": self.semantic_retriever._build_search_query(claim_query),
        }

    def get_policy_summary(self) -> Dict[str, Any]:
        """Get summary statistics of loaded policy clauses."""
        if not self.semantic_retriever.clauses:
            return {"error": "No policy clauses loaded"}

        clauses = self.semantic_retriever.clauses
        clause_types: Dict[str, int] = {}
        procedures_count: Dict[str, int] = {}
        documents_count: Dict[str, int] = {}

        for clause in clauses:
            ctype = clause.clause_type or "unknown"
            clause_types[ctype] = clause_types.get(ctype, 0) + 1
            if clause.procedures_covered:
                for proc in clause.procedures_covered:
                    procedures_count[proc] = procedures_count.get(proc, 0) + 1
            doc = clause.document_source or "unknown"
            documents_count[doc] = documents_count.get(doc, 0) + 1

        return {
            "total_clauses": len(clauses),
            "clause_types": clause_types,
            "procedures_covered": procedures_count,
            "source_documents": documents_count,
            "embedding_model": self.semantic_retriever.model_name,
        }

    def rebuild_index(self) -> Dict[str, Any]:
        """Rebuild the semantic search index from scratch."""
        try:
            self.semantic_retriever.initialize_index(force_rebuild=True)
            return {
                "status": "success",
                "message": "Index rebuilt successfully",
                "total_clauses": len(self.semantic_retriever.clauses),
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"Failed to rebuild index: {str(e)}",
            }


def process_insurance_claim(query: str, debug: bool = False) -> Dict[str, Any]:
    """Convenience function to process a single insurance claim."""
    processor = InsuranceClaimProcessor()
    return processor.process_claim(query, include_debug_info=debug)
