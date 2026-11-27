"""Enhanced Claim Evaluator using Google Gemini AI with rule-based fallback."""

import os
import json
import logging
from typing import Dict, Any, List, Optional, Union

try:
    import google.generativeai as genai
except ImportError:
    genai = None

from .claim_evaluator import ClaimEvaluator, ClaimDecision
from ..query_parsing.query_parser import ClaimQuery, QueryParser
from ..semantic_search.semantic_retriever import SemanticRetriever

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GeminiClaimEvaluator(ClaimEvaluator):
    """Enhanced claim evaluator using Gemini AI with fallback to ClaimEvaluator."""

    def __init__(self, semantic_retriever: Optional[SemanticRetriever] = None):
        super().__init__(semantic_retriever)
        self.model = None
        self._query_parser = QueryParser()

        api_key = os.getenv("GOOGLE_API_KEY")
        if api_key and api_key != "your_gemini_api_key_here" and genai is not None:
            try:
                genai.configure(api_key=api_key)
                self.model = genai.GenerativeModel("gemini-1.5-flash")
            except Exception as e:
                logger.warning(f"Failed to configure Gemini model: {e}")
                self.model = None

    def evaluate_claim(
        self,
        query: Union[ClaimQuery, str],
        clauses: Optional[List[Any]] = None,
    ) -> ClaimDecision:
        """Evaluate claim using Gemini AI with fallback to rule-based ClaimEvaluator."""
        if isinstance(query, str):
            claim_query = self._query_parser.parse_query(query)
        else:
            claim_query = query

        if not self.model:
            return super().evaluate_claim(claim_query)

        try:
            relevant_clauses = self.semantic_retriever.search_relevant_clauses(claim_query, top_k=5)
            clause_text = "\n\n".join(
                f"Clause {i + 1} ({clause.clause_id}): {clause.content}"
                for i, (clause, _) in enumerate(relevant_clauses)
            )

            prompt = f"""
Based on the following insurance policy clauses and patient information, evaluate this insurance claim.

Patient Information:
- Age: {claim_query.age}
- Gender: {claim_query.gender}
- Procedure: {claim_query.procedure}
- Location: {claim_query.location}
- Policy Age (months): {claim_query.policy_age_months}
- Hospital Type: {claim_query.hospital_type}
- Amount Claimed: {claim_query.amount_claimed}

Relevant Policy Clauses:
{clause_text}

Provide your evaluation as a JSON object with:
- decision: "approved" or "rejected"
- amount: approved amount in rupees (or null)
- justification: brief explanation
- confidence: confidence score (0-1)

Return ONLY valid JSON:
"""
            response = self.model.generate_content(prompt)
            response_text = response.text.strip()
            if response_text.startswith("```json"):
                response_text = response_text[7:]
            if response_text.startswith("```"):
                response_text = response_text[3:]
            if response_text.endswith("```"):
                response_text = response_text[:-3]

            json_data = json.loads(response_text.strip())
            mapped_clauses = [
                {
                    "clause_id": clause.clause_id,
                    "title": clause.title,
                    "content": clause.content[:200] + "..." if len(clause.content) > 200 else clause.content,
                    "similarity_score": round(float(score), 3),
                }
                for clause, score in relevant_clauses[:5]
            ]

            return ClaimDecision(
                decision=json_data.get("decision", "rejected"),
                amount=json_data.get("amount"),
                justification=json_data.get("justification", "Unable to evaluate"),
                mapped_clauses=mapped_clauses,
                confidence_score=float(json_data.get("confidence", 0.5)),
                assumptions_used=claim_query.assumptions,
            )
        except Exception as e:
            logger.warning(f"Gemini evaluation failed ({e}); falling back to rule-based evaluation")
            return super().evaluate_claim(claim_query)
