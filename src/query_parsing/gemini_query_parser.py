"""Enhanced Natural Language Query Parser using Google Gemini."""

import json
import logging
from typing import Dict, List, Optional, Any

try:
    import google.generativeai as genai
except ImportError:
    genai = None

from config.gemini_config import GeminiConfig
from .query_parser import ClaimQuery, QueryParser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GeminiQueryParser(QueryParser):
    """Enhanced query parser using Google Gemini for entity extraction."""

    def __init__(self, api_key: Optional[str] = None):
        super().__init__()
        self.gemini_model = None
        try:
            self.gemini_config = GeminiConfig(api_key=api_key)
            if self.gemini_config.is_configured and genai is not None:
                genai.configure(api_key=self.gemini_config.api_key)
                self.gemini_model = genai.GenerativeModel(
                    model_name=self.gemini_config.model_name,
                    generation_config=self.gemini_config.get_generation_config(),
                    safety_settings=self.gemini_config.get_safety_settings(),
                )
                logger.info("Gemini model initialized successfully")
            else:
                logger.info("Gemini API key not configured; using rule-based query parser fallback")
        except Exception as e:
            logger.warning(f"Failed to initialize Gemini model: {e}. Falling back to rule-based parsing.")
            self.gemini_model = None

    def parse_query(self, query: str) -> ClaimQuery:
        """Parse query using Gemini with fallback to rule-based approach."""
        claim_query = super().parse_query(query)
        if self.gemini_model:
            try:
                gemini_result = self._parse_with_gemini(query)
                if gemini_result:
                    claim_query = self._merge_results(claim_query, gemini_result)
            except Exception as e:
                logger.warning(f"Gemini parsing failed: {e}. Using rule-based result.")
        return claim_query

    def _parse_with_gemini(self, query: str) -> Optional[Dict[str, Any]]:
        """Use Gemini to extract structured information from query."""
        if not self.gemini_model:
            return None
        prompt = f"""
Extract structured insurance claim entities from the query below as JSON:
Query: "{query}"

Return ONLY valid JSON with fields:
age, gender, procedure, location, policy_duration_months, amount_claimed,
hospital_type, urgency, pre_existing_conditions, confidence_explanation.
"""
        response = self.gemini_model.generate_content(prompt)
        if not response or not getattr(response, "text", None):
            return None
        response_text = response.text.strip()
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.startswith("```"):
            response_text = response_text[3:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
        return json.loads(response_text.strip())

    def _merge_results(self, rule_based: ClaimQuery, gemini_result: Dict[str, Any]) -> ClaimQuery:
        """Merge rule-based and Gemini extraction results."""
        if gemini_result.get("age") is not None and rule_based.age is None:
            rule_based.age = gemini_result["age"]
        if gemini_result.get("gender") and rule_based.gender is None:
            rule_based.gender = gemini_result["gender"]
        if gemini_result.get("procedure") and rule_based.procedure is None:
            rule_based.procedure = gemini_result["procedure"]
        if gemini_result.get("location") and rule_based.location is None:
            rule_based.location = gemini_result["location"]
        if gemini_result.get("policy_duration_months") is not None and rule_based.policy_age_months is None:
            months = int(gemini_result["policy_duration_months"])
            rule_based.policy_age_months = months
            rule_based.policy_duration = (
                f"{months} months" if months < 12 else f"{months // 12} year{'s' if months >= 24 else ''}"
            )
        if gemini_result.get("amount_claimed") is not None and rule_based.amount_claimed is None:
            rule_based.amount_claimed = float(gemini_result["amount_claimed"])
        return rule_based

    def classify_query_intent(self, query: str) -> Dict[str, Any]:
        """Classify the intent and complexity of the insurance query."""
        if not self.gemini_model:
            return {
                "intent": "claim_processing",
                "complexity": "medium",
                "urgency": "normal",
                "requires_human_review": False,
                "key_concerns": [],
                "missing_information": [],
            }
        try:
            prompt = f'Classify insurance query intent as JSON for: "{query}"'
            response = self.gemini_model.generate_content(prompt)
            if response and getattr(response, "text", None):
                text = response.text.strip().strip("`")
                if text.startswith("json"):
                    text = text[4:].strip()
                return json.loads(text)
        except Exception as e:
            logger.warning(f"Intent classification failed: {e}")
        return {
            "intent": "claim_processing",
            "complexity": "medium",
            "urgency": "normal",
            "requires_human_review": False,
            "key_concerns": [],
            "missing_information": [],
        }

    def expand_query_context(self, claim_query: ClaimQuery) -> List[str]:
        """Generate expanded search queries for better semantic retrieval."""
        queries = [claim_query.raw_query]
        if claim_query.procedure:
            queries.append(f"{claim_query.procedure} coverage eligibility waiting period")
            queries.append(f"{claim_query.procedure} exclusions sub-limit co-pay")
        if claim_query.policy_age_months is not None and claim_query.policy_age_months < 24:
            queries.append("waiting period new policy pre-existing conditions")
        if claim_query.location:
            queries.append(f"network hospital coverage {claim_query.location}")
        return queries[:5]
