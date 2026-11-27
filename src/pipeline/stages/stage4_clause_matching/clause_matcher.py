"""
Stage 4: Clause Matching - Specialized semantic matching for legal and policy documents
"""

import re
import time
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum

from ...core.interfaces import IClauseMatcher, ClauseType
from ...core.models import Clause, ClauseMatch, ProcessingMetadata
from ...core.logging_utils import get_pipeline_logger
from ...core.utils import timing_decorator


class MatchType(Enum):
    """Types of clause matches"""
    EXACT = "exact"
    SEMANTIC = "semantic"
    PARTIAL = "partial"
    CONTEXTUAL = "contextual"


_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "of", "on", "or", "that", "the", "to", "was",
    "what", "when", "where", "which", "who", "will", "with", "under", "does",
}

_CLAUSE_TYPE_MAPPING = {
    "terms": ClauseType.TERMS,
    "term": ClauseType.TERMS,
    "payment": ClauseType.TERMS,
    "termination": ClauseType.TERMS,
    "governing_law": ClauseType.TERMS,
    "conditions": ClauseType.CONDITIONS,
    "condition": ClauseType.CONDITIONS,
    "force_majeure": ClauseType.CONDITIONS,
    "obligations": ClauseType.OBLIGATIONS,
    "obligation": ClauseType.OBLIGATIONS,
    "confidentiality": ClauseType.OBLIGATIONS,
    "compliance": ClauseType.OBLIGATIONS,
    "rights": ClauseType.RIGHTS,
    "right": ClauseType.RIGHTS,
    "intellectual_property": ClauseType.RIGHTS,
    "definitions": ClauseType.DEFINITIONS,
    "definition": ClauseType.DEFINITIONS,
    "penalties": ClauseType.PENALTIES,
    "penalty": ClauseType.PENALTIES,
    "liability": ClauseType.PENALTIES,
    "limitation_of_liability": ClauseType.PENALTIES,
    "indemnification": ClauseType.PENALTIES,
}


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [t for t in tokens if t not in _STOP_WORDS and len(t) > 1]


class ClauseMatcher(IClauseMatcher):
    """
    Specialized semantic matching for legal and policy documents.
    
    Features:
    - Clause type categorization
    - Semantic similarity matching
    - Obligation extraction
    - Relationship identification
    """
    
    def __init__(self, similarity_engine: Any = None):
        self.similarity_engine = similarity_engine
        self.logger = get_pipeline_logger()
        self._known_clauses: List[Clause] = []

    @timing_decorator
    def match_clauses(self, query: str, clauses: List[Clause]) -> List[ClauseMatch]:
        """Match query against clauses using semantic similarity"""
        self.logger.info(f"Matching query against {len(clauses)} clauses")
        self._known_clauses = list(clauses)
        
        if not query or not clauses:
            return []

        matches: List[ClauseMatch] = []
        query_lower = query.lower().strip()
        query_tokens = set(_tokenize(query))
        all_query_words = set(query_lower.split())
        
        for clause in clauses:
            content_lower = (clause.content or "").lower()
            clause_tokens = set(_tokenize(clause.content))
            
            # Meaningful content token overlap + raw word overlap fallback
            common_tokens = query_tokens & clause_tokens
            common_words = all_query_words & set(content_lower.split())
            
            token_score = len(common_tokens) / max(len(query_tokens), 1) if query_tokens else 0.0
            word_score = len(common_words) / max(len(all_query_words), 1) if all_query_words else 0.0
            score = max(token_score, word_score)

            # Boost for exact phrase match
            if len(query_lower) > 3 and query_lower in content_lower:
                score = min(1.0, score + 0.4)
                match_type = MatchType.EXACT.value
            elif len(common_tokens) >= 2 or score >= 0.4:
                match_type = MatchType.SEMANTIC.value
            else:
                match_type = MatchType.PARTIAL.value
            
            if score > 0.1:
                matched_count = max(len(common_tokens), len(common_words))
                matches.append(ClauseMatch(
                    clause=clause,
                    similarity_score=round(float(score), 4),
                    match_type=match_type,
                    explanation=f"Matched {matched_count} relevant terms ({match_type})."
                ))
        
        # Sort by score descending
        matches.sort(key=lambda x: x.similarity_score, reverse=True)
        
        # Assign ranks
        for i, match in enumerate(matches):
            match.rank = i + 1
            
        return matches[:10]

    def find_related_clauses(self, clause: Clause, all_clauses: Optional[List[Clause]] = None) -> List[Clause]:
        """Find clauses related to the given clause via references, section, type, or shared terms"""
        candidates = all_clauses if all_clauses is not None else self._known_clauses
        if not candidates:
            return []

        related: List[Tuple[float, Clause]] = []
        source_tokens = set(_tokenize(clause.content))
        source_refs = {str(r).lower() for r in (clause.references or [])}

        for candidate in candidates:
            if candidate.id == clause.id:
                continue

            score = 0.0
            # Direct reference match
            if source_refs and any(
                ref in (candidate.id or "").lower() or (candidate.section and ref in candidate.section.lower())
                for ref in source_refs
            ):
                score += 0.6

            # Same section
            if clause.section and candidate.section and clause.section == candidate.section:
                score += 0.3

            # Same clause type
            if clause.clause_type and candidate.clause_type == clause.clause_type:
                score += 0.2

            # Content overlap
            cand_tokens = set(_tokenize(candidate.content))
            if source_tokens and cand_tokens:
                overlap = len(source_tokens & cand_tokens) / max(len(source_tokens | cand_tokens), 1)
                score += overlap

            if score >= 0.2:
                related.append((score, candidate))

        related.sort(key=lambda pair: pair[0], reverse=True)
        return [c for _, c in related]

    def categorize_clauses(self, clauses: List[Clause]) -> Dict[ClauseType, List[Clause]]:
        """Categorize clauses by type"""
        self._known_clauses = list(clauses)
        categories: Dict[ClauseType, List[Clause]] = {ct: [] for ct in ClauseType}
        
        for clause in clauses:
            raw_type = (getattr(clause, "clause_type", "") or "").lower().strip()
            mapped = _CLAUSE_TYPE_MAPPING.get(raw_type)
            if mapped is None:
                try:
                    mapped = ClauseType(raw_type)
                except ValueError:
                    mapped = ClauseType.TERMS
            categories[mapped].append(clause)
                
        return categories

    def extract_obligations(self, clauses: List[Clause]) -> List[str]:
        """Extract all obligations from a list of clauses"""
        all_obligations: List[str] = []
        obligation_pattern = re.compile(
            r"([^.;\n]*\b(?:shall|must|will|agrees?\s+to|obligated\s+to|required\s+to)\b[^.;\n]*[.;]?)",
            re.IGNORECASE,
        )
        for clause in clauses:
            if clause.obligations:
                all_obligations.extend(clause.obligations)
            elif clause.content:
                extracted = [m.strip() for m in obligation_pattern.findall(clause.content) if m.strip()]
                all_obligations.extend(extracted)
        return all_obligations
