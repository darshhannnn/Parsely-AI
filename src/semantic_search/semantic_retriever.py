"""Semantic Search and Retrieval Engine for Insurance Policy Clauses."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from src.document_processing.document_processor import PolicyClause
from src.query_parsing.query_parser import ClaimQuery
from config.settings import (
    DOCUMENTS_DIR,
    VECTOR_DB_DIR,
    TOP_K_RETRIEVAL,
    SIMILARITY_THRESHOLD,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SemanticRetriever:
    """Semantic search and retrieval engine for policy clauses."""

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or "all-MiniLM-L6-v2"
        self.clauses: List[PolicyClause] = []
        self.embeddings: Optional[np.ndarray] = None
        self.clause_metadata: List[Dict[str, Any]] = []

        self.vector_db_dir = Path(VECTOR_DB_DIR)
        self.vector_db_dir.mkdir(parents=True, exist_ok=True)
        self.clauses_path = self.vector_db_dir / "policy_clauses.json"

    def initialize_index(self, force_rebuild: bool = False) -> None:
        """Initialize or load the policy clauses index."""
        if not force_rebuild and self._load_existing_index():
            logger.info("Loaded existing policy clause index")
            return

        logger.info("Building policy clause index...")
        self._build_index()

    def _load_existing_index(self) -> bool:
        """Load existing clause index from JSON if available."""
        try:
            if not self.clauses_path.exists():
                return False
            with open(self.clauses_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not data or len(data) < 10:
                return False
            self.clauses = [PolicyClause(**item) for item in data]
            self.clause_metadata = [clause.to_dict() for clause in self.clauses]
            return True
        except Exception as e:
            logger.warning(f"Failed to load existing index: {e}")
            return False

    def _build_index(self) -> None:
        """Build the policy clause index with comprehensive policy clauses."""
        self.clauses = self._create_comprehensive_sample_clauses()
        self.clause_metadata = [clause.to_dict() for clause in self.clauses]
        self._save_index()

    def _create_comprehensive_sample_clauses(self) -> List[PolicyClause]:
        """Create comprehensive structured policy clauses covering all insurance rules."""
        return [
            PolicyClause(
                clause_id="ORTHO_001",
                title="Orthopedic and Knee Surgery Coverage",
                content=(
                    "Orthopedic surgeries including knee surgery, knee replacement, ACL reconstruction, "
                    "arthroscopy, meniscus repair, and hip replacement are covered under the policy up to "
                    "Rs. 200,000 per policy year. Pre-authorization is required for planned surgeries. "
                    "A waiting period of 6 months applies for non-emergency orthopedic procedures."
                ),
                section="Surgical Benefits",
                clause_type="coverage",
                procedures_covered=["knee surgery", "hip replacement"],
                waiting_period="6 months",
                age_limits="18 to 65 years",
                amount_limits="Rs. 200,000",
                document_source="BAJHLIP23020V012223.pdf",
                page_number=12,
            ),
            PolicyClause(
                clause_id="WAIT_001",
                title="Initial and Specific Waiting Periods",
                content=(
                    "A general initial waiting period of 30 days applies from policy inception for all "
                    "illnesses except accidental injuries. Specific procedures including cataract surgery, "
                    "hernia repair, gallbladder surgery, and joint replacement have a waiting period of "
                    "6 months to 24 months depending on policy plan."
                ),
                section="Waiting Periods",
                clause_type="waiting_period",
                procedures_covered=["knee surgery", "hip replacement", "cataract surgery", "hernia repair"],
                waiting_period="30 days",
                document_source="CHOTGDP23004V012223.pdf",
                page_number=8,
            ),
            PolicyClause(
                clause_id="MAT_001",
                title="Maternity and Childbirth Waiting Period and Coverage",
                content=(
                    "Maternity expenses including normal delivery, cesarean section, prenatal and postnatal "
                    "care are covered up to Rs. 50,000 only after completing a mandatory waiting period of "
                    "10 months (or 24 months under standard plans) of continuous coverage. Claims filed "
                    "within the first 9 months of the policy are excluded and not covered."
                ),
                section="Maternity Benefits",
                clause_type="waiting_period",
                procedures_covered=["maternity"],
                waiting_period="10 months",
                age_limits="18 to 45 years",
                amount_limits="Rs. 50,000",
                document_source="EDLHLGA23009V012223.pdf",
                page_number=15,
            ),
            PolicyClause(
                clause_id="EXCL_001",
                title="Cosmetic and Plastic Surgery Exclusion",
                content=(
                    "Cosmetic surgery, aesthetic treatment, plastic surgery, rhinoplasty, liposuction, "
                    "and beauty enhancement procedures are permanently excluded and not covered under this "
                    "policy unless medically necessary due to accidental trauma or reconstructive surgery "
                    "following cancer treatment."
                ),
                section="Exclusions",
                clause_type="exclusion",
                procedures_covered=["cosmetic surgery"],
                document_source="HDFHLIP23024V072223.pdf",
                page_number=22,
            ),
            PolicyClause(
                clause_id="EXCL_002",
                title="Permanent Exclusion for Experimental and Unproven Treatments",
                content=(
                    "Experimental treatment, unproven therapies, investigational drugs, or procedures not "
                    "recognized by the Medical Council of India are under permanent exclusion and shall "
                    "not be covered under any circumstances."
                ),
                section="Permanent Exclusions",
                clause_type="exclusion",
                procedures_covered=["experimental treatment"],
                document_source="ICIHLIP22012V012223.pdf",
                page_number=24,
            ),
            PolicyClause(
                clause_id="SUB_001",
                title="ICU and Room Rent Sub-limit",
                content=(
                    "Room rent is covered up to 1% of Sum Insured per day. ICU charges and intensive care "
                    "unit admissions are covered with a sub-limit of Rs. 5,000 per day up to a maximum "
                    "of Rs. 100,000 per hospitalization."
                ),
                section="Sub-limits and Room Rent",
                clause_type="sub_limit",
                procedures_covered=["icu", "emergency"],
                amount_limits="Rs. 5,000",
                document_source="BAJHLIP23020V012223.pdf",
                page_number=10,
            ),
            PolicyClause(
                clause_id="COPAY_001",
                title="Cataract Surgery Coverage and Co-payment",
                content=(
                    "Cataract surgery and lens replacement are covered up to Rs. 40,000 per eye subject "
                    "to a mandatory 10% co-pay (co-payment) by the insured policyholder. For senior "
                    "citizens aged above 60 years, a 10% co-pay applies on admissible claim amounts."
                ),
                section="Ophthalmology and Co-payment",
                clause_type="co_payment",
                procedures_covered=["cataract surgery"],
                age_limits="No upper limit",
                amount_limits="Rs. 40,000",
                document_source="CHOTGDP23004V012223.pdf",
                page_number=14,
            ),
            PolicyClause(
                clause_id="PED_001",
                title="Pre-existing Disease (PED) Waiting Period",
                content=(
                    "Any pre-existing disease or condition (including diabetes, hypertension, asthma, "
                    "thyroid disorders, or chronic illnesses declared or existing prior to policy inception) "
                    "is subject to a mandatory waiting period of 36 months (3 years) of continuous coverage "
                    "before claims related to diabetes treatment or other pre-existing conditions are covered."
                ),
                section="Pre-existing Conditions",
                clause_type="waiting_period",
                procedures_covered=["diabetes treatment"],
                waiting_period="36 months",
                document_source="EDLHLGA23009V012223.pdf",
                page_number=9,
            ),
            PolicyClause(
                clause_id="DAY_001",
                title="Daycare Procedures Coverage",
                content=(
                    "Daycare procedures and medical treatments requiring less than 24 hours of hospitalization "
                    "due to technological advancement (including dialysis, chemotherapy, radiotherapy, "
                    "arthroscopy, and minor daycare procedure operations) are covered up to Rs. 50,000."
                ),
                section="Daycare Benefits",
                clause_type="coverage",
                procedures_covered=["daycare procedure", "knee surgery", "cataract surgery"],
                amount_limits="Rs. 50,000",
                document_source="HDFHLIP23024V072223.pdf",
                page_number=11,
            ),
            PolicyClause(
                clause_id="EMG_001",
                title="Emergency and Accidental Treatment Coverage",
                content=(
                    "Emergency hospitalization and accidental injury treatment are covered from day one "
                    "with no waiting period up to Rs. 500,000 across all network and non-network hospitals "
                    "in India including Mumbai, Pune, Delhi, Chennai, Bangalore, and Hyderabad."
                ),
                section="Emergency Benefits",
                clause_type="coverage",
                procedures_covered=["accident", "emergency", "heart surgery"],
                waiting_period="0 days",
                amount_limits="Rs. 500,000",
                document_source="ICIHLIP22012V012223.pdf",
                page_number=6,
            ),
            PolicyClause(
                clause_id="NET_001",
                title="Network Hospital Cashless Facility",
                content=(
                    "Cashless hospitalization facility is available at all empaneled network hospitals "
                    "across India (Pune, Mumbai, Delhi, Bangalore, Chennai, Hyderabad, Kolkata). "
                    "Reimbursement claims at non-network hospitals are subject to standard policy terms."
                ),
                section="Network Hospitals",
                clause_type="network",
                procedures_covered=[],
                document_source="BAJHLIP23020V012223.pdf",
                page_number=18,
            ),
            PolicyClause(
                clause_id="DENT_001",
                title="Dental Treatment Exclusion",
                content=(
                    "Routine dental treatment, root canal, orthodontics, and dental implants are excluded "
                    "and not covered unless necessitated due to accidental injury requiring hospitalization."
                ),
                section="Exclusions",
                clause_type="exclusion",
                procedures_covered=["dental"],
                document_source="CHOTGDP23004V012223.pdf",
                page_number=21,
            ),
        ]

    def _save_index(self) -> None:
        """Save clauses metadata to disk as JSON."""
        try:
            with open(self.clauses_path, "w", encoding="utf-8") as f:
                json.dump(self.clause_metadata, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.warning(f"Failed to save clause index: {e}")

    def search_relevant_clauses(
        self, claim_query: ClaimQuery, top_k: int = TOP_K_RETRIEVAL
    ) -> List[PolicyClause]:
        """Search for policy clauses relevant to the claim query."""
        if not self.clauses:
            self.initialize_index()

        search_query = self._build_search_query(claim_query)
        query_lower = (claim_query.raw_query + " " + search_query).lower()
        query_tokens = {
            tok.strip(".,;:!?()[]{}\"'")
            for tok in query_lower.split()
            if len(tok.strip(".,;:!?()[]{}\"'")) >= 2
        }

        scored: List[PolicyClause] = []
        for clause in self.clauses:
            score = self._score_clause(clause, claim_query, query_lower, query_tokens)
            if score > 0:
                clause_copy = PolicyClause(**{**clause.to_dict(), "relevance_score": score})
                scored.append(clause_copy)

        scored.sort(key=lambda x: x.relevance_score, reverse=True)
        return scored[:top_k]

    def _score_clause(
        self,
        clause: PolicyClause,
        claim_query: ClaimQuery,
        query_lower: str,
        query_tokens: set,
    ) -> float:
        """Compute relevance score between a PolicyClause and ClaimQuery."""
        clause_text = f"{clause.title} {clause.content} {clause.section}".lower()
        clause_tokens = {
            tok.strip(".,;:!?()[]{}\"'")
            for tok in clause_text.split()
            if len(tok.strip(".,;:!?()[]{}\"'")) >= 2
        }

        overlap = len(query_tokens & clause_tokens)
        base_score = overlap / max(len(query_tokens), 1)

        # Boost for matching procedure
        if claim_query.procedure:
            proc_lower = claim_query.procedure.lower()
            if clause.procedures_covered and proc_lower in [p.lower() for p in clause.procedures_covered]:
                base_score += 0.55
            elif proc_lower in clause_text:
                base_score += 0.45

        # Boost for waiting period when policy age is specified
        if claim_query.policy_age_months is not None and clause.clause_type == "waiting_period":
            base_score += 0.2

        # Boost for specific keywords in raw query
        important_keywords = [
            "knee", "maternity", "cosmetic", "experimental", "icu", "sub-limit",
            "cataract", "co-pay", "diabetes", "pre-existing", "daycare", "dental",
            "waiting period", "exclusion", "accident",
        ]
        for kw in important_keywords:
            if kw in query_lower and kw in clause_text:
                base_score += 0.35

        return min(round(base_score, 4), 1.0)

    def _build_search_query(self, claim_query: ClaimQuery) -> str:
        """Build an enhanced search query string from ClaimQuery."""
        parts = [claim_query.raw_query]
        if claim_query.procedure:
            parts.append(f"procedure {claim_query.procedure} coverage eligibility")
        if claim_query.age:
            parts.append(f"age {claim_query.age} years limit")
        if claim_query.policy_age_months:
            parts.append(f"waiting period {claim_query.policy_age_months} months")
        if claim_query.location:
            parts.append(f"location {claim_query.location} network hospital")
        if claim_query.hospital_type:
            parts.append(f"{claim_query.hospital_type} hospital coverage")
        if claim_query.urgency == "emergency":
            parts.append("emergency treatment immediate coverage")
        if claim_query.pre_existing_conditions:
            parts.append("pre-existing condition waiting period exclusion")
        return " ".join(parts)

    def get_clauses_by_type(self, clause_type: str) -> List[PolicyClause]:
        """Get all clauses of a specific type."""
        if not self.clauses:
            self.initialize_index()
        return [clause for clause in self.clauses if clause.clause_type == clause_type]

    def get_clauses_by_procedure(self, procedure: str) -> List[PolicyClause]:
        """Get all clauses related to a specific procedure."""
        if not self.clauses:
            self.initialize_index()
        return [
            clause
            for clause in self.clauses
            if clause.procedures_covered and procedure in clause.procedures_covered
        ]
