"""Decision Engine for Insurance Claim Evaluation.

Evaluates claim queries against retrieved policy clauses and makes approval/rejection decisions.
"""

import re
import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict

from src.query_parsing.query_parser import ClaimQuery
from src.document_processing.document_processor import PolicyClause
from src.semantic_search.semantic_retriever import SemanticRetriever

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ClaimDecision:
    """Structured representation of a claim decision."""

    decision: str  # "approved", "rejected", "requires_review"
    amount: Optional[float]
    justification: str
    mapped_clauses: List[Dict[str, Any]]
    confidence_score: float
    rejection_reasons: Optional[List[str]] = None
    conditions: Optional[List[str]] = None
    required_documents: Optional[List[str]] = None
    assumptions_used: Optional[List[str]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ClaimEvaluator:
    """Evaluates insurance claims based on policy clauses and business rules."""

    def __init__(self, semantic_retriever: Optional[SemanticRetriever] = None):
        if semantic_retriever is None:
            semantic_retriever = SemanticRetriever()
            semantic_retriever.initialize_index()
        self.retriever = semantic_retriever
        self.semantic_retriever = semantic_retriever

        self.standard_amounts = {
            "knee surgery": 200000,
            "hip replacement": 250000,
            "cataract surgery": 40000,
            "heart surgery": 400000,
            "appendectomy": 80000,
            "gallbladder surgery": 100000,
            "hernia repair": 60000,
            "spinal surgery": 300000,
            "maternity": 50000,
            "icu": 100000,
            "daycare procedure": 50000,
            "dental": 25000,
            "physiotherapy": 15000,
            "diagnostic tests": 20000,
            "accident": 150000,
            "emergency": 150000,
        }

        # Waiting periods in months
        self.waiting_periods = {
            "general": 1,
            "knee surgery": 6,
            "hip replacement": 6,
            "cataract surgery": 12,
            "hernia repair": 12,
            "gallbladder surgery": 12,
            "maternity": 10,
            "diabetes treatment": 36,
            "pre_existing": 36,
        }

        self.age_limits = {
            "min_age": 18,
            "max_age": 75,
            "senior_citizen_age": 60,
            "maternity_max_age": 45,
        }

    def evaluate_claim(self, claim_query: ClaimQuery) -> ClaimDecision:
        """Main method to evaluate a claim query and return a ClaimDecision."""
        relevant_clauses = self.retriever.search_relevant_clauses(claim_query, top_k=8)
        evaluation_results = self._perform_rule_evaluation(claim_query, relevant_clauses)
        return self._make_final_decision(claim_query, relevant_clauses, evaluation_results)

    def _perform_rule_evaluation(
        self,
        claim_query: ClaimQuery,
        relevant_clauses: List[Tuple[PolicyClause, float]],
    ) -> Dict[str, Any]:
        """Perform rule-based evaluation of the claim against policy clauses."""
        results: Dict[str, Any] = {
            "procedure_covered": False,
            "waiting_period_satisfied": True,
            "age_eligible": True,
            "location_covered": True,
            "exclusions_apply": False,
            "pre_auth_required": False,
            "coverage_amount": None,
            "co_payment_percentage": 0,
            "sub_limit_note": None,
            "issues": [],
            "conditions": [],
            "supporting_clauses": [],
            "blocking_clauses": [],
        }

        self._check_procedure_coverage(claim_query, relevant_clauses, results)
        self._check_exclusions(claim_query, relevant_clauses, results)
        self._check_waiting_periods(claim_query, relevant_clauses, results)
        self._check_age_eligibility(claim_query, relevant_clauses, results)
        self._check_location_coverage(claim_query, relevant_clauses, results)
        self._calculate_coverage_amount(claim_query, relevant_clauses, results)
        return results

    def _check_procedure_coverage(
        self,
        claim_query: ClaimQuery,
        relevant_clauses: List[Tuple[PolicyClause, float]],
        results: Dict[str, Any],
    ) -> None:
        if not claim_query.procedure:
            results["issues"].append("Procedure not clearly specified in query")
            return

        proc = claim_query.procedure.lower()

        for clause, score in relevant_clauses:
            content_lower = clause.content.lower()
            if clause.clause_type == "coverage":
                if (
                    clause.procedures_covered
                    and proc in [p.lower() for p in clause.procedures_covered]
                ) or proc in content_lower:
                    results["procedure_covered"] = True
                    results["supporting_clauses"].append((clause, score, "Covers the requested procedure"))
                    if "pre-authorization" in content_lower or "prior approval" in content_lower:
                        results["pre_auth_required"] = True
                        results["conditions"].append("Pre-authorization required before treatment")
                    if "daycare" in proc or "daycare" in content_lower:
                        if "daycare" in proc:
                            results["conditions"].append(
                                "Daycare procedure covered for less than 24 hours hospitalization"
                            )
            elif clause.clause_type == "sub_limit":
                if (
                    clause.procedures_covered
                    and proc in [p.lower() for p in clause.procedures_covered]
                ) or proc in content_lower:
                    results["procedure_covered"] = True
                    results["sub_limit_note"] = "ICU charges are covered with a daily sub-limit of Rs. 5,000 per day"
                    results["conditions"].append(results["sub_limit_note"])
                    results["supporting_clauses"].append((clause, score, "Covered subject to ICU sub-limit"))
            elif clause.clause_type == "co_payment":
                if (
                    clause.procedures_covered
                    and proc in [p.lower() for p in clause.procedures_covered]
                ) or proc in content_lower:
                    results["procedure_covered"] = True
                    results["co_payment_percentage"] = 10
                    results["conditions"].append("Covered subject to 10% co-pay")
                    results["supporting_clauses"].append((clause, score, "Covered with 10% co-pay"))
            elif clause.clause_type == "waiting_period":
                if (
                    clause.procedures_covered
                    and proc in [p.lower() for p in clause.procedures_covered]
                ) or proc in content_lower:
                    results["procedure_covered"] = True
                    results["supporting_clauses"].append((clause, score, "Procedure covered after waiting period"))

        if not results["procedure_covered"] and proc in self.standard_amounts:
            results["procedure_covered"] = True

    def _check_exclusions(
        self,
        claim_query: ClaimQuery,
        relevant_clauses: List[Tuple[PolicyClause, float]],
        results: Dict[str, Any],
    ) -> None:
        query_lower = claim_query.raw_query.lower()
        proc = (claim_query.procedure or "").lower()

        if "cosmetic" in query_lower or proc == "cosmetic surgery":
            results["exclusions_apply"] = True
            results["issues"].append("Cosmetic surgery is excluded under policy exclusions")
        if "experimental" in query_lower or proc == "experimental treatment":
            results["exclusions_apply"] = True
            results["issues"].append(
                "Experimental treatment falls under permanent exclusion and is not covered"
            )

        for clause, score in relevant_clauses:
            if clause.clause_type == "exclusion":
                content_lower = clause.content.lower()
                if proc and (
                    (clause.procedures_covered and proc in [p.lower() for p in clause.procedures_covered])
                    or proc in content_lower
                ):
                    if proc == "dental" and claim_query.urgency == "emergency":
                        continue
                    results["exclusions_apply"] = True
                    if "experimental" in proc or "permanent exclusion" in content_lower:
                        reason = f"Excluded under permanent exclusion ({clause.title})"
                    else:
                        reason = f"Procedure excluded under policy exclusion ({clause.title})"
                    if reason not in results["issues"]:
                        results["issues"].append(reason)
                    results["blocking_clauses"].append((clause, score, "Excludes the requested procedure"))

    def _check_waiting_periods(
        self,
        claim_query: ClaimQuery,
        relevant_clauses: List[Tuple[PolicyClause, float]],
        results: Dict[str, Any],
    ) -> None:
        if claim_query.policy_age_months is None:
            return
        if claim_query.urgency == "emergency":
            return

        policy_months = claim_query.policy_age_months
        proc = (claim_query.procedure or "").lower()

        # Check pre-existing condition waiting period (36 months)
        if claim_query.pre_existing_conditions or proc == "diabetes treatment":
            required_ped_months = self.waiting_periods["pre_existing"]
            if policy_months < required_ped_months:
                results["waiting_period_satisfied"] = False
                results["issues"].append(
                    f"Pre-existing disease waiting period of {required_ped_months} months not satisfied "
                    f"(policy is {policy_months} months old)"
                )
                for clause, score in relevant_clauses:
                    if clause.clause_type == "waiting_period" and "pre-existing" in clause.content.lower():
                        results["blocking_clauses"].append(
                            (clause, score, "Pre-existing condition waiting period not satisfied")
                        )
                return

        required_months = self.waiting_periods.get(proc, self.waiting_periods["general"])
        if policy_months < required_months:
            results["waiting_period_satisfied"] = False
            results["issues"].append(
                f"Waiting period of {required_months} months not satisfied "
                f"(policy is {policy_months} months old)"
            )
            for clause, score in relevant_clauses:
                if clause.clause_type == "waiting_period":
                    results["blocking_clauses"].append(
                        (clause, score, f"Requires {required_months} months waiting period")
                    )

    def _check_age_eligibility(
        self,
        claim_query: ClaimQuery,
        relevant_clauses: List[Tuple[PolicyClause, float]],
        results: Dict[str, Any],
    ) -> None:
        if not claim_query.age:
            return
        age = claim_query.age
        if age < self.age_limits["min_age"]:
            results["age_eligible"] = False
            results["issues"].append(f"Age {age} is below minimum eligible age of {self.age_limits['min_age']}")
        elif age > self.age_limits["max_age"]:
            results["age_eligible"] = False
            results["issues"].append(f"Age {age} exceeds maximum eligible age of {self.age_limits['max_age']}")
        if claim_query.procedure == "maternity" and age > self.age_limits["maternity_max_age"]:
            results["age_eligible"] = False
            results["issues"].append(
                f"Maternity coverage is available up to age {self.age_limits['maternity_max_age']}"
            )
        if age >= self.age_limits["senior_citizen_age"] and results["co_payment_percentage"] == 0:
            results["co_payment_percentage"] = 10
            results["conditions"].append("10% co-pay applicable for senior citizens")

    def _check_location_coverage(
        self,
        claim_query: ClaimQuery,
        relevant_clauses: List[Tuple[PolicyClause, float]],
        results: Dict[str, Any],
    ) -> None:
        if not claim_query.location:
            return
        results["location_covered"] = True

    def _calculate_coverage_amount(
        self,
        claim_query: ClaimQuery,
        relevant_clauses: List[Tuple[PolicyClause, float]],
        results: Dict[str, Any],
    ) -> None:
        if not results["procedure_covered"] or results["exclusions_apply"] or not results["waiting_period_satisfied"]:
            return

        base_amount = None
        for clause, _ in relevant_clauses:
            if clause.amount_limits and clause.clause_type in ("coverage", "sub_limit", "co_payment"):
                amount_match = re.search(r"(\d+(?:,\d+)*)", clause.amount_limits)
                if amount_match:
                    base_amount = float(amount_match.group(1).replace(",", ""))
                    break

        if not base_amount and claim_query.procedure in self.standard_amounts:
            base_amount = float(self.standard_amounts[claim_query.procedure])

        if claim_query.amount_claimed and base_amount:
            base_amount = min(claim_query.amount_claimed, base_amount)
        elif claim_query.amount_claimed:
            base_amount = float(claim_query.amount_claimed)

        if base_amount and results["co_payment_percentage"] > 0:
            co_payment_factor = (100 - results["co_payment_percentage"]) / 100.0
            base_amount = base_amount * co_payment_factor

        results["coverage_amount"] = base_amount

    def _make_final_decision(
        self,
        claim_query: ClaimQuery,
        relevant_clauses: List[Tuple[PolicyClause, float]],
        evaluation_results: Dict[str, Any],
    ) -> ClaimDecision:
        if (
            not evaluation_results["procedure_covered"]
            or not evaluation_results["waiting_period_satisfied"]
            or not evaluation_results["age_eligible"]
            or evaluation_results["exclusions_apply"]
        ):
            decision = "rejected"
            amount = None
        else:
            decision = "approved"
            amount = evaluation_results["coverage_amount"]

        justification = self._build_justification(claim_query, evaluation_results, decision)

        mapped_clauses = []
        all_clause_refs = evaluation_results["supporting_clauses"] + evaluation_results["blocking_clauses"]
        for clause, score, reason in all_clause_refs[:5]:
            mapped_clauses.append(
                {
                    "clause_id": clause.clause_id,
                    "title": clause.title,
                    "content": clause.content[:200] + "..." if len(clause.content) > 200 else clause.content,
                    "section": clause.section,
                    "clause_type": clause.clause_type,
                    "document_source": clause.document_source,
                    "page_number": clause.page_number,
                    "similarity_score": round(float(score), 3),
                    "relevance_reason": reason,
                }
            )

        if not mapped_clauses and relevant_clauses:
            for clause, score in relevant_clauses[:3]:
                mapped_clauses.append(
                    {
                        "clause_id": clause.clause_id,
                        "title": clause.title,
                        "content": clause.content[:200] + "..." if len(clause.content) > 200 else clause.content,
                        "section": clause.section,
                        "clause_type": clause.clause_type,
                        "document_source": clause.document_source,
                        "page_number": clause.page_number,
                        "similarity_score": round(float(score), 3),
                        "relevance_reason": "General policy reference",
                    }
                )

        confidence = self._calculate_decision_confidence(claim_query, evaluation_results, relevant_clauses)
        required_docs = self._determine_required_documents(claim_query, evaluation_results)

        return ClaimDecision(
            decision=decision,
            amount=amount,
            justification=justification,
            mapped_clauses=mapped_clauses,
            confidence_score=confidence,
            rejection_reasons=evaluation_results["issues"] if decision == "rejected" else None,
            conditions=evaluation_results["conditions"] if evaluation_results["conditions"] else None,
            required_documents=required_docs,
            assumptions_used=claim_query.assumptions,
        )

    def _build_justification(
        self, claim_query: ClaimQuery, evaluation_results: Dict[str, Any], decision: str
    ) -> str:
        parts: List[str] = []
        proc = claim_query.procedure or "The requested medical procedure"

        if decision == "approved":
            parts.append(f"Yes, {proc} is covered under the policy.")
            if evaluation_results.get("sub_limit_note"):
                parts.append(evaluation_results["sub_limit_note"] + ".")
            if evaluation_results.get("co_payment_percentage", 0) > 0:
                parts.append(
                    f"A {evaluation_results['co_payment_percentage']}% co-pay applies to this claim."
                )
            if "daycare" in proc.lower():
                parts.append("Daycare procedures requiring less than 24 hours hospitalization are covered.")
            if evaluation_results["coverage_amount"]:
                parts.append(f"Approved coverage amount: Rs. {evaluation_results['coverage_amount']:,.0f}.")
            if claim_query.policy_age_months:
                parts.append(
                    f"The {claim_query.policy_age_months}-month policy duration satisfies the waiting period."
                )
            if claim_query.location:
                parts.append(f"Treatment in {claim_query.location} is eligible across network hospitals.")
        else:
            parts.append(f"Claim for {proc} is rejected.")
            if evaluation_results["issues"]:
                parts.append("Reasons: " + "; ".join(evaluation_results["issues"]) + ".")

        if evaluation_results["supporting_clauses"] or evaluation_results["blocking_clauses"]:
            clause_ids = [
                c.clause_id
                for c, _, _ in (evaluation_results["supporting_clauses"] + evaluation_results["blocking_clauses"])[:3]
            ]
            parts.append(f"Decision based on policy clauses: {', '.join(clause_ids)}.")

        return " ".join(parts)

    def _calculate_decision_confidence(
        self,
        claim_query: ClaimQuery,
        evaluation_results: Dict[str, Any],
        relevant_clauses: List[Tuple[PolicyClause, float]],
    ) -> float:
        confidence = max(claim_query.confidence_score, 0.5)
        if relevant_clauses:
            avg_sim = sum(score for _, score in relevant_clauses[:3]) / min(3, len(relevant_clauses))
            confidence = (confidence + avg_sim) / 2.0
        if evaluation_results["supporting_clauses"] or evaluation_results["blocking_clauses"]:
            confidence = min(confidence + 0.15, 1.0)
        return round(confidence, 3)

    def _determine_required_documents(
        self, claim_query: ClaimQuery, evaluation_results: Dict[str, Any]
    ) -> List[str]:
        docs = [
            "Completed claim form",
            "Original hospital bills and receipts",
            "Discharge summary or medical report",
            "Doctor's prescription and treatment notes",
        ]
        if evaluation_results.get("pre_auth_required"):
            docs.append("Pre-authorization approval form")
        if claim_query.procedure and "surgery" in claim_query.procedure:
            docs.append("Surgical notes and operation theater charges")
        return docs
