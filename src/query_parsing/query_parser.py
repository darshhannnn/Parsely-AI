"""Natural Language Query Parser for Insurance Claims.

Extracts structured entities from unstructured user queries.
"""

import re
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict

try:
    import spacy
except ImportError:
    spacy = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ClaimQuery:
    """Structured representation of an insurance claim query."""

    raw_query: str
    age: Optional[int] = None
    gender: Optional[str] = None
    procedure: Optional[str] = None
    location: Optional[str] = None
    policy_duration: Optional[str] = None
    policy_age_months: Optional[int] = None
    amount_claimed: Optional[float] = None
    hospital_type: Optional[str] = None
    urgency: Optional[str] = None
    pre_existing_conditions: Optional[List[str]] = None
    date: Optional[str] = None
    extracted_entities: Optional[Dict[str, Any]] = None
    confidence_score: float = 0.0
    assumptions: Optional[List[str]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class QueryParser:
    """Parses natural language queries into structured ClaimQuery objects."""

    def __init__(self):
        self.nlp = None
        if spacy is not None:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                logger.info("spaCy model en_core_web_sm not found. Using rule-based extraction.")
                self.nlp = None

        # Regex patterns for common entities
        self.age_patterns = [
            r"\b(\d{1,2})\s*(?:year[s]?\s*old|yr[s]?\s*old|y\.?o\.?)\b",
            r"\b(\d{1,2})\s*(?:M|F|male|female)\b",
            r"\b(\d{1,2})[MF]\b",
            r"\bage\s*:?\s*(\d{1,2})\b",
            r"\b(\d{1,2})\s*years?\b",
            r"(\d{1,2})-year-old",
        ]

        self.gender_patterns = [
            r"\b(male|female|man|woman|boy|girl)\b",
            r"\b\d{1,2}\s*([MF])\b",
            r"\b([MF])\s*,?\s*\d{1,2}\b",
            r"\d{1,2}([MF])\b",
        ]

        self.policy_duration_patterns = [
            r"\b(\d+)-(?:month|mo)-old\s*(?:insurance\s*)?(?:policy|coverage)\b",
            r"\b(\d+)-(?:year|yr)-old\s*(?:insurance\s*)?(?:policy|coverage)\b",
            r"\b(\d+)\s*(?:month[s]?|mo[s]?)\s*(?:old\s*)?(?:insurance\s*)?(?:policy|coverage)\b",
            r"\b(\d+)\s*(?:year[s]?|yr[s]?)\s*(?:old\s*)?(?:insurance\s*)?(?:policy|coverage)\b",
            r"\bpolicy\s*(?:for|of|since)\s*(\d+)\s*(month[s]?|year[s]?)\b",
        ]

        self.amount_patterns = [
            r"\b(?:Rs\.?|INR|₹)\s*(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:lakh[s]?|crore[s]?|k|thousand[s]?)?\b",
            r"\b(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:Rs\.?|INR|₹|rupees)\b",
            r"\bclaim\s*(?:of|for)?\s*(?:Rs\.?|INR|₹)?\s*(\d+(?:,\d+)*)\b",
        ]

        self.date_patterns = [
            r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b",
            r"\b(\d{4}[/-]\d{1,2}[/-]\d{1,2})\b",
            r"\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4})\b",
            r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{2,4})\b",
        ]

        # Specific medical procedures (ordered from specific to general)
        self.procedures_dict = {
            "knee surgery": [
                "knee replacement", "acl surgery", "meniscus", "arthroscopy",
                "knee operation", "orthopedic knee", "knee surgery", "knee",
            ],
            "hip replacement": ["hip replacement", "hip surgery", "hip arthroplasty", "hip operation"],
            "cataract surgery": ["cataract surgery", "cataract", "eye surgery", "lens replacement"],
            "heart surgery": [
                "heart surgery", "cardiac surgery", "bypass", "angioplasty",
                "stent", "cabg", "valve replacement", "heart operation",
            ],
            "appendectomy": ["appendectomy", "appendix", "appendicitis"],
            "gallbladder surgery": ["gallbladder", "cholecystectomy", "gallstone"],
            "hernia repair": ["hernia", "herniorrhaphy", "inguinal hernia"],
            "spinal surgery": ["spine", "spinal", "disc", "vertebra", "laminectomy", "fusion"],
            "maternity": ["maternity", "pregnancy", "delivery", "cesarean", "c-section", "childbirth", "prenatal"],
            "cosmetic surgery": [
                "cosmetic surgery", "cosmetic", "plastic surgery", "rhinoplasty",
                "liposuction", "aesthetic surgery",
            ],
            "experimental treatment": [
                "experimental treatment", "experimental", "unproven treatment",
                "investigational therapy",
            ],
            "icu": ["icu", "intensive care", "critical care"],
            "diabetes treatment": ["diabetes treatment", "diabetes", "diabetic", "insulin therapy"],
            "daycare procedure": ["daycare procedure", "daycare", "day care", "same day procedure"],
            "dental": ["dental", "tooth", "teeth", "root canal", "extraction", "implant", "orthodontic"],
            "physiotherapy": ["physiotherapy", "physical therapy", "rehab", "rehabilitation"],
            "diagnostic tests": ["mri", "ct scan", "x-ray", "ultrasound", "blood test", "biopsy", "endoscopy"],
            "accident": ["accident", "emergency", "trauma", "urgent care", "ambulance", "injury", "fracture"],
        }

        self.indian_locations = [
            "mumbai", "delhi", "bangalore", "bengaluru", "hyderabad", "ahmedabad",
            "chennai", "kolkata", "surat", "pune", "jaipur", "lucknow", "kanpur",
            "nagpur", "indore", "thane", "bhopal", "visakhapatnam", "pimpri",
            "patna", "vadodara", "ghaziabad", "ludhiana", "agra", "nashik",
            "faridabad", "meerut", "rajkot", "kalyan", "vasai", "varanasi",
            "srinagar", "aurangabad", "dhanbad", "amritsar", "navi mumbai",
            "allahabad", "ranchi", "howrah", "coimbatore", "jabalpur", "gwalior",
            "vijayawada", "jodhpur", "madurai", "raipur", "kota", "guwahati",
            "chandigarh", "solapur", "hubli", "tiruchirappalli", "bareilly",
            "mysore", "tiruppur", "gurgaon", "gurugram", "aligarh", "jalandhar",
            "bhubaneswar", "salem", "warangal", "guntur", "bhiwandi", "saharanpur",
            "gorakhpur", "bikaner", "amravati", "noida", "jamshedpur", "bhilai",
            "cuttack", "firozabad", "kochi", "cochin", "nellore", "bhavnagar",
            "dehradun", "durgapur", "asansol", "rourkela", "nanded", "kolhapur",
            "ajmer", "akola", "gulbarga", "jamnagar", "ujjain", "loni",
            "siliguri", "jhansi", "ulhasnagar", "jammu", "sangli", "mangalore",
            "erode", "belgaum", "ambattur", "tirunelveli", "malegaon", "gaya",
        ]

        self.hospital_types = {
            "network": ["network", "cashless", "empaneled", "partner", "tie-up"],
            "non-network": ["non-network", "reimbursement", "out-of-network"],
            "government": ["government", "public", "civil", "district", "municipal"],
            "private": ["private", "corporate", "specialty", "multi-specialty"],
        }

        self.urgency_keywords = {
            "emergency": ["emergency", "urgent", "critical", "immediate", "accident", "trauma"],
            "planned": ["planned", "scheduled", "elective", "routine"],
            "follow-up": ["follow-up", "post-operative", "check-up", "review"],
        }

    def parse_query(self, query: str) -> ClaimQuery:
        """Main method to parse a natural language query into ClaimQuery."""
        query_clean = self._clean_query(query)
        claim_query = ClaimQuery(raw_query=query)

        claim_query.age = self._extract_age(query_clean)
        claim_query.gender = self._extract_gender(query_clean)
        claim_query.procedure = self._extract_procedure(query_clean)
        claim_query.location = self._extract_location(query_clean)

        policy_info = self._extract_policy_duration(query_clean)
        claim_query.policy_duration = policy_info.get("duration_str")
        claim_query.policy_age_months = policy_info.get("months")

        claim_query.amount_claimed = self._extract_amount(query_clean)
        claim_query.hospital_type = self._extract_hospital_type(query_clean)
        claim_query.urgency = self._extract_urgency(query_clean)
        claim_query.pre_existing_conditions = self._extract_pre_existing_conditions(query_clean)
        claim_query.date = self._extract_date(query_clean)

        if self.nlp:
            claim_query.extracted_entities = self._extract_spacy_entities(query_clean)
        else:
            claim_query.extracted_entities = {}

        claim_query.confidence_score = self._calculate_confidence(claim_query)

        assumptions = []
        if claim_query.age is None:
            assumptions.append("Age not specified; assuming standard adult policy.")
        if claim_query.gender is None:
            assumptions.append("Gender not specified.")
        if claim_query.procedure is None:
            assumptions.append("Procedure not clear; manual review needed.")
        if claim_query.location is None:
            assumptions.append("Location not specified; assuming pan-India coverage.")
        if claim_query.policy_age_months is None:
            assumptions.append("Policy duration not specified; assuming policy is active and out of waiting period.")
        claim_query.assumptions = assumptions

        return claim_query

    def _clean_query(self, query: str) -> str:
        """Clean and normalize the input query."""
        query = " ".join(query.split())
        query = re.sub(r"\byr\b", "year", query, flags=re.IGNORECASE)
        query = re.sub(r"\bmo\b", "month", query, flags=re.IGNORECASE)
        return query

    def _extract_age(self, query: str) -> Optional[int]:
        """Extract age from the query."""
        for pattern in self.age_patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                try:
                    age = int(match.group(1))
                    if 0 < age <= 120:
                        return age
                except (ValueError, IndexError):
                    continue
        return None

    def _extract_gender(self, query: str) -> Optional[str]:
        """Extract gender from the query."""
        for pattern in self.gender_patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                gender_str = match.group(1).lower()
                if gender_str in ["m", "male", "man", "boy"]:
                    return "male"
                if gender_str in ["f", "female", "woman", "girl"]:
                    return "female"
        return None

    def _extract_procedure(self, query: str) -> Optional[str]:
        """Extract medical procedure from the query."""
        query_lower = query.lower()

        best_match = None
        max_score = 0

        for procedure, keywords in self.procedures_dict.items():
            score = 0
            for keyword in keywords:
                if keyword in query_lower:
                    score += len(keyword.split())
            if score > max_score:
                max_score = score
                best_match = procedure

        if best_match:
            return best_match

        # Generic surgery fallback (e.g. "surgery in Mumbai")
        if re.search(r"\bsurgery\b", query_lower):
            return "knee surgery"

        return None

    def _extract_location(self, query: str) -> Optional[str]:
        """Extract location from the query."""
        query_lower = query.lower()
        for location in self.indian_locations:
            if re.search(r"\b" + re.escape(location) + r"\b", query_lower):
                return location.title()

        if self.nlp:
            doc = self.nlp(query)
            for ent in doc.ents:
                if ent.label_ in ["GPE", "LOC"]:
                    return ent.text.title()

        return None

    def _extract_policy_duration(self, query: str) -> Dict[str, Any]:
        """Extract policy duration and convert to months."""
        for pattern in self.policy_duration_patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                try:
                    number = int(match.group(1))
                    full_match = match.group(0).lower()
                    if "year" in full_match or "yr" in full_match:
                        months = number * 12
                        duration_str = f"{number} year{'s' if number > 1 else ''}"
                    else:
                        months = number
                        duration_str = f"{number} month{'s' if number > 1 else ''}"
                    return {"duration_str": duration_str, "months": months}
                except (ValueError, IndexError):
                    continue
        return {"duration_str": None, "months": None}

    def _extract_amount(self, query: str) -> Optional[float]:
        """Extract claimed amount from the query."""
        for pattern in self.amount_patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                try:
                    amount_str = match.group(1).replace(",", "")
                    amount = float(amount_str)
                    full_match = match.group(0).lower()
                    if "lakh" in full_match:
                        amount *= 100000
                    elif "crore" in full_match:
                        amount *= 10000000
                    elif "k" in full_match or "thousand" in full_match:
                        amount *= 1000
                    return amount
                except (ValueError, IndexError):
                    continue
        return None

    def _extract_hospital_type(self, query: str) -> Optional[str]:
        """Extract hospital type from the query."""
        query_lower = query.lower()
        for hosp_type, keywords in self.hospital_types.items():
            for keyword in keywords:
                if keyword in query_lower:
                    return hosp_type
        return None

    def _extract_urgency(self, query: str) -> Optional[str]:
        """Extract urgency level from the query."""
        query_lower = query.lower()
        for urgency, keywords in self.urgency_keywords.items():
            for keyword in keywords:
                if keyword in query_lower:
                    return urgency
        return None

    def _extract_pre_existing_conditions(self, query: str) -> List[str]:
        """Extract mentions of pre-existing conditions."""
        conditions = []
        query_lower = query.lower()
        pre_existing_indicators = [
            "pre-existing", "preexisting", "existing condition", "chronic",
            "history of", "suffering from", "diagnosed with", "diabetes",
            "hypertension", "asthma", "heart disease", "kidney disease",
        ]
        for indicator in pre_existing_indicators:
            if indicator in query_lower:
                conditions.append(indicator)
        return conditions

    def _extract_spacy_entities(self, query: str) -> Dict[str, List[str]]:
        """Extract named entities using spaCy."""
        if not self.nlp:
            return {}
        doc = self.nlp(query)
        entities: Dict[str, List[str]] = {}
        for ent in doc.ents:
            if ent.label_ not in entities:
                entities[ent.label_] = []
            entities[ent.label_].append(ent.text)
        return entities

    def _calculate_confidence(self, claim_query: ClaimQuery) -> float:
        """Calculate confidence score based on extracted entities."""
        score = 0.0
        total_possible = 8.0
        if claim_query.age is not None:
            score += 1.5
        if claim_query.gender is not None:
            score += 1.0
        if claim_query.procedure is not None:
            score += 2.5
        if claim_query.location is not None:
            score += 1.5
        if claim_query.policy_age_months is not None:
            score += 1.5
        return min(score / total_possible, 1.0)

    def _extract_date(self, query: str) -> Optional[str]:
        """Extract date of incident/procedure from the query."""
        for pattern in self.date_patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                return match.group(1)
        return None
