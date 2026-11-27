"""Insurance Document Processor for PDF policy documents."""

import re
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict

try:
    import PyPDF2
except ImportError:
    PyPDF2 = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PolicyClause:
    """Represents a single policy clause or section."""

    clause_id: str
    title: str
    content: str
    section: str
    subsection: Optional[str] = None
    clause_type: Optional[str] = None
    procedures_covered: Optional[List[str]] = None
    waiting_period: Optional[str] = None
    age_limits: Optional[str] = None
    amount_limits: Optional[str] = None
    document_source: Optional[str] = None
    page_number: Optional[int] = None
    relevance_score: float = 0.0

    @property
    def text(self) -> str:
        """Backward-compatible alias for content."""
        return self.content

    def __iter__(self):
        """Allow unpacking as (PolicyClause, relevance_score)."""
        yield self
        yield self.relevance_score

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class InsuranceDocumentProcessor:
    """Processes insurance policy PDFs and extracts structured clauses."""

    def __init__(self, documents_dir: Path):
        self.documents_dir = Path(documents_dir)
        self.clause_patterns = {
            "section_header": r"^(?:\d+\.?\d*\s+)?([A-Z][A-Z\s&-]+)(?:\s*:|\s*$)",
            "clause_number": r"^(\d+(?:\.\d+)*)\s+(.+)",
            "waiting_period": r"(?:waiting\s+period|wait\s+for)\s*:?\s*(\d+\s*(?:days?|months?|years?))",
            "age_limit": r"(?:age\s+limit|aged?\s+between|minimum\s+age|maximum\s+age)\s*:?\s*(\d+(?:\s*to\s*\d+)?\s*years?)",
            "amount_limit": r"(?:up\s+to|maximum\s+of|limit\s+of|sum\s+insured)\s*(?:Rs\.?|INR|₹)\s*(\d+(?:,\d+)*(?:\.\d+)?(?:\s*(?:lakh|crore)s?)?)",
        }

        self.clause_type_keywords = {
            "coverage": ["covered", "eligible", "benefits", "treatment", "hospitalization", "medical expenses"],
            "exclusion": ["excluded", "not covered", "exceptions", "limitations", "shall not be liable"],
            "waiting_period": ["waiting period", "commencement", "effective after", "initial waiting"],
            "sub_limit": ["sub-limit", "maximum payable", "ceiling", "cap on", "per day limit"],
            "co_payment": ["co-payment", "co-pay", "deductible", "shared cost", "percentage payable"],
            "pre_authorization": ["pre-authorization", "cashless", "prior approval", "intimation"],
            "network": ["network hospital", "empaneled", "cashless facility", "reimbursement"],
        }

        self.procedure_keywords = {
            "knee surgery": ["knee", "orthopedic", "arthroscopy", "joint replacement", "ligament", "meniscus"],
            "hip replacement": ["hip replacement", "hip arthroplasty", "joint replacement"],
            "cataract surgery": ["cataract", "eye surgery", "ophthalmology", "lens implant"],
            "heart surgery": ["cardiac", "heart", "coronary", "bypass", "angioplasty", "valve"],
            "maternity": ["maternity", "pregnancy", "delivery", "childbirth", "newborn", "prenatal"],
            "dental": ["dental", "oral", "tooth", "orthodontic"],
            "emergency": ["emergency", "accident", "trauma", "ambulance", "critical care"],
            "diagnostic": ["diagnostic", "investigation", "pathology", "radiology", "imaging"],
        }

    def process_all_documents(self) -> List[PolicyClause]:
        """Process all PDF documents in the documents directory."""
        all_clauses: List[PolicyClause] = []
        if not self.documents_dir.exists():
            logger.warning(f"Documents directory not found: {self.documents_dir}")
            return all_clauses

        for pdf_file in sorted(self.documents_dir.glob("*.pdf")):
            try:
                clauses = self.process_document(pdf_file)
                all_clauses.extend(clauses)
            except Exception as e:
                logger.error(f"Error processing {pdf_file.name}: {e}")
        return all_clauses

    def process_document(self, pdf_path: Path) -> List[PolicyClause]:
        """Process a single PDF document and extract policy clauses."""
        text_content = self._extract_pdf_text(Path(pdf_path))
        if not text_content:
            return []
        return self._parse_document_structure(text_content, Path(pdf_path).name)

    def _extract_pdf_text(self, pdf_path: Path) -> List[Dict[str, Any]]:
        """Extract text from PDF with page numbers."""
        pages_content: List[Dict[str, Any]] = []
        if PyPDF2 is None or not pdf_path.exists():
            return pages_content
        try:
            with open(pdf_path, "rb") as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num, page in enumerate(pdf_reader.pages, 1):
                    text = page.extract_text()
                    if text and text.strip():
                        pages_content.append(
                            {
                                "page_number": page_num,
                                "text": self._clean_text(text),
                            }
                        )
        except Exception as e:
            logger.error(f"Error reading PDF {pdf_path}: {e}")
        return pages_content

    def _clean_text(self, text: str) -> str:
        """Clean and normalize extracted text."""
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"Page\s+\d+\s+of\s+\d+", "", text, flags=re.IGNORECASE)
        return text.strip()

    def _parse_document_structure(self, pages_content: List[Dict[str, Any]], doc_name: str) -> List[PolicyClause]:
        """Parse document structure into PolicyClause instances."""
        clauses: List[PolicyClause] = []
        current_section = "General"
        clause_counter = 1

        for page_info in pages_content:
            page_num = page_info["page_number"]
            text = page_info["text"]
            paragraphs = self._split_into_paragraphs(text)
            for paragraph in paragraphs:
                if len(paragraph.strip()) < 30:
                    continue
                section_match = re.match(self.clause_patterns["section_header"], paragraph)
                if section_match and len(paragraph) < 100:
                    current_section = section_match.group(1).strip()
                    continue

                clause_id = f"{Path(doc_name).stem}_{clause_counter:03d}"
                clause = self._create_policy_clause(
                    clause_id=clause_id,
                    content=paragraph,
                    section=current_section,
                    doc_name=doc_name,
                    page_num=page_num,
                )
                if clause:
                    clauses.append(clause)
                    clause_counter += 1
        return clauses

    def _split_into_paragraphs(self, text: str) -> List[str]:
        """Split text into meaningful paragraphs."""
        paragraphs = re.split(r"(?:\n\s*\n|\.\s+(?=[A-Z0-9]))", text)
        result: List[str] = []
        for para in paragraphs:
            para = para.strip()
            if len(para) <= 800:
                result.append(para)
            else:
                sentences = re.split(r"(?<=[.!?])\s+", para)
                chunk = ""
                for sentence in sentences:
                    if len(chunk + " " + sentence) <= 600:
                        chunk += (" " + sentence) if chunk else sentence
                    else:
                        if chunk:
                            result.append(chunk)
                        chunk = sentence
                if chunk:
                    result.append(chunk)
        return result

    def _create_policy_clause(
        self, clause_id: str, content: str, section: str, doc_name: str, page_num: int
    ) -> Optional[PolicyClause]:
        """Create a PolicyClause object from text content."""
        if len(content.strip()) < 30:
            return None
        title = self._extract_title(content)
        clause_type = self._classify_clause_type(content)
        procedures = self._identify_procedures(content)
        waiting_period = self._extract_pattern(content, "waiting_period")
        age_limits = self._extract_pattern(content, "age_limit")
        amount_limits = self._extract_pattern(content, "amount_limit")

        return PolicyClause(
            clause_id=clause_id,
            title=title,
            content=content,
            section=section,
            clause_type=clause_type,
            procedures_covered=procedures,
            waiting_period=waiting_period,
            age_limits=age_limits,
            amount_limits=amount_limits,
            document_source=doc_name,
            page_number=page_num,
        )

    def _extract_title(self, content: str) -> str:
        first_sentence = content.split(".")[0].strip()
        if len(first_sentence) > 80:
            words = first_sentence.split()[:12]
            return " ".join(words) + "..."
        return first_sentence

    def _classify_clause_type(self, content: str) -> str:
        content_lower = content.lower()
        type_scores: Dict[str, int] = {}
        for clause_type, keywords in self.clause_type_keywords.items():
            score = sum(1 for kw in keywords if kw in content_lower)
            if score > 0:
                type_scores[clause_type] = score
        if type_scores:
            return max(type_scores, key=type_scores.get)
        return "general"

    def _identify_procedures(self, content: str) -> List[str]:
        content_lower = content.lower()
        identified = []
        for procedure, keywords in self.procedure_keywords.items():
            if any(keyword in content_lower for keyword in keywords):
                identified.append(procedure)
        return identified

    def _extract_pattern(self, content: str, pattern_name: str) -> Optional[str]:
        if pattern_name not in self.clause_patterns:
            return None
        match = re.search(self.clause_patterns[pattern_name], content, re.IGNORECASE)
        return match.group(1) if match else None
