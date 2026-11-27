"""Simple multi-format document processor for PDF, DOCX, EML, and TXT files."""

import logging
from pathlib import Path
from typing import List, Union

from .document_processor import PolicyClause, InsuranceDocumentProcessor
from .docx_processor import DocxDocumentProcessor
from .email_processor import EmailDocumentProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SimpleDocumentProcessor:
    """Multi-format document processor supporting PDF, Word, Email, and Text."""

    def __init__(self, documents_dir: Union[str, Path] = "."):
        self.documents_dir = Path(documents_dir)
        self.pdf_processor = InsuranceDocumentProcessor(self.documents_dir)
        self.docx_processor = DocxDocumentProcessor(self.documents_dir)
        self.email_processor = EmailDocumentProcessor(self.documents_dir)

    def process_single_document(self, file_path: Union[str, Path]) -> List[PolicyClause]:
        path = Path(file_path)
        if not path.exists():
            logger.warning(f"Document not found: {path}")
            return []

        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return self.pdf_processor.process_document(path)
        if suffix in (".docx", ".doc"):
            return self.docx_processor.process_docx_document(path)
        if suffix in (".eml", ".msg"):
            return self.email_processor.process_email_document(path)
        if suffix == ".txt":
            return self._process_text_file(path)
        logger.warning(f"Unsupported format: {suffix}")
        return []

    def _process_text_file(self, txt_path: Path) -> List[PolicyClause]:
        content = txt_path.read_text(encoding="utf-8", errors="ignore")
        if not content.strip():
            return []
        pages_content = [{"page_number": 1, "text": self.pdf_processor._clean_text(content)}]
        clauses = self.pdf_processor._parse_document_structure(pages_content, txt_path.name)
        if not clauses and content.strip():
            clauses.append(
                PolicyClause(
                    clause_id=f"{txt_path.stem}_001",
                    title=content.strip().splitlines()[0][:80],
                    content=content.strip(),
                    section="General",
                    clause_type=self.pdf_processor._classify_clause_type(content),
                    procedures_covered=self.pdf_processor._identify_procedures(content),
                    document_source=txt_path.name,
                    page_number=1,
                )
            )
        return clauses
