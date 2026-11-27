"""Word Document (.docx) processor for Insurance Policy Documents."""

import logging
from pathlib import Path
from typing import Dict, List, Any, Union

try:
    from docx import Document
    DOCX_AVAILABLE = True
except ImportError:
    Document = None
    DOCX_AVAILABLE = False

from .document_processor import PolicyClause, InsuranceDocumentProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocxDocumentProcessor(InsuranceDocumentProcessor):
    """Processes Word (.docx) documents and extracts policy clauses."""

    def __init__(self, documents_dir: Union[str, Path] = "."):
        super().__init__(Path(documents_dir))

    def process_docx_document(self, docx_path: Union[str, Path]) -> List[PolicyClause]:
        """Process a single Word document and extract policy clauses."""
        path = Path(docx_path)
        if not DOCX_AVAILABLE:
            logger.error("python-docx not available. Cannot process Word documents.")
            return []
        try:
            text_content = self._extract_docx_text(path)
            if not text_content:
                return []
            return self._parse_document_structure(text_content, path.name)
        except Exception as e:
            logger.error(f"Error processing Word document {path}: {e}")
            return []

    def process_document(self, docx_path: Union[str, Path]) -> List[PolicyClause]:
        """Alias for process_docx_document."""
        return self.process_docx_document(docx_path)

    def _extract_docx_text(self, docx_path: Path) -> List[Dict[str, Any]]:
        """Extract text from Word document."""
        if not DOCX_AVAILABLE or not docx_path.exists():
            return []
        pages_content: List[Dict[str, Any]] = []
        doc = Document(docx_path)
        full_text: List[str] = []

        for paragraph in doc.paragraphs:
            if paragraph.text and paragraph.text.strip():
                full_text.append(paragraph.text.strip())

        for table in doc.tables:
            for row in table.rows:
                row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_text:
                    full_text.append(" | ".join(row_text))

        combined_text = "\n\n".join(full_text)
        if combined_text.strip():
            chunks = self._split_into_page_chunks(combined_text, chunk_size=2000)
            for page_num, chunk in enumerate(chunks, 1):
                pages_content.append(
                    {
                        "page_number": page_num,
                        "text": self._clean_text(chunk),
                    }
                )
        return pages_content

    def _split_into_page_chunks(self, text: str, chunk_size: int = 2000) -> List[str]:
        if len(text) <= chunk_size:
            return [text]
        chunks: List[str] = []
        paragraphs = text.split("\n\n")
        current_chunk = ""
        for paragraph in paragraphs:
            if len(current_chunk + "\n\n" + paragraph) <= chunk_size:
                current_chunk += ("\n\n" + paragraph) if current_chunk else paragraph
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = paragraph
        if current_chunk:
            chunks.append(current_chunk)
        return chunks


class DOCXProcessor(DocxDocumentProcessor):
    """Alias class for DOCX document processing."""
    pass
