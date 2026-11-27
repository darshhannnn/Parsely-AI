"""PDF document processor wrapper."""

from pathlib import Path
from typing import List, Union
from .document_processor import InsuranceDocumentProcessor, PolicyClause


class PDFProcessor:
    """Processes PDF files into PolicyClause objects."""

    def __init__(self, documents_dir: Union[str, Path] = "."):
        self._processor = InsuranceDocumentProcessor(Path(documents_dir))

    def process_document(self, file_path: Union[str, Path]) -> List[PolicyClause]:
        return self._processor.process_document(Path(file_path))

    def extract_text(self, file_path: Union[str, Path]) -> str:
        pages = self._processor._extract_pdf_text(Path(file_path))
        return "\n\n".join(p["text"] for p in pages)
