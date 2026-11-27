"""Universal Document Processor supporting PDF, DOCX, EML, and TXT files."""

from pathlib import Path
from typing import List, Union

from .document_processor import PolicyClause
from .simple_processor import SimpleDocumentProcessor


class UniversalDocumentProcessor(SimpleDocumentProcessor):
    """Universal document processor for insurance policy files."""

    def __init__(self, documents_dir: Union[str, Path] = "."):
        super().__init__(documents_dir)

    def process_document(self, file_path: Union[str, Path]) -> List[PolicyClause]:
        """Process a document file of any supported format and return extracted clauses."""
        return self.process_single_document(file_path)
