"""Document processing package for PDF, DOCX, EML, and TXT documents."""

from .document_processor import InsuranceDocumentProcessor, PolicyClause
from .pdf_processor import PDFProcessor
from .docx_processor import DOCXProcessor, DocxDocumentProcessor
from .email_processor import EmailDocumentProcessor
from .simple_processor import SimpleDocumentProcessor
from .universal_document_processor import UniversalDocumentProcessor

__all__ = [
    "InsuranceDocumentProcessor",
    "PolicyClause",
    "PDFProcessor",
    "DOCXProcessor",
    "DocxDocumentProcessor",
    "EmailDocumentProcessor",
    "SimpleDocumentProcessor",
    "UniversalDocumentProcessor",
]
