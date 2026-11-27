"""Email document (.eml, .msg, .txt) processor for Insurance Policy Documents."""

import email
import re
import logging
from email import policy
from pathlib import Path
from typing import Dict, List, Any, Union

from .document_processor import PolicyClause, InsuranceDocumentProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmailDocumentProcessor(InsuranceDocumentProcessor):
    """Processes email files (.eml, .txt) and extracts policy clauses."""

    def __init__(self, documents_dir: Union[str, Path] = "."):
        super().__init__(Path(documents_dir))

    def process_email_document(self, email_path: Union[str, Path]) -> List[PolicyClause]:
        path = Path(email_path)
        try:
            if path.suffix.lower() == ".eml":
                text_content = self._extract_eml_text(path)
            else:
                text_content = self._extract_txt_email(path)
            if not text_content:
                return []
            return self._parse_document_structure(text_content, path.name)
        except Exception as e:
            logger.error(f"Error processing email {path}: {e}")
            return []

    def process_document(self, email_path: Union[str, Path]) -> List[PolicyClause]:
        return self.process_email_document(email_path)

    def _extract_eml_text(self, eml_path: Path) -> List[Dict[str, Any]]:
        with open(eml_path, "rb") as f:
            msg = email.message_from_binary_file(f, policy=policy.default)
        body = self._extract_email_body(msg)
        full_text = f"Subject: {msg.get('Subject', '')}\n\n{body}"
        cleaned = self._clean_text(full_text)
        return [{"page_number": 1, "text": cleaned}] if cleaned else []

    def _extract_txt_email(self, txt_path: Path) -> List[Dict[str, Any]]:
        content = txt_path.read_text(encoding="utf-8", errors="ignore")
        cleaned = self._clean_text(content)
        return [{"page_number": 1, "text": cleaned}] if cleaned else []

    def _extract_email_body(self, msg) -> str:
        body_parts: List[str] = []
        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                if content_type == "text/plain":
                    payload = part.get_payload(decode=True)
                    if payload:
                        body_parts.append(payload.decode("utf-8", errors="ignore"))
                elif content_type == "text/html" and not body_parts:
                    payload = part.get_payload(decode=True)
                    if payload:
                        html_text = re.sub(r"<[^>]+>", " ", payload.decode("utf-8", errors="ignore"))
                        body_parts.append(html_text)
        else:
            payload = msg.get_payload(decode=True)
            if payload:
                body_parts.append(payload.decode("utf-8", errors="ignore"))
        return "\n\n".join(body_parts)
