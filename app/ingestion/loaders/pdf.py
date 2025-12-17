"""PDF document loader."""

import io

from pypdf import PdfReader

from app.ingestion.loaders.base import BaseLoader, LoadedDocument


class PDFLoader(BaseLoader):
    """Loader for PDF documents."""

    def load(self, content: bytes, filename: str) -> LoadedDocument:
        """Load and extract text from PDF."""
        # Create PDF reader from bytes
        pdf_file = io.BytesIO(content)
        reader = PdfReader(pdf_file)

        # Extract text from all pages
        text_parts = []
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)

        # Join all pages with double newline
        full_text = "\n\n".join(text_parts)

        # Clean up common PDF artifacts
        full_text = self._clean_pdf_text(full_text)

        return LoadedDocument(
            content=full_text.strip(),
            filename=filename,
            file_type="pdf",
            metadata={
                "page_count": len(reader.pages),
            },
        )

    def _clean_pdf_text(self, text: str) -> str:
        """Clean common PDF extraction artifacts."""
        # Remove excessive whitespace
        lines = text.split("\n")
        cleaned_lines = []
        
        for line in lines:
            # Strip trailing whitespace
            line = line.rstrip()
            # Skip empty lines if previous line was also empty
            if line or (cleaned_lines and cleaned_lines[-1]):
                cleaned_lines.append(line)

        return "\n".join(cleaned_lines)

    def supported_extensions(self) -> list[str]:
        """Return supported extensions."""
        return [".pdf"]

