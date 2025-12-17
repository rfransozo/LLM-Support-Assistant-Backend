"""HTML document loader."""

import re

from bs4 import BeautifulSoup

from app.ingestion.loaders.base import BaseLoader, LoadedDocument


class HTMLLoader(BaseLoader):
    """Loader for HTML documents."""

    # Tags to remove completely (including content)
    REMOVE_TAGS = ["script", "style", "nav", "footer", "header", "aside", "form"]

    def load(self, content: bytes, filename: str) -> LoadedDocument:
        """Load and extract text from HTML."""
        # Try to decode HTML
        text = None
        for encoding in ["utf-8", "utf-16", "latin-1", "cp1252"]:
            try:
                text = content.decode(encoding)
                break
            except UnicodeDecodeError:
                continue

        if text is None:
            text = content.decode("utf-8", errors="replace")

        # Parse HTML
        soup = BeautifulSoup(text, "lxml")

        # Remove unwanted tags
        for tag in self.REMOVE_TAGS:
            for element in soup.find_all(tag):
                element.decompose()

        # Extract text
        extracted_text = soup.get_text(separator="\n")

        # Clean up the text
        extracted_text = self._clean_html_text(extracted_text)

        # Try to get title
        title = None
        title_tag = soup.find("title")
        if title_tag:
            title = title_tag.get_text().strip()

        return LoadedDocument(
            content=extracted_text.strip(),
            filename=filename,
            file_type="html",
            metadata={
                "title": title,
            },
        )

    def _clean_html_text(self, text: str) -> str:
        """Clean extracted HTML text."""
        # Replace multiple spaces with single space
        text = re.sub(r"[ \t]+", " ", text)

        # Replace multiple newlines with double newline
        text = re.sub(r"\n\s*\n+", "\n\n", text)

        # Strip lines
        lines = [line.strip() for line in text.split("\n")]
        
        # Remove empty lines at start and end
        while lines and not lines[0]:
            lines.pop(0)
        while lines and not lines[-1]:
            lines.pop()

        return "\n".join(lines)

    def supported_extensions(self) -> list[str]:
        """Return supported extensions."""
        return [".html", ".htm"]

