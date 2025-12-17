"""Text file loader for .txt and .md files."""

from app.ingestion.loaders.base import BaseLoader, LoadedDocument


class TextLoader(BaseLoader):
    """Loader for plain text and markdown files."""

    def load(self, content: bytes, filename: str) -> LoadedDocument:
        """Load text from .txt or .md file."""
        # Try different encodings
        text = None
        for encoding in ["utf-8", "utf-16", "latin-1", "cp1252"]:
            try:
                text = content.decode(encoding)
                break
            except UnicodeDecodeError:
                continue

        if text is None:
            # Fallback: decode with replacement
            text = content.decode("utf-8", errors="replace")

        # Normalize line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Determine file type
        file_ext = filename.split(".")[-1].lower() if "." in filename else "txt"
        file_type = "markdown" if file_ext == "md" else "text"

        return LoadedDocument(
            content=text.strip(),
            filename=filename,
            file_type=file_type,
        )

    def supported_extensions(self) -> list[str]:
        """Return supported extensions."""
        return [".txt", ".md"]

