"""Base loader interface."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class LoadedDocument:
    """A document loaded from a file."""

    content: str
    filename: str
    file_type: str
    metadata: Optional[dict] = None


class BaseLoader(ABC):
    """Abstract base class for document loaders."""

    @abstractmethod
    def load(self, content: bytes, filename: str) -> LoadedDocument:
        """
        Load and extract text from document content.
        
        Args:
            content: Raw file content as bytes
            filename: Original filename
            
        Returns:
            LoadedDocument with extracted text
        """
        pass

    @abstractmethod
    def supported_extensions(self) -> list[str]:
        """Get list of supported file extensions."""
        pass

