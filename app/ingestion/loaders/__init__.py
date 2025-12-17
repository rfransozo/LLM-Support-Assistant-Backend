"""Document loaders for various file formats."""

from app.ingestion.loaders.base import BaseLoader
from app.ingestion.loaders.factory import create_loader, get_loader_for_file
from app.ingestion.loaders.html import HTMLLoader
from app.ingestion.loaders.pdf import PDFLoader
from app.ingestion.loaders.text import TextLoader

__all__ = [
    "BaseLoader",
    "TextLoader",
    "PDFLoader",
    "HTMLLoader",
    "create_loader",
    "get_loader_for_file",
]

