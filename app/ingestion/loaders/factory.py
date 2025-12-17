"""Factory for creating document loaders."""

from typing import Optional

from app.ingestion.loaders.base import BaseLoader
from app.ingestion.loaders.html import HTMLLoader
from app.ingestion.loaders.pdf import PDFLoader
from app.ingestion.loaders.text import TextLoader


def create_loader(file_type: str) -> BaseLoader:
    """
    Create a loader for the specified file type.
    
    Args:
        file_type: File type/extension (e.g., 'txt', 'pdf', 'html')
        
    Returns:
        Appropriate loader instance
        
    Raises:
        ValueError: If file type is not supported
    """
    loaders = {
        "txt": TextLoader,
        "md": TextLoader,
        "pdf": PDFLoader,
        "html": HTMLLoader,
        "htm": HTMLLoader,
    }

    file_type = file_type.lower().lstrip(".")
    
    if file_type not in loaders:
        raise ValueError(f"Unsupported file type: {file_type}")

    return loaders[file_type]()


def get_loader_for_file(filename: str) -> BaseLoader:
    """
    Get the appropriate loader for a filename.
    
    Args:
        filename: File name with extension
        
    Returns:
        Appropriate loader instance
        
    Raises:
        ValueError: If file extension is not supported
    """
    if "." not in filename:
        raise ValueError(f"Cannot determine file type: {filename}")

    extension = filename.split(".")[-1].lower()
    return create_loader(extension)

