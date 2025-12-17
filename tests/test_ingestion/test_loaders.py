"""Tests for document loaders."""

import pytest

from app.ingestion.loaders.factory import create_loader, get_loader_for_file
from app.ingestion.loaders.html import HTMLLoader
from app.ingestion.loaders.pdf import PDFLoader
from app.ingestion.loaders.text import TextLoader


class TestTextLoader:
    """Tests for TextLoader."""

    def test_load_txt_file(self):
        """Test loading a .txt file."""
        loader = TextLoader()
        content = b"Hello, World!\nThis is a test."
        
        doc = loader.load(content, "test.txt")
        
        assert doc.content == "Hello, World!\nThis is a test."
        assert doc.filename == "test.txt"
        assert doc.file_type == "text"

    def test_load_md_file(self):
        """Test loading a .md file."""
        loader = TextLoader()
        content = b"# Header\n\nSome **markdown** content."
        
        doc = loader.load(content, "readme.md")
        
        assert "# Header" in doc.content
        assert doc.file_type == "markdown"

    def test_load_utf8_content(self):
        """Test loading UTF-8 encoded content."""
        loader = TextLoader()
        content = "Olá, mundo! 你好世界".encode("utf-8")
        
        doc = loader.load(content, "test.txt")
        
        assert "Olá" in doc.content
        assert "你好" in doc.content

    def test_supported_extensions(self):
        """Test supported extensions."""
        loader = TextLoader()
        extensions = loader.supported_extensions()
        
        assert ".txt" in extensions
        assert ".md" in extensions


class TestHTMLLoader:
    """Tests for HTMLLoader."""

    def test_load_simple_html(self):
        """Test loading simple HTML."""
        loader = HTMLLoader()
        content = b"<html><body><p>Hello, World!</p></body></html>"
        
        doc = loader.load(content, "page.html")
        
        assert "Hello, World!" in doc.content
        assert doc.file_type == "html"

    def test_remove_script_tags(self):
        """Test that script tags are removed."""
        loader = HTMLLoader()
        content = b"<html><body><p>Content</p><script>alert('bad');</script></body></html>"
        
        doc = loader.load(content, "page.html")
        
        assert "Content" in doc.content
        assert "alert" not in doc.content

    def test_extract_title(self):
        """Test title extraction."""
        loader = HTMLLoader()
        content = b"<html><head><title>Page Title</title></head><body><p>Content</p></body></html>"
        
        doc = loader.load(content, "page.html")
        
        assert doc.metadata["title"] == "Page Title"


class TestLoaderFactory:
    """Tests for loader factory."""

    def test_create_txt_loader(self):
        """Test creating text loader."""
        loader = create_loader("txt")
        assert isinstance(loader, TextLoader)

    def test_create_md_loader(self):
        """Test creating markdown loader."""
        loader = create_loader("md")
        assert isinstance(loader, TextLoader)

    def test_create_html_loader(self):
        """Test creating HTML loader."""
        loader = create_loader("html")
        assert isinstance(loader, HTMLLoader)

    def test_create_pdf_loader(self):
        """Test creating PDF loader."""
        loader = create_loader("pdf")
        assert isinstance(loader, PDFLoader)

    def test_unsupported_type_raises(self):
        """Test that unsupported type raises ValueError."""
        with pytest.raises(ValueError):
            create_loader("xyz")

    def test_get_loader_for_file(self):
        """Test getting loader by filename."""
        loader = get_loader_for_file("document.txt")
        assert isinstance(loader, TextLoader)

    def test_get_loader_no_extension_raises(self):
        """Test that filename without extension raises ValueError."""
        with pytest.raises(ValueError):
            get_loader_for_file("noextension")

