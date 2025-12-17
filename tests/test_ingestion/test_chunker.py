"""Tests for text chunker."""

import pytest

from app.ingestion.chunker import TextChunker


@pytest.fixture
def chunker():
    """Create a chunker with small chunk size for testing."""
    return TextChunker(chunk_size=100, chunk_overlap=10)


def test_chunk_empty_text(chunker):
    """Test chunking empty text returns empty list."""
    chunks = chunker.chunk_text("")
    assert chunks == []


def test_chunk_whitespace_text(chunker):
    """Test chunking whitespace-only text returns empty list."""
    chunks = chunker.chunk_text("   \n\n   ")
    assert chunks == []


def test_chunk_single_paragraph(chunker):
    """Test chunking a single short paragraph."""
    text = "This is a short paragraph that should fit in one chunk."
    chunks = chunker.chunk_text(text)
    
    assert len(chunks) >= 1
    assert chunks[0].content == text
    assert chunks[0].index == 0


def test_chunk_multiple_paragraphs(chunker):
    """Test chunking multiple paragraphs."""
    text = """First paragraph with some content.

Second paragraph with different content.

Third paragraph to ensure we have enough text."""
    
    chunks = chunker.chunk_text(text)
    
    assert len(chunks) >= 1
    # Verify all content is captured
    combined = " ".join(c.content for c in chunks)
    assert "First paragraph" in combined
    assert "Second paragraph" in combined
    assert "Third paragraph" in combined


def test_chunk_indices_sequential(chunker):
    """Test that chunk indices are sequential."""
    text = "A" * 500  # Long text to ensure multiple chunks
    chunks = chunker.chunk_text(text)
    
    for i, chunk in enumerate(chunks):
        assert chunk.index == i


def test_count_tokens(chunker):
    """Test token counting."""
    text = "Hello world"
    count = chunker.count_tokens(text)
    
    assert count > 0
    assert isinstance(count, int)

