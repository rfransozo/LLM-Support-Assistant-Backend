"""Tests for RAG prompts."""

import pytest

from app.core.rag.prompts import (
    build_system_prompt,
    build_user_prompt,
    format_context_from_chunks,
)


def test_build_system_prompt():
    """Test system prompt generation."""
    prompt = build_system_prompt()
    
    assert isinstance(prompt, str)
    assert len(prompt) > 0
    assert "customer support" in prompt.lower()
    assert "context" in prompt.lower()


def test_build_user_prompt_with_context():
    """Test user prompt with context."""
    query = "How do I reset my password?"
    context = "To reset your password, go to Settings > Security > Reset Password."
    
    prompt = build_user_prompt(query, context)
    
    assert query in prompt
    assert context in prompt
    assert "Context" in prompt


def test_build_user_prompt_without_context():
    """Test user prompt without context."""
    query = "How do I reset my password?"
    context = ""
    
    prompt = build_user_prompt(query, context)
    
    assert query in prompt
    assert "No relevant documentation" in prompt


class MockChunk:
    """Mock chunk for testing."""
    
    def __init__(self, content: str):
        self.content = content


def test_format_context_from_chunks():
    """Test context formatting from chunks."""
    chunks = [
        MockChunk("First chunk content"),
        MockChunk("Second chunk content"),
    ]
    
    context = format_context_from_chunks(chunks)
    
    assert "First chunk content" in context
    assert "Second chunk content" in context
    assert "[Source 1]" in context
    assert "[Source 2]" in context


def test_format_context_empty_chunks():
    """Test context formatting with no chunks."""
    context = format_context_from_chunks([])
    
    assert context == ""

