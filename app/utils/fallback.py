"""Fallback strategies for handling LLM failures."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class FallbackType(Enum):
    """Types of fallback responses."""

    NO_CONTEXT = "no_context"
    LLM_ERROR = "llm_error"
    LLM_TIMEOUT = "llm_timeout"
    RATE_LIMIT = "rate_limit"
    QUERY_TOO_LONG = "query_too_long"


@dataclass
class FallbackResult:
    """Result from a fallback handler."""

    message: str
    fallback_type: FallbackType
    include_chunks: bool = False
    chunks_content: Optional[str] = None


class FallbackHandler:
    """
    Handler for various failure scenarios.
    
    Provides graceful degradation when the LLM is unavailable
    or when no relevant context is found.
    """

    # Default fallback messages
    MESSAGES = {
        FallbackType.NO_CONTEXT: (
            "I couldn't find any relevant information in our documentation "
            "to answer your question. Please try rephrasing your question or "
            "contact our support team for further assistance."
        ),
        FallbackType.LLM_ERROR: (
            "I'm having trouble generating a response right now. "
            "However, I found some potentially relevant information from our documentation "
            "that might help:"
        ),
        FallbackType.LLM_TIMEOUT: (
            "The response is taking longer than expected. "
            "Here's some relevant information I found that might help:"
        ),
        FallbackType.RATE_LIMIT: (
            "We're experiencing high demand right now. "
            "Please try again in a moment. In the meantime, here's some relevant information:"
        ),
        FallbackType.QUERY_TOO_LONG: (
            "Your question is quite long. Please try asking a more specific question. "
            "Here's what I found related to your query:"
        ),
    }

    def handle_no_context(self, query: str) -> FallbackResult:
        """
        Handle case when no relevant context is found.
        
        Args:
            query: Original user query
            
        Returns:
            FallbackResult with appropriate message
        """
        return FallbackResult(
            message=self.MESSAGES[FallbackType.NO_CONTEXT],
            fallback_type=FallbackType.NO_CONTEXT,
            include_chunks=False,
        )

    def handle_llm_error(
        self,
        error: Exception,
        chunks: list,
    ) -> FallbackResult:
        """
        Handle LLM generation errors.
        
        Args:
            error: The exception that occurred
            chunks: Retrieved chunks to include in fallback
            
        Returns:
            FallbackResult with error handling
        """
        # Determine error type
        error_str = str(error).lower()
        
        if "timeout" in error_str or "timed out" in error_str:
            fallback_type = FallbackType.LLM_TIMEOUT
        elif "rate" in error_str or "429" in error_str:
            fallback_type = FallbackType.RATE_LIMIT
        else:
            fallback_type = FallbackType.LLM_ERROR

        # Format chunks content if available
        chunks_content = None
        if chunks:
            chunks_content = self._format_chunks_for_fallback(chunks)

        message = self.MESSAGES[fallback_type]
        if chunks_content:
            message = f"{message}\n\n{chunks_content}"

        return FallbackResult(
            message=message,
            fallback_type=fallback_type,
            include_chunks=bool(chunks),
            chunks_content=chunks_content,
        )

    def handle_query_too_long(
        self,
        query: str,
        max_length: int,
        chunks: list,
    ) -> FallbackResult:
        """
        Handle queries that exceed the maximum length.
        
        Args:
            query: Original query
            max_length: Maximum allowed length
            chunks: Retrieved chunks
            
        Returns:
            FallbackResult with truncation notice
        """
        chunks_content = None
        if chunks:
            chunks_content = self._format_chunks_for_fallback(chunks)

        message = self.MESSAGES[FallbackType.QUERY_TOO_LONG]
        if chunks_content:
            message = f"{message}\n\n{chunks_content}"

        return FallbackResult(
            message=message,
            fallback_type=FallbackType.QUERY_TOO_LONG,
            include_chunks=bool(chunks),
            chunks_content=chunks_content,
        )

    def _format_chunks_for_fallback(
        self,
        chunks: list,
        max_chunks: int = 3,
    ) -> str:
        """
        Format chunks for inclusion in fallback response.
        
        Args:
            chunks: List of RetrievedChunk objects
            max_chunks: Maximum chunks to include
            
        Returns:
            Formatted string of chunk contents
        """
        if not chunks:
            return ""

        parts = []
        for i, chunk in enumerate(chunks[:max_chunks]):
            # Truncate long chunks
            content = chunk.content
            if len(content) > 500:
                content = content[:500] + "..."

            parts.append(f"**Relevant Information {i + 1}:**\n{content}")

        return "\n\n".join(parts)

