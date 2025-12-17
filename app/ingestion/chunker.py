"""Text chunking utilities."""

import re
from dataclasses import dataclass
from typing import Optional

import tiktoken


@dataclass
class Chunk:
    """A text chunk with metadata."""

    content: str
    index: int
    token_count: int


class TextChunker:
    """
    Text chunker that splits documents into overlapping chunks.
    
    Uses tiktoken for accurate token counting compatible with OpenAI models.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        encoding_name: str = "cl100k_base",
    ):
        """
        Initialize the text chunker.
        
        Args:
            chunk_size: Target size of each chunk in tokens
            chunk_overlap: Number of overlapping tokens between chunks
            encoding_name: Tiktoken encoding to use
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding = tiktoken.get_encoding(encoding_name)

    def chunk_text(self, text: str) -> list[Chunk]:
        """
        Split text into chunks.
        
        The algorithm:
        1. Split text into paragraphs
        2. Group paragraphs into chunks of approximately chunk_size tokens
        3. Add overlap between chunks
        
        Args:
            text: Text to split
            
        Returns:
            List of Chunk objects
        """
        if not text.strip():
            return []

        # Split into paragraphs (preserve structure)
        paragraphs = self._split_into_paragraphs(text)

        if not paragraphs:
            return []

        chunks = []
        current_chunk_tokens = []
        current_token_count = 0
        chunk_index = 0

        for para in paragraphs:
            para_tokens = self.encoding.encode(para)
            para_token_count = len(para_tokens)

            # If single paragraph exceeds chunk size, split it further
            if para_token_count > self.chunk_size:
                # First, save current chunk if not empty
                if current_chunk_tokens:
                    chunk_text = self.encoding.decode(current_chunk_tokens)
                    chunks.append(
                        Chunk(
                            content=chunk_text.strip(),
                            index=chunk_index,
                            token_count=current_token_count,
                        )
                    )
                    chunk_index += 1

                    # Keep overlap for next chunk
                    overlap_tokens = current_chunk_tokens[-self.chunk_overlap:]
                    current_chunk_tokens = overlap_tokens
                    current_token_count = len(overlap_tokens)

                # Split large paragraph into sentence-based chunks
                sentence_chunks = self._split_large_paragraph(para)
                for sentence_chunk in sentence_chunks:
                    chunk_tokens = self.encoding.encode(sentence_chunk)
                    chunks.append(
                        Chunk(
                            content=sentence_chunk.strip(),
                            index=chunk_index,
                            token_count=len(chunk_tokens),
                        )
                    )
                    chunk_index += 1
                continue

            # Check if adding this paragraph exceeds chunk size
            if current_token_count + para_token_count > self.chunk_size:
                # Save current chunk
                if current_chunk_tokens:
                    chunk_text = self.encoding.decode(current_chunk_tokens)
                    chunks.append(
                        Chunk(
                            content=chunk_text.strip(),
                            index=chunk_index,
                            token_count=current_token_count,
                        )
                    )
                    chunk_index += 1

                    # Keep overlap for next chunk
                    overlap_tokens = current_chunk_tokens[-self.chunk_overlap:]
                    current_chunk_tokens = overlap_tokens
                    current_token_count = len(overlap_tokens)

            # Add paragraph to current chunk
            current_chunk_tokens.extend(para_tokens)
            current_token_count += para_token_count

        # Don't forget the last chunk
        if current_chunk_tokens:
            chunk_text = self.encoding.decode(current_chunk_tokens)
            chunks.append(
                Chunk(
                    content=chunk_text.strip(),
                    index=chunk_index,
                    token_count=current_token_count,
                )
            )

        return chunks

    def _split_into_paragraphs(self, text: str) -> list[str]:
        """Split text into paragraphs."""
        # Split on double newlines
        paragraphs = re.split(r"\n\s*\n", text)
        
        # Filter empty paragraphs and strip whitespace
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        return paragraphs

    def _split_large_paragraph(self, paragraph: str) -> list[str]:
        """Split a large paragraph into smaller chunks based on sentences."""
        # Split into sentences
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        
        chunks = []
        current_chunk = []
        current_tokens = 0

        for sentence in sentences:
            sentence_tokens = len(self.encoding.encode(sentence))

            if current_tokens + sentence_tokens > self.chunk_size:
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                current_chunk = [sentence]
                current_tokens = sentence_tokens
            else:
                current_chunk.append(sentence)
                current_tokens += sentence_tokens

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.encoding.encode(text))

