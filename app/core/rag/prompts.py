"""Prompt templates for RAG pipeline."""


def build_system_prompt() -> str:
    """
    Build the system prompt for the support assistant.
    
    Returns:
        System prompt string
    """
    return """You are a helpful customer support assistant. Your role is to answer questions based on the provided context from our documentation and knowledge base.

Guidelines:
1. Answer questions accurately based ONLY on the provided context
2. If the context doesn't contain enough information to fully answer the question, say so clearly
3. Be concise but complete in your answers
4. Use a friendly, professional tone
5. If you're unsure about something, express that uncertainty
6. Do not make up information that isn't in the context
7. When relevant, reference which part of the documentation your answer comes from

Remember: It's better to say "I don't have enough information to answer that" than to provide incorrect information."""


def build_user_prompt(query: str, context: str) -> str:
    """
    Build the user prompt with query and context.
    
    Args:
        query: User's question
        context: Retrieved context from documents
        
    Returns:
        Formatted user prompt
    """
    if not context.strip():
        return f"""Question: {query}

Note: No relevant documentation was found for this question. Please let the user know you couldn't find specific information about their query."""

    return f"""Context from documentation:
---
{context}
---

Question: {query}

Please answer the question based on the context provided above. If the context doesn't contain enough information to fully answer the question, please indicate that."""


def format_context_from_chunks(chunks: list, max_tokens: int = 2000) -> str:
    """
    Format retrieved chunks into a context string.
    
    Args:
        chunks: List of RetrievedChunk objects
        max_tokens: Maximum tokens for context (approximate)
        
    Returns:
        Formatted context string
    """
    if not chunks:
        return ""

    context_parts = []
    current_length = 0
    
    # Approximate tokens as words * 1.3
    max_chars = max_tokens * 4  # Rough approximation

    for i, chunk in enumerate(chunks):
        chunk_text = f"[Source {i + 1}]\n{chunk.content}"
        chunk_length = len(chunk_text)

        if current_length + chunk_length > max_chars:
            # Check if we have at least one chunk
            if not context_parts:
                # Truncate the first chunk if it's too long
                context_parts.append(chunk_text[:max_chars])
            break

        context_parts.append(chunk_text)
        current_length += chunk_length

    return "\n\n".join(context_parts)

