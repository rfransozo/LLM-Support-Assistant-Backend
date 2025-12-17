"""RAG pipeline orchestration."""

import time
import uuid
from typing import Optional

from app.core.llm.base import BaseLLM, LLMResponse
from app.core.rag.prompts import format_context_from_chunks
from app.core.retriever.vector_store import ChromaVectorStore, RetrievedChunk
from app.models.responses import ChatResponse, ResponseMetadata, SourceDocument
from app.utils.fallback import FallbackHandler, FallbackResult


class RAGPipeline:
    """
    RAG pipeline that orchestrates retrieval and generation.
    
    The pipeline:
    1. Retrieves relevant context from the vector store
    2. Generates a response using the LLM
    3. Handles failures with fallback strategies
    """

    def __init__(
        self,
        llm: BaseLLM,
        vector_store: ChromaVectorStore,
        top_k: int = 5,
        score_threshold: float = 0.7,
        max_context_tokens: int = 2000,
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            llm: LLM service for generation
            vector_store: Vector store for retrieval
            top_k: Number of chunks to retrieve
            score_threshold: Minimum relevance score
            max_context_tokens: Maximum tokens for context
        """
        self.llm = llm
        self.vector_store = vector_store
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.max_context_tokens = max_context_tokens
        self.fallback_handler = FallbackHandler()

    async def process_query(
        self,
        query: str,
        max_tokens: int = 500,
        include_sources: bool = True,
    ) -> ChatResponse:
        """
        Process a user query through the RAG pipeline.
        
        Args:
            query: User's question
            max_tokens: Maximum tokens in response
            include_sources: Whether to include source documents
            
        Returns:
            ChatResponse with answer and metadata
        """
        query_id = str(uuid.uuid4())
        start_time = time.time()

        # Step 1: Retrieve relevant context
        retrieval_start = time.time()
        chunks = await self._retrieve_context(query)
        retrieval_latency_ms = (time.time() - retrieval_start) * 1000

        # Step 2: Format context
        context = format_context_from_chunks(chunks, self.max_context_tokens)

        # Step 3: Generate response (with fallback handling)
        llm_start = time.time()
        generation_result = await self._generate_with_fallback(
            query=query,
            context=context,
            chunks=chunks,
            max_tokens=max_tokens,
        )
        llm_latency_ms = (time.time() - llm_start) * 1000

        total_latency_ms = (time.time() - start_time) * 1000

        # Build response
        sources = []
        if include_sources and chunks:
            sources = [
                SourceDocument(
                    content=chunk.content[:500],  # Truncate for response
                    document_id=chunk.document_id,
                    relevance_score=chunk.relevance_score,
                    metadata=chunk.metadata,
                )
                for chunk in chunks
            ]

        metadata = ResponseMetadata(
            query_id=query_id,
            retrieval_latency_ms=round(retrieval_latency_ms, 2),
            llm_latency_ms=round(llm_latency_ms, 2),
            total_latency_ms=round(total_latency_ms, 2),
            tokens_used=generation_result.tokens_used,
            cost_estimate=generation_result.cost_estimate,
            model=generation_result.model,
            fallback_used=generation_result.fallback_used,
        )

        return ChatResponse(
            answer=generation_result.answer,
            sources=sources,
            metadata=metadata,
        )

    async def _retrieve_context(self, query: str) -> list[RetrievedChunk]:
        """Retrieve relevant chunks from the vector store."""
        chunks = await self.vector_store.search(
            query=query,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
        )
        return chunks

    async def _generate_with_fallback(
        self,
        query: str,
        context: str,
        chunks: list[RetrievedChunk],
        max_tokens: int,
    ) -> "GenerationResult":
        """Generate response with fallback handling."""
        # Check if we have context
        if not context.strip():
            fallback = self.fallback_handler.handle_no_context(query)
            return GenerationResult(
                answer=fallback.message,
                tokens_used=0,
                cost_estimate=0.0,
                model="fallback",
                fallback_used=True,
            )

        # Try LLM generation
        try:
            response = await self.llm.generate(
                prompt=query,
                context=context,
                max_tokens=max_tokens,
            )

            return GenerationResult(
                answer=response.content,
                tokens_used=response.total_tokens,
                cost_estimate=response.cost_estimate,
                model=response.model,
                fallback_used=False,
            )

        except Exception as e:
            # Handle LLM failure with fallback
            fallback = self.fallback_handler.handle_llm_error(
                error=e,
                chunks=chunks,
            )

            return GenerationResult(
                answer=fallback.message,
                tokens_used=0,
                cost_estimate=0.0,
                model="fallback",
                fallback_used=True,
            )


class GenerationResult:
    """Result from generation step (LLM or fallback)."""

    def __init__(
        self,
        answer: str,
        tokens_used: int,
        cost_estimate: float,
        model: str,
        fallback_used: bool,
    ):
        self.answer = answer
        self.tokens_used = tokens_used
        self.cost_estimate = cost_estimate
        self.model = model
        self.fallback_used = fallback_used

