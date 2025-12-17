"""Dependency injection for FastAPI endpoints."""

from functools import lru_cache

from app.config import get_settings
from app.core.embeddings.openai import OpenAIEmbeddings
from app.core.llm.factory import create_llm
from app.core.rag.pipeline import RAGPipeline
from app.core.retriever.vector_store import ChromaVectorStore
from app.ingestion.service import IngestionService


@lru_cache
def get_embeddings_service() -> OpenAIEmbeddings:
    """Get cached embeddings service instance."""
    settings = get_settings()
    return OpenAIEmbeddings(
        api_key=settings.openai_api_key,
        model=settings.openai_embedding_model,
    )


@lru_cache
def get_vector_store() -> ChromaVectorStore:
    """Get cached vector store instance."""
    settings = get_settings()
    embeddings = get_embeddings_service()
    return ChromaVectorStore(
        persist_directory=settings.chroma_persist_directory,
        embeddings=embeddings,
    )


@lru_cache
def get_llm_service():
    """Get cached LLM service instance."""
    settings = get_settings()
    return create_llm(settings.llm_provider)


@lru_cache
def get_rag_pipeline() -> RAGPipeline:
    """Get cached RAG pipeline instance."""
    settings = get_settings()
    return RAGPipeline(
        llm=get_llm_service(),
        vector_store=get_vector_store(),
        top_k=settings.retrieval_top_k,
        score_threshold=settings.retrieval_score_threshold,
        max_context_tokens=settings.max_context_tokens,
    )


@lru_cache
def get_ingestion_service() -> IngestionService:
    """Get cached ingestion service instance."""
    settings = get_settings()
    return IngestionService(
        vector_store=get_vector_store(),
        embeddings=get_embeddings_service(),
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

