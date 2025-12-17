"""Pydantic response models."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class SourceDocument(BaseModel):
    """A source document used to generate the response."""

    content: str = Field(..., description="The relevant text chunk")
    document_id: str = Field(..., description="ID of the source document")
    relevance_score: float = Field(..., description="Similarity score (0-1)")
    metadata: Optional[dict] = Field(default=None, description="Additional metadata")


class ResponseMetadata(BaseModel):
    """Metadata about the response generation."""

    query_id: str = Field(..., description="Unique identifier for this query")
    retrieval_latency_ms: float = Field(..., description="Time to retrieve context")
    llm_latency_ms: float = Field(..., description="Time for LLM generation")
    total_latency_ms: float = Field(..., description="Total processing time")
    tokens_used: int = Field(..., description="Total tokens consumed")
    cost_estimate: float = Field(..., description="Estimated cost in USD")
    model: str = Field(..., description="Model used for generation")
    fallback_used: bool = Field(default=False, description="Whether fallback was used")


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""

    answer: str = Field(..., description="The generated answer")
    sources: list[SourceDocument] = Field(
        default_factory=list,
        description="Source documents used for the answer",
    )
    metadata: ResponseMetadata = Field(..., description="Response metadata")


class DocumentInfo(BaseModel):
    """Information about an ingested document."""

    document_id: str = Field(..., description="Unique document identifier")
    filename: str = Field(..., description="Original filename")
    chunk_count: int = Field(..., description="Number of chunks created")
    ingested_at: datetime = Field(..., description="Ingestion timestamp")
    file_type: str = Field(..., description="Document file type")


class DocumentUploadResponse(BaseModel):
    """Response for document upload."""

    document_id: str = Field(..., description="ID of the uploaded document")
    filename: str = Field(..., description="Original filename")
    chunk_count: int = Field(..., description="Number of chunks created")
    message: str = Field(..., description="Status message")


class DocumentListResponse(BaseModel):
    """Response for document listing."""

    documents: list[DocumentInfo] = Field(..., description="List of documents")
    total: int = Field(..., description="Total number of documents")
    limit: int = Field(..., description="Page size limit")
    offset: int = Field(..., description="Current offset")

