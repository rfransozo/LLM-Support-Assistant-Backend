"""Pydantic request models."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Request model for chat endpoint."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="The user's question or query",
    )
    max_tokens: int = Field(
        default=500,
        ge=50,
        le=2000,
        description="Maximum tokens in the response",
    )
    include_sources: bool = Field(
        default=True,
        description="Whether to include source documents in the response",
    )

