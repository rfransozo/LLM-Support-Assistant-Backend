"""Embeddings service abstractions and implementations."""

from app.core.embeddings.base import BaseEmbeddings
from app.core.embeddings.openai import OpenAIEmbeddings

__all__ = ["BaseEmbeddings", "OpenAIEmbeddings"]

