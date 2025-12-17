"""OpenAI embeddings implementation."""

from openai import AsyncOpenAI

from app.core.embeddings.base import BaseEmbeddings


class OpenAIEmbeddings(BaseEmbeddings):
    """OpenAI embeddings implementation."""

    # Embedding dimensions by model
    DIMENSIONS = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        timeout: float = 30.0,
    ):
        """
        Initialize OpenAI embeddings.
        
        Args:
            api_key: OpenAI API key
            model: Embedding model name
            timeout: Request timeout in seconds
        """
        self.client = AsyncOpenAI(api_key=api_key, timeout=timeout)
        self.model = model

    async def embed_text(self, text: str) -> list[float]:
        """Generate embedding for a single text."""
        response = await self.client.embeddings.create(
            model=self.model,
            input=text,
        )
        return response.data[0].embedding

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts in batch."""
        if not texts:
            return []

        # OpenAI supports batching up to 2048 texts
        response = await self.client.embeddings.create(
            model=self.model,
            input=texts,
        )
        
        # Sort by index to maintain order
        sorted_data = sorted(response.data, key=lambda x: x.index)
        return [item.embedding for item in sorted_data]

    def get_embedding_dimension(self) -> int:
        """Get the embedding dimension for the current model."""
        return self.DIMENSIONS.get(self.model, 1536)

