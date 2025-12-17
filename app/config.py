"""Application configuration using pydantic-settings."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # LLM Provider
    llm_provider: Literal["openai", "anthropic"] = "openai"

    # OpenAI Configuration
    openai_api_key: str = ""
    openai_model: str = "gpt-3.5-turbo"
    openai_embedding_model: str = "text-embedding-3-small"

    # Anthropic Configuration
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-haiku-20240307"

    # RAG Configuration
    retrieval_top_k: int = 5
    retrieval_score_threshold: float = 0.7
    max_context_tokens: int = 2000

    # Chunking Configuration
    chunk_size: int = 500
    chunk_overlap: int = 50

    # ChromaDB Configuration
    chroma_persist_directory: str = "./data/chroma"

    # API Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    debug: bool = False

    # Timeout and retry settings
    llm_timeout_seconds: float = 30.0
    max_retries: int = 3
    retry_delay_seconds: float = 1.0


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()

