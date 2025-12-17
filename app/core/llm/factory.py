"""Factory for creating LLM instances."""

from typing import Literal

from app.config import get_settings
from app.core.llm.anthropic import AnthropicLLM
from app.core.llm.base import BaseLLM
from app.core.llm.openai import OpenAILLM


def create_llm(provider: Literal["openai", "anthropic"] | None = None) -> BaseLLM:
    """
    Create an LLM instance based on the provider.
    
    Args:
        provider: LLM provider name. If None, uses settings.
        
    Returns:
        Configured LLM instance
        
    Raises:
        ValueError: If provider is not supported or API key is missing
    """
    settings = get_settings()
    provider = provider or settings.llm_provider

    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OpenAI API key is required but not configured")
        return OpenAILLM(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            timeout=settings.llm_timeout_seconds,
        )
    elif provider == "anthropic":
        if not settings.anthropic_api_key:
            raise ValueError("Anthropic API key is required but not configured")
        return AnthropicLLM(
            api_key=settings.anthropic_api_key,
            model=settings.anthropic_model,
            timeout=settings.llm_timeout_seconds,
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

