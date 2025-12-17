"""OpenAI LLM implementation."""

from typing import Optional

from openai import AsyncOpenAI

from app.core.llm.base import BaseLLM, LLMResponse
from app.core.rag.prompts import build_system_prompt, build_user_prompt


class OpenAILLM(BaseLLM):
    """OpenAI GPT implementation."""

    # Pricing per 1K tokens (as of late 2024)
    PRICING = {
        "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
        "gpt-4": {"input": 0.03, "output": 0.06},
        "gpt-4-turbo": {"input": 0.01, "output": 0.03},
        "gpt-4o": {"input": 0.005, "output": 0.015},
        "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    }

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-3.5-turbo",
        timeout: float = 30.0,
    ):
        """
        Initialize OpenAI LLM.
        
        Args:
            api_key: OpenAI API key
            model: Model name to use
            timeout: Request timeout in seconds
        """
        self.client = AsyncOpenAI(api_key=api_key, timeout=timeout)
        self.model = model

    async def generate(
        self,
        prompt: str,
        context: str,
        max_tokens: int = 500,
        temperature: float = 0.7,
    ) -> LLMResponse:
        """Generate a response using OpenAI."""
        system_prompt = build_system_prompt()
        user_prompt = build_user_prompt(query=prompt, context=context)

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )

        message = response.choices[0].message
        usage = response.usage

        input_tokens = usage.prompt_tokens if usage else 0
        output_tokens = usage.completion_tokens if usage else 0
        total_tokens = usage.total_tokens if usage else 0

        return LLMResponse(
            content=message.content or "",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cost_estimate=self.estimate_cost(input_tokens, output_tokens),
            model=self.model,
            finish_reason=response.choices[0].finish_reason,
        )

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate cost based on OpenAI pricing."""
        pricing = self.PRICING.get(
            self.model,
            {"input": 0.0005, "output": 0.0015},  # Default to GPT-3.5 pricing
        )
        input_cost = (input_tokens / 1000) * pricing["input"]
        output_cost = (output_tokens / 1000) * pricing["output"]
        return input_cost + output_cost

    def get_model_name(self) -> str:
        """Get the model name."""
        return self.model

