"""Anthropic Claude LLM implementation."""

from anthropic import AsyncAnthropic

from app.core.llm.base import BaseLLM, LLMResponse
from app.core.rag.prompts import build_system_prompt, build_user_prompt


class AnthropicLLM(BaseLLM):
    """Anthropic Claude implementation."""

    # Pricing per 1K tokens (as of late 2024)
    PRICING = {
        "claude-3-opus-20240229": {"input": 0.015, "output": 0.075},
        "claude-3-sonnet-20240229": {"input": 0.003, "output": 0.015},
        "claude-3-haiku-20240307": {"input": 0.00025, "output": 0.00125},
        "claude-3-5-sonnet-20241022": {"input": 0.003, "output": 0.015},
    }

    def __init__(
        self,
        api_key: str,
        model: str = "claude-3-haiku-20240307",
        timeout: float = 30.0,
    ):
        """
        Initialize Anthropic LLM.
        
        Args:
            api_key: Anthropic API key
            model: Model name to use
            timeout: Request timeout in seconds
        """
        self.client = AsyncAnthropic(api_key=api_key, timeout=timeout)
        self.model = model

    async def generate(
        self,
        prompt: str,
        context: str,
        max_tokens: int = 500,
        temperature: float = 0.7,
    ) -> LLMResponse:
        """Generate a response using Anthropic Claude."""
        system_prompt = build_system_prompt()
        user_prompt = build_user_prompt(query=prompt, context=context)

        response = await self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
        )

        content = ""
        if response.content and len(response.content) > 0:
            content = response.content[0].text

        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens
        total_tokens = input_tokens + output_tokens

        return LLMResponse(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cost_estimate=self.estimate_cost(input_tokens, output_tokens),
            model=self.model,
            finish_reason=response.stop_reason,
        )

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate cost based on Anthropic pricing."""
        pricing = self.PRICING.get(
            self.model,
            {"input": 0.00025, "output": 0.00125},  # Default to Haiku pricing
        )
        input_cost = (input_tokens / 1000) * pricing["input"]
        output_cost = (output_tokens / 1000) * pricing["output"]
        return input_cost + output_cost

    def get_model_name(self) -> str:
        """Get the model name."""
        return self.model

