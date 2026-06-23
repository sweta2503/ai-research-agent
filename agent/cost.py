"""Token usage tracking and cost calculation for all LLM calls."""

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# Pricing per 1M tokens — June 2026
_PRICING = {
    "claude-haiku-4-5-20251001": {"input": 0.80, "output": 4.00},
    "claude-sonnet-4-6":         {"input": 3.00, "output": 15.00},
    "llama-3.3-70b-versatile":   {"input": 0.59, "output": 0.79},
}


@dataclass
class TokenUsage:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cost_usd(self) -> float:
        pricing = _PRICING.get(self.model, {"input": 0.0, "output": 0.0})
        return (
            self.input_tokens * pricing["input"]
            + self.output_tokens * pricing["output"]
        ) / 1_000_000


@dataclass
class SessionCost:
    """Accumulates token usage across all iterations."""
    usages: list = field(default_factory=list)

    def add(self, usage: TokenUsage) -> None:
        self.usages.append(usage)

    @property
    def total_input_tokens(self) -> int:
        return sum(u.input_tokens for u in self.usages)

    @property
    def total_output_tokens(self) -> int:
        return sum(u.output_tokens for u in self.usages)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    @property
    def total_cost_usd(self) -> float:
        return sum(u.cost_usd for u in self.usages)

    def by_model(self) -> dict:
        models: dict = {}
        for u in self.usages:
            if u.model not in models:
                models[u.model] = TokenUsage(model=u.model)
            models[u.model].input_tokens += u.input_tokens
            models[u.model].output_tokens += u.output_tokens
        return models


def extract_usage(response, model: str) -> Optional[TokenUsage]:
    """Pull token counts from a LangChain LLM response object."""
    try:
        meta = getattr(response, "usage_metadata", None)
        if meta:
            return TokenUsage(
                model=model,
                input_tokens=meta.get("input_tokens", 0),
                output_tokens=meta.get("output_tokens", 0),
            )
    except Exception as exc:
        logger.debug("Could not extract usage from response: %s", exc)
    return None
