"""Unified ModelProviderAdapter contract and budget circuit-breaker error."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field


def extract_message_text(content: Any) -> str:
    """Extract plain text from either a string or OpenAI multimodal content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return "" if content is None else str(content)


class BudgetExceededError(RuntimeError):
    """Raised when an adapter call exceeds the configured USD cost cap."""


class AdapterResponse(BaseModel):
    content: str
    parsed_json: dict[str, Any] | None = None
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    cached: bool = False
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelProviderAdapter(ABC):
    """Abstract interface decoupling Harness from specific model SDKs/relays."""

    def __init__(self, *, max_cost_usd: float = 1.0) -> None:
        self.max_cost_usd = float(max_cost_usd)
        self.total_cost_usd = 0.0

    def check_budget(self, budget_cap: float | None = None) -> float:
        cap = self.max_cost_usd if budget_cap is None else min(self.max_cost_usd, float(budget_cap))
        if cap <= 0.0 or self.total_cost_usd >= cap:
            raise BudgetExceededError(
                f"Cost cap reached: spent=${self.total_cost_usd:.6f}, cap=${cap:.6f}"
            )
        return cap

    def record_cost(self, cost_usd: float, budget_cap: float | None = None) -> None:
        cap = self.max_cost_usd if budget_cap is None else min(self.max_cost_usd, float(budget_cap))
        self.total_cost_usd += float(cost_usd)
        if self.total_cost_usd > cap + 1e-12:
            raise BudgetExceededError(
                f"Cost cap exceeded after call: spent=${self.total_cost_usd:.6f} > cap=${cap:.6f}"
            )

    @abstractmethod
    def generate(
        self,
        role: str,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any] | None,
        max_tokens: int,
        budget_cap: float,
        *,
        seed: int = 0,
    ) -> AdapterResponse:
        """Generate a structured response within the given budget cap."""
