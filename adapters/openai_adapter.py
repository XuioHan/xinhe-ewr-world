"""OpenAI-compatible API adapter with env-var relay config, disk cache, and cost breaker."""

from __future__ import annotations

import json
import os
import time
from typing import Any

from openai import OpenAI

from adapters.base import AdapterResponse, ModelProviderAdapter
from adapters.cache import ResponseCache


class OpenAICompatibleAdapter(ModelProviderAdapter):
    """Adapter supporting any OpenAI-compatible relay via OPENAI_BASE_URL & OPENAI_API_KEY."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        max_cost_usd: float = 1.0,
        input_cost_per_1m: float = 0.50,
        output_cost_per_1m: float = 1.50,
        cache: ResponseCache | None = None,
    ) -> None:
        super().__init__(max_cost_usd=max_cost_usd)
        self.base_url = base_url if base_url is not None else os.environ.get("OPENAI_BASE_URL", "")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.input_cost_per_1m = float(input_cost_per_1m)
        self.output_cost_per_1m = float(output_cost_per_1m)
        self.cache = cache if cache is not None else ResponseCache()

        if not self.api_key:
            raise ValueError(
                "OPENAI_API_KEY is not set. Configure OPENAI_BASE_URL and OPENAI_API_KEY before using OpenAICompatibleAdapter."
            )

        client_kwargs: dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url
        self._client = OpenAI(**client_kwargs)

    def _estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.input_cost_per_1m
            + completion_tokens * self.output_cost_per_1m
        ) / 1_000_000.0

    def generate(
        self,
        role: str,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any] | None,
        max_tokens: int,
        budget_cap: float,
        *,
        seed: int = 0,
    ) -> AdapterResponse:
        cache_key = self.cache.compute_key(self.model, messages, json_schema, seed)
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        self.check_budget(budget_cap)
        start = time.perf_counter()

        req_messages = list(messages)
        if json_schema is not None:
            schema_note = (
                "Return ONLY valid JSON matching this JSON Schema:\n"
                + json.dumps(json_schema, separators=(",", ":"))
            )
            req_messages = [{"role": "system", "content": schema_note}, *req_messages]

        completion = self._client.chat.completions.create(
            model=self.model,
            messages=req_messages,  # type: ignore[arg-type]
            max_tokens=max_tokens,
            temperature=0.0,
            seed=seed,
            response_format={"type": "json_object"},
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        content = completion.choices[0].message.content or "{}"
        usage = completion.usage
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        cost_usd = self._estimate_cost(prompt_tokens, completion_tokens)
        self.record_cost(cost_usd, budget_cap)

        parsed: dict[str, Any] | None = None
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            parsed = None

        resp = AdapterResponse(
            content=content,
            parsed_json=parsed,
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            cached=False,
            latency_ms=elapsed_ms,
            metadata={"role": role, "base_url": self.base_url},
        )
        self.cache.put(cache_key, resp)
        return resp
