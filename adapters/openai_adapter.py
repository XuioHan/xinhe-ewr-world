"""OpenAI-compatible API adapter with env-var relay config, disk cache, retry degradation, and cost breaker."""

from __future__ import annotations

import json
import os
import time
import warnings
from typing import Any

from openai import OpenAI

from adapters.base import AdapterResponse, ModelProviderAdapter
from adapters.cache import ResponseCache
from adapters.json_utils import extract_json_text

# Built-in pricing table (USD per 1M tokens: input, output).
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-6-luna": (0.50, 1.50),
    "gpt-6.2-sol": (0.50, 1.50),
    "o3-mini": (1.10, 4.40),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-7-sonnet": (3.00, 15.00),
    "claude-sonnet-4": (3.00, 15.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "deepseek-chat": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
}


def resolve_model_pricing(model: str) -> tuple[float, float]:
    """Lookup (input_cost_per_1m, output_cost_per_1m) for a model name."""
    low = model.lower().strip()
    if low in MODEL_PRICING_PER_1M:
        return MODEL_PRICING_PER_1M[low]
    # Prefer longest matching prefix/substring so gpt-4o-mini matches before gpt-4o.
    for key in sorted(MODEL_PRICING_PER_1M, key=len, reverse=True):
        if key in low:
            return MODEL_PRICING_PER_1M[key]
    return (0.50, 1.50)


class OpenAICompatibleAdapter(ModelProviderAdapter):
    """Adapter supporting any OpenAI-compatible relay via OPENAI_BASE_URL & OPENAI_API_KEY."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        max_cost_usd: float = 1.0,
        input_cost_per_1m: float | None = None,
        output_cost_per_1m: float | None = None,
        cache: ResponseCache | None = None,
        max_retries: int = 2,
        timeout: float | None = None,
        http_client: Any = None,
    ) -> None:
        super().__init__(max_cost_usd=max_cost_usd)
        self.base_url = base_url if base_url is not None else os.environ.get("OPENAI_BASE_URL", "")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        default_in, default_out = resolve_model_pricing(self.model)
        env_in = os.environ.get("OPENAI_INPUT_COST_PER_1M")
        env_out = os.environ.get("OPENAI_OUTPUT_COST_PER_1M")
        self.input_cost_per_1m = float(
            input_cost_per_1m
            if input_cost_per_1m is not None
            else (env_in if env_in is not None else default_in)
        )
        self.output_cost_per_1m = float(
            output_cost_per_1m
            if output_cost_per_1m is not None
            else (env_out if env_out is not None else default_out)
        )
        self.cache = cache if cache is not None else ResponseCache()

        if not self.api_key:
            raise ValueError(
                "OPENAI_API_KEY is not set. Configure OPENAI_BASE_URL and OPENAI_API_KEY before using OpenAICompatibleAdapter."
            )

        client_kwargs: dict[str, Any] = {"api_key": self.api_key, "max_retries": max_retries}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url
        if timeout is not None:
            client_kwargs["timeout"] = timeout
        if http_client is not None:
            client_kwargs["http_client"] = http_client
        self._client = OpenAI(**client_kwargs)

    def _estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.input_cost_per_1m
            + completion_tokens * self.output_cost_per_1m
        ) / 1_000_000.0

    def _call_with_degradation(self, req_kwargs: dict[str, Any]) -> tuple[Any, list[str]]:
        dropped: list[str] = []
        try:
            return self._client.chat.completions.create(**req_kwargs), dropped
        except Exception as exc:
            err_msg = str(exc).lower()
            fallback_kwargs = dict(req_kwargs)
            if "seed" in err_msg and "seed" in fallback_kwargs:
                fallback_kwargs.pop("seed")
                dropped.append("seed")
            if ("response_format" in err_msg or "json_object" in err_msg) and "response_format" in fallback_kwargs:
                fallback_kwargs.pop("response_format")
                dropped.append("response_format")
            if not dropped and any(
                tok in err_msg for tok in ("unsupported", "not supported", "unrecognized", "extra_forbidden", "unknown parameter")
            ):
                for param in ("seed", "response_format"):
                    if param in fallback_kwargs:
                        fallback_kwargs.pop(param)
                        dropped.append(param)
            if not dropped:
                raise
            warnings.warn(
                f"Relay/model '{self.model}' rejected {dropped}; retrying without them. Original error: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return self._client.chat.completions.create(**fallback_kwargs), dropped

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
        cache_key = self.cache.compute_key(self.model, messages, json_schema, seed)
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        self.check_budget(budget_cap)
        start = time.perf_counter()

        req_messages: list[dict[str, Any]] = list(messages)
        if json_schema is not None:
            schema_note = (
                "Return ONLY valid JSON matching this JSON Schema:\n"
                + json.dumps(json_schema, separators=(",", ":"))
            )
            req_messages = [{"role": "system", "content": schema_note}, *req_messages]

        if self.model in {"gpt-6-luna", "gpt-6.2-sol"}:
            req_kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": req_messages,
                "max_completion_tokens": max_tokens,
                "reasoning_effort": "low",
                "response_format": {"type": "json_object"},
            }
        else:
            req_kwargs = {
                "model": self.model,
                "messages": req_messages,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "seed": seed,
                "response_format": {"type": "json_object"},
            }
        completion, dropped_params = self._call_with_degradation(req_kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        raw_content = completion.choices[0].message.content or "{}"
        content = extract_json_text(raw_content)
        usage = completion.usage
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        cost_usd = self._estimate_cost(prompt_tokens, completion_tokens)

        parsed: dict[str, Any] | None = None
        try:
            obj = json.loads(content)
            if isinstance(obj, dict):
                parsed = obj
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
            metadata={
                "role": role,
                "base_url": self.base_url,
                "dropped_params": dropped_params,
                "finish_reason": getattr(completion.choices[0], "finish_reason", None),
            },
        )
        self.cache.put(cache_key, resp)
        self.record_cost(cost_usd, budget_cap)
        return resp
