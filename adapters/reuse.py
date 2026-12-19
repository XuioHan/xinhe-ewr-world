"""Read-only prior-run cache reuse and HTTP journal hooks shared across video & EWR pipelines."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from adapters.base import AdapterResponse, ModelProviderAdapter
from adapters.cache import ResponseCache

DEFAULT_REUSE_ROLES: frozenset[str] = frozenset(
    {"build", "hypotheses", "revise", "update_state", "choose_future", "query_body_map"}
)


def _atomic_save_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


class PendingCallError(RuntimeError):
    """Raised in offline cache-only mode when an uncached paid model call would be required."""


class PrefixReuseAdapter(ModelProviderAdapter):
    """Read-only exact cache reuse from a prior run directory before delegating to a live adapter."""

    def __init__(
        self,
        live: ModelProviderAdapter | None,
        source_dir: Path | str,
        *,
        model: str = "gpt-6.2-sol",
        base_url: str | None = None,
        reuse_roles: frozenset[str] = DEFAULT_REUSE_ROLES,
    ) -> None:
        super().__init__(max_cost_usd=live.max_cost_usd if live is not None else 0.0)
        self.live = live
        self.model = getattr(live, "model", model) if live is not None else model
        self.base_url = base_url if base_url is not None else getattr(live, "base_url", None)
        responses_dir = Path(source_dir) / "responses"
        self.store = ResponseCache(responses_dir) if responses_dir.is_dir() else None
        self.reuse_roles = frozenset(reuse_roles)
        self.use_prior = True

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
        if self.use_prior and self.store is not None and role in self.reuse_roles:
            key = self.store.compute_key(self.model, messages, json_schema, seed)
            previous = self.store.get(key)
            if previous is not None and previous.metadata.get("role") == role:
                if self.base_url is None or previous.metadata.get("base_url") == self.base_url:
                    return previous
        if self.live is None:
            raise PendingCallError(role)
        return self.live.generate(role, messages, json_schema, max_tokens, budget_cap, seed=seed)


class HttpJournal:
    """Record chronological HTTP requests and redacted responses per episode."""

    def __init__(self, api_key: str = "") -> None:
        self.folder: Path | None = None
        self.call: Path | None = None
        self.key = api_key

    def request(self, request: Any) -> None:
        if self.folder is None:
            return
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.call = self.folder / "calls" / stamp
        self.call.mkdir(parents=True, exist_ok=True)
        _atomic_save_json(self.call / "request.json", json.loads(request.content))

    def response(self, response: Any) -> None:
        if self.call is None:
            return
        response.read()
        record: dict[str, Any] = {
            "status": response.status_code,
            "request_id": response.headers.get("x-request-id"),
        }
        if response.is_success:
            try:
                body = response.json()
                record.update({k: body.get(k) for k in ("id", "model", "usage", "created")})
                record["choices"] = [
                    {
                        "content": c["message"].get("content"),
                        "refusal": c["message"].get("refusal"),
                        "finish_reason": c.get("finish_reason"),
                    }
                    for c in body.get("choices", [])
                ]
            except (ValueError, KeyError, TypeError, AttributeError):
                record["error"] = "Unexpected gateway response format"
        else:
            try:
                err = response.json()["error"]
                detail = str(err.get("message", ""))
                if self.key:
                    detail = detail.replace(self.key, "[redacted]")
                record.update(error_type=err.get("type"), code=err.get("code"), message=detail)
            except (ValueError, TypeError, KeyError, AttributeError):
                record["error"] = "Gateway HTTP error"
        _atomic_save_json(self.call / "response.json", record)
