"""Disk-backed deterministic response cache keyed by (model, prompt_hash, seed)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from adapters.base import AdapterResponse


class ResponseCache:
    """Persistent JSON response cache preventing duplicate API billing."""

    def __init__(self, cache_dir: Path | str = ".cache/adapter_responses") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_key(
        model: str,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any] | None,
        seed: int,
    ) -> str:
        payload = {
            "model": model,
            "messages": messages,
            "json_schema": json_schema,
            "seed": int(seed),
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, key: str) -> AdapterResponse | None:
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        resp = AdapterResponse.model_validate(data)
        resp.cached = True
        resp.cost_usd = 0.0
        return resp

    def put(self, key: str, response: AdapterResponse) -> None:
        path = self.cache_dir / f"{key}.json"
        path.write_text(response.model_dump_json(indent=2), encoding="utf-8")
