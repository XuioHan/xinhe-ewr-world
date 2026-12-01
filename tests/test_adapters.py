"""Tests for ModelProviderAdapter, ResponseCache, FixtureMockAdapter, and OpenAICompatibleAdapter."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from adapters import (
    AdapterResponse,
    BudgetExceededError,
    FixtureMockAdapter,
    OpenAICompatibleAdapter,
    ResponseCache,
)
from ewr.serialization import ewr_json_schema


def test_response_cache_hit_and_zero_cost(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "cache")
    msgs = [{"role": "user", "content": "hello"}]
    key = cache.compute_key("gpt-4o-mini", msgs, {"type": "object"}, seed=0)
    assert cache.get(key) is None

    resp = AdapterResponse(
        content='{"ok": true}',
        parsed_json={"ok": True},
        model="gpt-4o-mini",
        prompt_tokens=100,
        completion_tokens=50,
        cost_usd=0.0005,
        cached=False,
    )
    cache.put(key, resp)
    hit = cache.get(key)
    assert hit is not None
    assert hit.cached is True
    assert hit.cost_usd == 0.0
    assert hit.parsed_json == {"ok": True}


def test_fixture_mock_adapter_round1_bug_and_round2_repair() -> None:
    adapter = FixtureMockAdapter()
    msgs_r1 = [{"role": "user", "content": "TASK_ID: push_fix_clipping"}]
    r1 = adapter.generate("ewr_generator", msgs_r1, ewr_json_schema(), 2048, 1.0)
    assert r1.parsed_json is not None
    assert r1.parsed_json["entities"]["objects"][0]["init_pos"][2] == pytest.approx(0.005)

    msgs_r2 = [
        *msgs_r1,
        {"role": "assistant", "content": r1.content},
        {"role": "user", "content": "VALIDATION_DIAGNOSTIC: geometry penetration"},
    ]
    r2 = adapter.generate("ewr_repair", msgs_r2, ewr_json_schema(), 2048, 1.0)
    assert r2.parsed_json is not None
    assert r2.parsed_json["entities"]["objects"][0]["init_pos"][2] == pytest.approx(0.025)


def test_openai_adapter_cache_and_budget_breaker(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://relay.example.com/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")

    cache = ResponseCache(tmp_path / "openai_cache")
    adapter = OpenAICompatibleAdapter(
        max_cost_usd=0.01,
        input_cost_per_1m=10.0,
        output_cost_per_1m=10.0,
        cache=cache,
    )

    call_count = 0

    def fake_create(**kwargs):
        nonlocal call_count
        call_count += 1
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"ok": True})))],
            usage=SimpleNamespace(prompt_tokens=600, completion_tokens=200),
        )

    adapter._client.chat.completions.create = fake_create  # type: ignore[method-assign]

    msgs = [{"role": "user", "content": "TASK_ID: push_01"}]
    resp1 = adapter.generate("ewr_generator", msgs, None, 256, 0.01, seed=0)
    assert call_count == 1
    assert resp1.cost_usd == pytest.approx(0.008)

    # Identical prompt & seed hits disk cache without another API call.
    resp2 = adapter.generate("ewr_generator", msgs, None, 256, 0.01, seed=0)
    assert call_count == 1
    assert resp2.cached is True

    # A new prompt exceeds remaining budget ($0.002 left < $0.008 spent) -> hard circuit breaker.
    with pytest.raises(BudgetExceededError):
        adapter.generate(
            "ewr_generator",
            [{"role": "user", "content": "TASK_ID: push_02"}],
            None,
            256,
            0.01,
            seed=1,
        )
