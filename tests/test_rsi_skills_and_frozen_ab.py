"""Stage 4 tests: 5-section Task Skills, HarnessRunArchive, iso-budget wrapper, and frozen A/B."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from adapters.base import AdapterResponse, BudgetExceededError, ModelProviderAdapter
from adapters.mock_adapter import FixtureMockAdapter
from benchmarks.dataset_schema import DatasetSplitManifest
from benchmarks.preregistration import PreregistrationConfig, save_preregistration
from harness import (
    FrozenHarnessSpec,
    HarnessRunArchive,
    IsoBudgetAdapterWrapper,
    PlaybookStore,
    compute_validator_hash,
    list_run_archives,
    load_run_archive,
    run_frozen_harness_ab,
    seal_frozen_spec,
)
from scripts.data.generate_offline_fixtures import generate_offline_fixtures


class _CountingDummyAdapter(ModelProviderAdapter):
    def __init__(self, *, tokens_per_call: int = 100, cost_per_call: float = 0.05) -> None:
        super().__init__(max_cost_usd=10.0)
        self.tokens_per_call = tokens_per_call
        self.cost_per_call = cost_per_call

    def generate(self, role, messages, json_schema, max_tokens, budget_cap, *, seed=0):
        return AdapterResponse(
            content="{}",
            model="dummy",
            prompt_tokens=self.tokens_per_call // 2,
            completion_tokens=self.tokens_per_call // 2,
            cost_usd=self.cost_per_call,
        )


def test_5_section_task_skills_and_legacy_playbook_compat(tmp_path: Path) -> None:
    pb_path = tmp_path / "playbook.json"
    # Legacy playbook JSON format (version 1, entries without new fields) must load cleanly.
    legacy = {
        "version": 1,
        "entries": [
            {
                "id": "pb_0001",
                "category": "geometry",
                "template": "push",
                "symptom": "initial clipping",
                "fix_pattern": "raise z",
                "hits": 2,
                "created_at": "2026-01-01T00:00:00+00:00",
                "updated_at": "2026-01-01T00:00:00+00:00",
            }
        ],
    }
    pb_path.write_text(json.dumps(legacy), encoding="utf-8")
    pb = PlaybookStore(pb_path)
    assert len(pb.doc.entries) == 1

    paths = pb.export_task_skills_markdown(tmp_path / "skills")
    assert len(paths) == 1
    md = paths[0].read_text(encoding="utf-8")
    for heading in (
        "## Judging",
        "## Flow",
        "## Verified parameters",
        "## Common failures and fixes",
        "## Typical step costs",
    ):
        assert heading in md
    assert "initial clipping" in md

    # Run archive write/read interface.
    arch = HarnessRunArchive(tmp_path / "harness_runs" / "run_001")
    arch.write_candidate_config({"name": "cand_1"})
    arch.record_round("t1", 1, candidate_content="{}", diagnostic={"passed": False})
    arch.write_budget_usage({"calls": 1, "total_tokens": 0, "total_cost_usd": 0.0})
    arch.write_final_scores({"valid_world_rate": 1.0})
    arch.export_skills(pb)

    loaded = load_run_archive(tmp_path / "harness_runs" / "run_001")
    assert loaded["candidate_config"]["name"] == "cand_1"
    assert "round_1_candidate.json" in loaded["task_artifacts"]["t1"]
    assert len(loaded["skill_files"]) == 1
    assert len(list_run_archives(tmp_path / "harness_runs")) == 1


def test_iso_budget_wrapper_enforces_calls_tokens_and_cost() -> None:
    # Call limit
    w_calls = IsoBudgetAdapterWrapper(_CountingDummyAdapter(tokens_per_call=10, cost_per_call=0.01), max_calls=2, max_total_tokens=1000, max_cost_usd=1.0)
    w_calls.generate("r", [], None, 100, 1.0)
    w_calls.generate("r", [], None, 100, 1.0)
    with pytest.raises(BudgetExceededError, match="Call budget"):
        w_calls.generate("r", [], None, 100, 1.0)

    # Token limit
    w_tok = IsoBudgetAdapterWrapper(_CountingDummyAdapter(tokens_per_call=60, cost_per_call=0.01), max_calls=10, max_total_tokens=100, max_cost_usd=1.0)
    w_tok.generate("r", [], None, 100, 1.0)
    with pytest.raises(BudgetExceededError, match="Token budget"):
        w_tok.generate("r", [], None, 100, 1.0)

    # Cost limit
    w_cost = IsoBudgetAdapterWrapper(_CountingDummyAdapter(tokens_per_call=10, cost_per_call=0.08), max_calls=10, max_total_tokens=1000, max_cost_usd=0.10)
    w_cost.generate("r", [], None, 100, 0.10)
    with pytest.raises(BudgetExceededError, match="Cost cap"):
        w_cost.generate("r", [], None, 100, 0.10)


def test_frozen_harness_ab_and_sha256_tamper_rejection(tmp_path: Path) -> None:
    prereg_path = tmp_path / "preregistration.yaml"
    prereg = save_preregistration(PreregistrationConfig(), prereg_path)
    fx = generate_offline_fixtures(
        raw_root=tmp_path / "raw",
        prepared_root=tmp_path / "prepared",
        manifests_dir=tmp_path / "manifests",
        stage2_tasks_dir=tmp_path / "stage2_tasks",
        prereg_path=prereg_path,
        dataset_name="ab_s1",
        update_preregistration=True,
    )
    test_manifest = DatasetSplitManifest.model_validate_json(
        Path(fx["splits"]["test"]).read_text(encoding="utf-8")
    )
    vhash = compute_validator_hash()
    fixed_spec = seal_frozen_spec(
        FrozenHarnessSpec(
            name="fixed",
            adapter_name="mock",
            playbook_mode="none",
            max_calls=20,
            max_total_tokens=50_000,
            max_cost_usd=1.0,
            validator_sha256=vhash,
        )
    )
    evolved_spec = seal_frozen_spec(
        FrozenHarnessSpec(
            name="evolved",
            adapter_name="mock",
            playbook_mode="cross_task",
            max_calls=20,
            max_total_tokens=50_000,
            max_cost_usd=1.0,
            validator_sha256=vhash,
        )
    )

    result = run_frozen_harness_ab(
        test_manifest=test_manifest,
        prereg=prereg,
        fixed_spec=fixed_spec,
        evolved_spec=evolved_spec,
        adapter_factory=lambda vtasks, cap: FixtureMockAdapter(video_tasks=vtasks, max_cost_usd=cap),
        runs_root=tmp_path / "harness_runs",
        run_id="test_ab",
        expected_validator_sha256=vhash,
        replay_seeds=2,
    )
    assert result["fixed"]["valid_world_rate"] == 1.0
    assert result["evolved"]["valid_world_rate"] == 1.0
    assert "Fixed Harness vs Evolved Harness" in result["markdown"]
    assert "Constraint Violation Rate" in result["markdown"]
    assert (tmp_path / "harness_runs" / "test_ab_evolved" / "skills").is_dir()

    # Tampered validator hash -> REJECT
    with pytest.raises(ValueError, match="tamper"):
        run_frozen_harness_ab(
            test_manifest=test_manifest,
            prereg=prereg,
            fixed_spec=fixed_spec,
            evolved_spec=evolved_spec,
            adapter_factory=lambda vtasks, cap: FixtureMockAdapter(video_tasks=vtasks, max_cost_usd=cap),
            expected_validator_sha256="0" * 64,
        )

    # Tampered frozen spec (modified max_calls without resealing) -> REJECT
    tampered_spec = evolved_spec.model_copy(update={"max_calls": 99})
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_frozen_harness_ab(
            test_manifest=test_manifest,
            prereg=prereg,
            fixed_spec=fixed_spec,
            evolved_spec=tampered_spec,
            adapter_factory=lambda vtasks, cap: FixtureMockAdapter(video_tasks=vtasks, max_cost_usd=cap),
        )
