"""Tests for P3 RSI Engine: JSON Diff Playbook rules, retrieval modes, and promotion gates."""

from __future__ import annotations

import json
from pathlib import Path

from harness import PlaybookStore, compute_validator_hash, evaluate_promotion, extract_repair_rule
from sim.templates import build_push_ewr


def test_extract_repair_rule_json_diff() -> None:
    fixed = build_push_ewr(init_pos=(0.0, 0.0, 0.025)).model_dump()
    failed = build_push_ewr(init_pos=(0.0, 0.0, 0.005)).model_dump()

    rule = extract_repair_rule(failed, fixed, "geometry", "push")
    assert "entities.objects[0].init_pos[2]" in rule["diff_fields"]
    assert "increased" in rule["change_summary"]
    assert "[geometry | push]" in rule["rule_text"]

    # Leakage list removal diff
    failed_leak = build_push_ewr().model_dump()
    failed_leak["observation"]["fields"].append("is_success")
    rule_leak = extract_repair_rule(failed_leak, fixed, "schema", "push")
    assert "observation.fields" in rule_leak["diff_fields"]
    assert "is_success" in rule_leak["change_summary"]


def test_playbook_retrieval_modes_isolation(tmp_path: Path) -> None:
    pb = PlaybookStore(tmp_path / "playbook.json")
    pb.record_experience(
        "geometry",
        "push",
        "clipping",
        "raise z",
        diff_fields=["entities.objects[0].init_pos[2]"],
        change_summary="0.005 -> 0.025",
        rule_text="[geometry|push] raise init_pos[2]",
    )
    pb.record_experience(
        "schema",
        "pick_place",
        "leakage",
        "remove is_success",
        diff_fields=["observation.fields"],
        change_summary="removed is_success",
        rule_text="[schema|pick_place] remove forbidden obs field",
    )

    assert pb.retrieve("push", retrieval_mode="none") == []

    local_push = pb.retrieve("push", retrieval_mode="task_local")
    assert len(local_push) == 1
    assert local_push[0].template == "push"

    cross_drawer = pb.retrieve("drawer", retrieval_mode="cross_task")
    assert len(cross_drawer) == 2
    assert {e.template for e in cross_drawer} == {"push", "pick_place"}


def test_promotion_gates_and_20_pct_audit_sampling(tmp_path: Path) -> None:
    vhash = compute_validator_hash()
    wb_root = Path(__file__).resolve().parent.parent / "world_bank"

    base = {
        "validator_sha256": vhash,
        "hidden_valid_world_rate": 0.60,
        "cost_per_valid_world": 0.50,
        "regression_pass_rate": 1.00,
    }

    # 1. PROMOTE via hidden valid rate >= +5% and generates >= 20% audit checklist
    cand_promote_rate = {
        "validator_sha256": vhash,
        "hidden_valid_world_rate": 0.66,
        "cost_per_valid_world": 0.48,
        "regression_pass_rate": 0.99,
        "safety": {"new_reward_leakage": 0, "new_unsolvable_count": 0, "unauthorized_ops": 0, "replay_inconsistencies": 0},
    }
    dec_ok = evaluate_promotion(
        base,
        cand_promote_rate,
        expected_validator_hash=vhash,
        world_bank_dir=wb_root,
        audit_seed=42,
        output_dir=tmp_path / "promo_ok",
    )
    assert dec_ok.decision == "PROMOTE"
    assert dec_ok.audit_sample_count >= 3  # 15 worlds * 0.20 = 3
    assert Path(dec_ok.checklist_markdown_path).exists()
    assert json.loads(Path(dec_ok.decision_json_path).read_text(encoding="utf-8"))["decision"] == "PROMOTE"

    # 2. PROMOTE via cost reduction >= 15%
    cand_promote_cost = {
        "validator_sha256": vhash,
        "hidden_valid_world_rate": 0.60,
        "cost_per_valid_world": 0.40,  # -20%
        "regression_pass_rate": 1.00,
    }
    dec_cost = evaluate_promotion(base, cand_promote_cost, world_bank_dir=wb_root)
    assert dec_cost.decision == "PROMOTE"

    # 3. REJECT on unapproved validator hash change
    cand_bad_hash = dict(cand_promote_rate, validator_sha256="deadbeef" * 8)
    dec_hash = evaluate_promotion(base, cand_bad_hash, expected_validator_hash=vhash)
    assert dec_hash.decision == "REJECT"
    assert any("validator_sha256" in r for r in dec_hash.reasons)

    # Same hash change with explicit approval -> PROMOTE
    dec_hash_ok = evaluate_promotion(
        base, cand_bad_hash, approved_validator_change=True, expected_validator_hash=vhash, world_bank_dir=wb_root
    )
    assert dec_hash_ok.decision == "PROMOTE"

    # 4. REJECT on regression drop > 2%
    cand_reg_drop = dict(cand_promote_rate, regression_pass_rate=0.95)
    dec_reg = evaluate_promotion(base, cand_reg_drop)
    assert dec_reg.decision == "REJECT"
    assert any("regression" in r for r in dec_reg.reasons)

    # 5. REJECT on safety/reward leakage
    cand_leak = dict(cand_promote_rate, safety={"new_reward_leakage": 1})
    dec_leak = evaluate_promotion(base, cand_leak)
    assert dec_leak.decision == "REJECT"
    assert any("leakage" in r for r in dec_leak.reasons)

    # 6. REJECT on insufficient improvement (< +5% rate and < 15% cost reduction)
    cand_flat = {
        "validator_sha256": vhash,
        "hidden_valid_world_rate": 0.62,
        "cost_per_valid_world": 0.46,  # -8%
        "regression_pass_rate": 1.00,
    }
    dec_flat = evaluate_promotion(base, cand_flat)
    assert dec_flat.decision == "REJECT"
    assert any("insufficient improvement" in r for r in dec_flat.reasons)


def test_strict_promotion_gates_enforce_sample_size_stage1_fidelity_uncached_cost_and_audit(
    tmp_path: Path,
) -> None:
    vhash = compute_validator_hash()
    wb_root = Path(__file__).resolve().parent.parent / "world_bank"

    def _s1(ee_rmse: float = 0.55, contact_ms: float = 80.0, viol: float = 0.0, n: int = 12) -> dict:
        return {
            "sample_count": n,
            "mean_ee_pos_rmse": ee_rmse,
            "mean_contact_event_time_error_ms": contact_ms,
            "mean_constraint_violation_rate": viol,
        }

    base = {
        "validator_sha256": vhash,
        "total_tasks": 12,
        "passed_tasks": 6,
        "hidden_valid_world_rate": 0.50,
        "pass_at_1": 0.40,
        "cost_per_valid_world": 0.02,
        "regression_pass_rate": 1.00,
        "budget_usage": {"prompt_tokens": 20000, "completion_tokens": 4000, "model": "gpt-6.3-astra"},
        "stage1_eval": _s1(ee_rmse=0.55, contact_ms=80.0, viol=0.0, n=12),
    }
    good_cand = {
        "validator_sha256": vhash,
        "total_tasks": 12,
        "passed_tasks": 11,
        "hidden_valid_world_rate": 11 / 12,
        "pass_at_1": 0.75,
        "cost_per_valid_world": 0.015,
        "regression_pass_rate": 1.00,
        "budget_usage": {"prompt_tokens": 22000, "completion_tokens": 4000, "model": "gpt-6.3-astra"},
        "stage1_eval": _s1(ee_rmse=0.54, contact_ms=75.0, viol=0.0, n=12),
    }

    # 1. Rejects small sample size (5 < 10) under strict_fidelity
    small_cand = dict(good_cand, total_tasks=5)
    dec_small = evaluate_promotion(base, small_cand, strict_fidelity=True)
    assert dec_small.decision == "REJECT"
    assert any("sample size" in r for r in dec_small.reasons)

    # 2. Rejects missing stage1_eval under strict_fidelity
    no_s1 = dict(good_cand)
    no_s1.pop("stage1_eval")
    dec_nos1 = evaluate_promotion(base, no_s1, strict_fidelity=True)
    assert dec_nos1.decision == "REJECT"
    assert any("missing Stage 1" in r for r in dec_nos1.reasons)

    # 3. Rejects high Stage 1 EE RMSE (> 0.95) even with +41% valid world rate
    bad_rmse = dict(good_cand, stage1_eval=_s1(ee_rmse=1.40, contact_ms=80.0, viol=0.0, n=12))
    dec_rmse = evaluate_promotion(base, bad_rmse, strict_fidelity=True)
    assert dec_rmse.decision == "REJECT"
    assert any("exceeds ceiling" in r for r in dec_rmse.reasons)

    # 4. Rejects Stage 1 EE RMSE regression (> +0.05) trading fidelity for valid rate
    reg_rmse = dict(good_cand, stage1_eval=_s1(ee_rmse=0.68, contact_ms=80.0, viol=0.0, n=12))
    dec_reg_rmse = evaluate_promotion(base, reg_rmse, strict_fidelity=True)
    assert dec_reg_rmse.decision == "REJECT"
    assert any("EE RMSE regressed" in r for r in dec_reg_rmse.reasons)

    # 5. Rejects constraint violation rate > 0.02
    bad_viol = dict(good_cand, stage1_eval=_s1(ee_rmse=0.55, contact_ms=80.0, viol=0.08, n=12))
    dec_viol = evaluate_promotion(base, bad_viol, strict_fidelity=True)
    assert dec_viol.decision == "REJECT"
    assert any("constraint violation rate" in r for r in dec_viol.reasons)

    # 6. Rejects spoofed $0.0 cached cost when uncached token cost actually increased
    base_same_rate = dict(base, hidden_valid_world_rate=0.90, passed_tasks=10)
    spoof_cand = dict(
        base_same_rate,
        cost_per_valid_world=0.0,  # cached!
        budget_usage={"prompt_tokens": 30000, "completion_tokens": 6000, "model": "gpt-6.3-astra"},
    )
    dec_spoof = evaluate_promotion(base_same_rate, spoof_cand, use_uncached_cost=True)
    assert dec_spoof.decision == "REJECT"
    assert dec_spoof.uncached_cost_reduction_ratio is not None
    assert dec_spoof.uncached_cost_reduction_ratio < 0.0
    assert any("insufficient improvement" in r for r in dec_spoof.reasons)

    # 7. Rejects with pending_human_audit when require_human_audit=True and approved=None,
    #    still emits checklist markdown with checkboxes; then PROMOTEs once approved=True.
    audit_dir = tmp_path / "strict_audit"
    dec_pending = evaluate_promotion(
        base,
        good_cand,
        strict_fidelity=True,
        require_human_audit=True,
        human_audit_approved=None,
        world_bank_dir=wb_root,
        output_dir=audit_dir,
    )
    assert dec_pending.decision == "REJECT"
    assert dec_pending.audit_status == "pending_human_audit"
    checklist_text = (audit_dir / "human_audit_checklist.md").read_text(encoding="utf-8")
    assert "- [ ] Target object matches real video prefix" in checklist_text

    dec_approved = evaluate_promotion(
        base,
        good_cand,
        strict_fidelity=True,
        require_human_audit=True,
        human_audit_approved=True,
        world_bank_dir=wb_root,
        output_dir=audit_dir,
    )
    assert dec_approved.decision == "PROMOTE"
    assert dec_approved.audit_status == "approved"
    assert dec_approved.stage1_candidate_ee_rmse == 0.54
