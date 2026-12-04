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
