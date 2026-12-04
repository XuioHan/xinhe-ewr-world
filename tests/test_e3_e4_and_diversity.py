"""Tests for E3 strategy switches, E4 free-code sandbox, and world diversity statistics."""

from __future__ import annotations

from pathlib import Path

from harness import run_harness, validate_free_code_in_sandbox
from scripts.analyze_world_diversity import analyze_world_banks


def test_e3_strategy_switches(tmp_path: Path) -> None:
    res_one = run_harness(
        adapter_name="mock",
        strategy="one-shot",
        world_bank_dir=tmp_path / "wb_one",
        playbook_path=tmp_path / "pb_one.json",
        max_rounds=3,
        replay_seeds=2,
        verbose=False,
    )
    assert res_one.strategy == "one-shot"
    assert res_one.total_tasks == 5
    assert res_one.passed_tasks == 3
    assert res_one.valid_world_rate == 0.6
    assert all(r.rounds_used == 1 for r in res_one.results)

    res_best = run_harness(
        adapter_name="mock",
        strategy="best-of-3",
        world_bank_dir=tmp_path / "wb_best",
        playbook_path=tmp_path / "pb_best.json",
        max_rounds=3,
        replay_seeds=2,
        verbose=False,
    )
    assert res_best.strategy == "best-of-3"
    assert res_best.passed_tasks == 3  # no diagnostic feedback -> fault tasks don't repair
    by_id_best = {r.task_id: r for r in res_best.results}
    assert by_id_best["push_fix_clipping"].rounds_used == 3

    res_iter = run_harness(
        adapter_name="mock",
        strategy="iterative-repair",
        world_bank_dir=tmp_path / "wb_iter",
        playbook_path=tmp_path / "pb_iter.json",
        max_rounds=3,
        replay_seeds=2,
        verbose=False,
    )
    assert res_iter.passed_tasks == 5
    assert res_iter.valid_world_rate == 1.0


def test_e4_free_code_sandbox_valid_syntax_security_and_timeout() -> None:
    valid_code = """
import numpy as np
from sim.policies import make_expert_policy
from sim.templates import build_push_ewr
from sim.world import MuJoCoWorld

def build_world():
    return MuJoCoWorld(build_push_ewr())

def build_expert():
    return make_expert_policy(build_push_ewr())
"""
    rep_ok = validate_free_code_in_sandbox(valid_code, replay_seeds=2, replay_steps=20)
    assert rep_ok.passed, rep_ok.summary_text()
    assert len(rep_ok.layers) == 7

    syntax_err_code = "def broken(:\n    pass\n"
    rep_syn = validate_free_code_in_sandbox(syntax_err_code)
    assert not rep_syn.passed
    assert rep_syn.error_category == "compile"

    forbidden_code = "import os\ndef build_world():\n    return os.getcwd()\n"
    rep_sec = validate_free_code_in_sandbox(forbidden_code)
    assert not rep_sec.passed
    assert rep_sec.error_category == "compile"

    timeout_code = """
class SlowWorld:
    def reset(self, seed=0):
        while True:
            pass
    def step(self, action): return {}, 0.0, False, False, {}
    def get_state(self): return {"qpos": [0.0], "qvel": [0.0]}
    def get_policy_observation(self): return {}
    def check_invariants(self): return True, []
    def is_success(self): return False
    def is_failure(self): return False
    def replay(self, trace): return {}
"""
    rep_to = validate_free_code_in_sandbox(timeout_code, timeout_sec=1.5)
    assert not rep_to.passed
    assert rep_to.error_category == "compile"


def test_world_diversity_analysis_on_21_worlds() -> None:
    report = analyze_world_banks()
    assert report["total_worlds"] == 21
    assert report["unique_structural_signatures"] >= 5
    assert report["static_obstacle_worlds"] == 2
    assert report["multistage_worlds"] >= 6
    assert report["shannon_diversity_entropy"] > 1.0
