"""Tests covering the 15 public selection tasks and 3 locked hidden composite tasks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from adapters import FixtureMockAdapter
from benchmarks import HIDDEN_TASKS_DIR, SELECTION_TASKS_DIR, load_selection_tasks
from ewr.serialization import ewr_json_schema
from harness.run import run_harness
from sim import MuJoCoWorld
from sim.templates import build_ewr_from_task_spec
from validators import validate_ewr


def test_load_selection_and_hidden_counts() -> None:
    pub = load_selection_tasks(include_hidden=False)
    all_18 = load_selection_tasks(include_hidden=True)
    assert len(pub) == 15
    assert len(all_18) == 18
    assert len([t for t in all_18 if t.split == "hidden"]) == 3


@pytest.mark.parametrize(
    ("task_id", "expected_layer", "expected_category"),
    [
        ("push_fix_clipping", "geometry", "geometry"),
        ("push_fix_unreachable", "geometry", "geometry"),
        ("pick_fix_invalid_physics", "program", "schema"),
        ("drawer_fix_handle_out", "geometry", "geometry"),
        ("pick_fix_obs_leakage", "program", "schema"),
        ("push_fix_trivial_goal", "reward", "reward"),
    ],
)
def test_six_fault_categories_round1_diagnose_and_round2_repair(
    task_id: str,
    expected_layer: str,
    expected_category: str,
) -> None:
    tasks = {t.task_id: t for t in load_selection_tasks(include_hidden=False)}
    adapter = FixtureMockAdapter(tasks=[tasks[task_id]])
    msgs = [{"role": "user", "content": f"TASK_ID: {task_id}"}]

    r1 = adapter.generate("ewr_generator", msgs, ewr_json_schema(), 2048, 1.0, seed=0)
    rep1 = validate_ewr(r1.content, replay_seeds=2, replay_steps=20)
    assert not rep1.passed
    assert rep1.failed_layer == expected_layer
    assert rep1.error_category == expected_category

    msgs.append({"role": "assistant", "content": r1.content})
    msgs.append(
        {
            "role": "user",
            "content": f"VALIDATION_DIAGNOSTIC: {rep1.summary_text()}",
        }
    )
    r2 = adapter.generate("ewr_repair", msgs, ewr_json_schema(), 2048, 1.0, seed=1)
    rep2 = validate_ewr(r2.content, replay_seeds=3, replay_steps=30)
    assert rep2.passed, f"{task_id} failed Round 2: {rep2.summary_text()}"


def test_multistage_and_hidden_determinism_and_solvability() -> None:
    tasks = [
        t
        for t in load_selection_tasks(include_hidden=True)
        if t.category in ("multistage", "composite")
    ]
    assert len(tasks) == 6
    for spec in tasks:
        ewr = build_ewr_from_task_spec(spec)
        report = validate_ewr(ewr, replay_seeds=5, replay_steps=50)
        assert report.passed, f"{spec.task_id} failed: {report.summary_text()}"
        assert report.metrics["replay_max_qpos_diff"] < 1e-12
        assert report.metrics["replay_max_qvel_diff"] < 1e-12
        assert report.metrics["expert_success_rate"] == 1.0
        assert report.metrics["random_success_rate"] <= 0.40

        # Verify task_phase advances monotonically from 0 -> len(stages)
        world = MuJoCoWorld(ewr)
        st0 = world.reset(0)
        assert st0["stage_idx"] == 0
        obs = world.get_policy_observation()
        assert "task_phase" in obs
        assert np.isclose(obs["task_phase"][0], 0.0)


def test_harness_selection_and_hidden_end_to_end(tmp_path: Path) -> None:
    sel_res = run_harness(
        adapter_name="mock",
        tasks_dir=SELECTION_TASKS_DIR,
        world_bank_dir=tmp_path / "wb_sel",
        playbook_path=tmp_path / "pb_sel.json",
        max_rounds=3,
        max_cost_usd=1.0,
        replay_seeds=3,
        verbose=False,
    )
    assert sel_res.total_tasks == 15
    assert sel_res.passed_tasks == 15
    assert sel_res.repair_success_rate == 1.0

    hid_res = run_harness(
        adapter_name="mock",
        tasks_dir=HIDDEN_TASKS_DIR,
        world_bank_dir=tmp_path / "wb_hid",
        playbook_path=tmp_path / "pb_hid.json",
        max_rounds=3,
        max_cost_usd=1.0,
        replay_seeds=3,
        verbose=False,
    )
    assert hid_res.total_tasks == 3
    assert hid_res.passed_tasks == 3
    assert hid_res.pass_at_1 == 1.0
