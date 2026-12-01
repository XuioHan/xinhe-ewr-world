"""Tests for --prompt-mode natural anti-leakage, static obstacles, stacking, and hard_tasks."""

from __future__ import annotations

from pathlib import Path

from benchmarks.loader import BENCHMARKS_ROOT, load_all_tasks, load_selection_tasks
from harness.run import _build_initial_messages, run_harness
from sim import MuJoCoWorld
from sim.templates import build_ewr_from_task_spec
from validators import validate_ewr

HARD_TASKS_DIR = Path(BENCHMARKS_ROOT) / "hard_tasks"


def test_prompt_mode_natural_hides_exact_coordinates_and_hints() -> None:
    tasks = {t.task_id: t for t in load_selection_tasks(include_hidden=False)}
    spec = tasks["push_fix_clipping"]

    natural_msgs = _build_initial_messages(spec, "None yet.", prompt_mode="natural")
    user_natural = natural_msgs[1]["content"]
    for hidden_key in ("INIT_POS:", "GOAL_POS:", "GOAL_JOINT_POS:", "FAULT_HINT:", "TARGET_ENTITY:"):
        assert hidden_key not in user_natural
    for expected_key in (
        "TASK_ID:",
        "TEMPLATE:",
        "CATEGORY:",
        "DESCRIPTION:",
        "WORKSPACE_MIN:",
        "WORKSPACE_MAX:",
        "MAX_STEPS:",
        "PLAYBOOK_LESSONS:",
    ):
        assert expected_key in user_natural

    structured_msgs = _build_initial_messages(spec, "None yet.", prompt_mode="structured")
    user_structured = structured_msgs[1]["content"]
    assert "INIT_POS:" in user_structured
    assert "GOAL_POS:" in user_structured


def test_static_obstacle_remains_fixed_under_randomization() -> None:
    hard_specs = {t.task_id: t for t in load_all_tasks(HARD_TASKS_DIR)}
    ewr = build_ewr_from_task_spec(hard_specs["pick_over_barrier"])
    world = MuJoCoWorld(ewr, apply_randomization=True)

    barrier_pos_ref = world.reset(0)["object_positions"]["barrier_wall"]
    for seed in range(1, 6):
        state = world.reset(seed)
        assert state["object_positions"]["barrier_wall"] == barrier_pos_ref


def test_hard_tasks_pass_all_7_validation_layers() -> None:
    specs = load_all_tasks(HARD_TASKS_DIR)
    assert len(specs) == 3
    for spec in specs:
        ewr = build_ewr_from_task_spec(spec)
        report = validate_ewr(ewr, replay_seeds=5, replay_steps=50)
        assert report.passed, f"{spec.task_id} failed: {report.summary_text()}"
        assert report.metrics["replay_max_qpos_diff"] < 1e-12
        assert report.metrics["replay_max_qvel_diff"] < 1e-12
        assert report.metrics["expert_success_rate"] == 1.0
        assert report.metrics["random_success_rate"] <= 0.40


def test_harness_hard_tasks_end_to_end(tmp_path: Path) -> None:
    res = run_harness(
        adapter_name="mock",
        prompt_mode="structured",
        tasks_dir=HARD_TASKS_DIR,
        world_bank_dir=tmp_path / "wb_hard",
        playbook_path=tmp_path / "pb_hard.json",
        max_rounds=3,
        max_cost_usd=1.0,
        replay_seeds=3,
        verbose=False,
    )
    assert res.total_tasks == 3
    assert res.passed_tasks == 3
    assert res.pass_at_1 == 1.0
    assert res.prompt_mode == "structured"
