"""Tests for the 7-layer validator pipeline and error categorization."""

from __future__ import annotations

from benchmarks import load_all_tasks
from sim.templates import build_ewr_from_task_spec, build_push_ewr
from validators import validate_ewr


def test_valid_smoke_tasks_pass_all_7_layers() -> None:
    tasks = [t for t in load_all_tasks() if t.category == "create"]
    assert len(tasks) == 3
    for spec in tasks:
        ewr = build_ewr_from_task_spec(spec)
        report = validate_ewr(ewr, replay_seeds=5, replay_steps=50)
        assert report.passed, f"{spec.task_id} failed: {report.summary_text()}"
        assert len(report.layers) == 7
        assert all(l.passed for l in report.layers)
        assert report.metrics["replay_max_qpos_diff"] < 1e-12
        assert report.metrics["replay_max_qvel_diff"] < 1e-12
        assert report.metrics["expert_success_rate"] == 1.0


def test_clipping_and_unreachable_tasks_fail_geometry_layer() -> None:
    tasks = {t.task_id: t for t in load_all_tasks()}

    clip_ewr = build_ewr_from_task_spec(tasks["push_fix_clipping"], repaired=False)
    clip_report = validate_ewr(clip_ewr)
    assert not clip_report.passed
    assert clip_report.failed_layer == "geometry"
    assert clip_report.error_category == "geometry"
    assert clip_report.repair_hints

    far_ewr = build_ewr_from_task_spec(tasks["push_fix_unreachable"], repaired=False)
    far_report = validate_ewr(far_ewr)
    assert not far_report.passed
    assert far_report.failed_layer == "geometry"
    assert far_report.error_category == "geometry"
    assert far_report.repair_hints


def test_schema_failure_diagnosed_cleanly() -> None:
    bad_dict = build_push_ewr().model_dump()
    bad_dict["entities"]["objects"][0]["mass"] = -5.0
    report = validate_ewr(bad_dict)
    assert not report.passed
    assert report.failed_layer == "program"
    assert report.error_category == "schema"
