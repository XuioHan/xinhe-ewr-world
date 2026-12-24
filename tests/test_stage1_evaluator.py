"""Stage 3 tests: unified evaluator metrics, 2D fallback, contact scoring, and A/B comparisons."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from benchmarks.dataset_schema import CameraCalibration, DatasetSplitManifest, HiddenGTStates
from benchmarks.preregistration import PreregistrationConfig, save_preregistration
from evaluation.stage1_eval import (
    build_comparison_report,
    evaluate_batch,
    evaluate_sample,
    render_comparison_markdown,
)
from scripts.data.generate_offline_fixtures import generate_offline_fixtures
from sim.execution_modes import DualEngineExecutor, ExecutionCondition
from sim.templates import build_pick_place_ewr, build_push_ewr


def test_stage1_evaluator_3d_2d_and_comparisons(tmp_path: Path) -> None:
    prereg_path = tmp_path / "preregistration.yaml"
    prereg = save_preregistration(PreregistrationConfig(), prereg_path)

    fx = generate_offline_fixtures(
        raw_root=tmp_path / "raw",
        prepared_root=tmp_path / "prepared",
        manifests_dir=tmp_path / "manifests",
        stage2_tasks_dir=tmp_path / "stage2_tasks",
        prereg_path=prereg_path,
        dataset_name="eval_s1",
        update_preregistration=True,
    )
    all_samples = []
    for spath in fx["splits"].values():
        m = DatasetSplitManifest.model_validate_json(Path(spath).read_text(encoding="utf-8"))
        all_samples.extend(m.samples)
    assert len(all_samples) == 6

    anim_rollouts = {}
    phys_rollouts = {}
    for s in all_samples:
        ewr = build_pick_place_ewr(task_id=s.sample_id) if s.task_family == "pick_place" else build_push_ewr(task_id=s.sample_id)
        ex = DualEngineExecutor(ewr)
        ac_path = Path(s.action_condition_path) if s.action_condition_path else None
        if ac_path and not ac_path.is_absolute():
            ac_path = Path.cwd() / ac_path
        anim_rollouts[s.sample_id] = ex.run(
            ExecutionCondition(
                mode="animation_engine",
                seed=0,
                fps=prereg.fps,
                action_condition_path=str(ac_path) if ac_path and ac_path.is_file() else None,
                camera_calibration=s.camera_calibration,
            )
        )
        phys_rollouts[s.sample_id] = ex.run(
            ExecutionCondition(
                mode="physics_engine",
                seed=0,
                fps=prereg.fps,
                action_condition_path=str(ac_path) if ac_path and ac_path.is_file() else None,
                camera_calibration=s.camera_calibration,
            )
        )

    b_anim = evaluate_batch(all_samples, anim_rollouts, prereg, label="animation_engine")
    b_phys = evaluate_batch(all_samples, phys_rollouts, prereg, label="physics_engine")
    assert b_anim.sample_count == 6
    assert b_phys.sample_count == 6
    assert "3d_metric" in b_phys.position_spaces
    assert "normalized_2d" in b_phys.position_spaces

    rep_eng = build_comparison_report(b_anim, b_phys, comparison_type="engine_ab")
    md_eng = render_comparison_markdown(rep_eng)
    assert "Animation Engine vs Physics Engine" in md_eng
    assert "Contact Event Time Error (ms)" in md_eng
    assert "Constraint Violation Rate" in md_eng

    rep_h = build_comparison_report(b_anim, b_phys, comparison_type="harness_ab")
    md_h = render_comparison_markdown(rep_h)
    assert "Fixed Harness vs Evolved Harness" in md_h

    # Verify CLI invocation writes JSON + Markdown reports.
    manifest_file = Path(fx["splits"]["test"])
    json_out = tmp_path / "out" / "report.json"
    md_out = tmp_path / "out" / "report.md"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/eval_stage1.py",
            "--manifest",
            str(manifest_file),
            "--preregistration",
            str(prereg_path),
            "--comparison-mode",
            "both",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    assert json_out.is_file() and md_out.is_file()
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert "engine_ab" in parsed and "harness_ab" in parsed

    # Verify 2D fallback explicitly when camera is uncalibrated.
    uncalib_sample = all_samples[0].model_copy(
        update={"camera_calibration": CameraCalibration(calibrated=False)}
    )
    res_2d = evaluate_sample(uncalib_sample, phys_rollouts[uncalib_sample.sample_id], prereg)
    assert res_2d.position_space == "normalized_2d"
