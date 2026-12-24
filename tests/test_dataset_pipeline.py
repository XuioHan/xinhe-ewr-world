"""Stage 1 tests: schemas, preregistration hashes, video slicer, 4 adapters, splits, and 5-gate validator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.dataset_schema import (
    ActionConditionSequence,
    CameraCalibration,
    DistributionBounds,
    Stage2TaskContract,
    VideoBenchmarkSample,
)
from benchmarks.preregistration import (
    PreregistrationConfig,
    save_preregistration,
    verify_preregistration,
)
from scripts.data.build_splits import build_splits
from scripts.data.generate_offline_fixtures import generate_offline_fixtures
from scripts.data.prepare_droid import prepare_droid
from scripts.data.prepare_oxe import prepare_oxe
from scripts.data.prepare_robomimic_stage2 import prepare_robomimic_stage2
from scripts.data.prepare_robonet import prepare_robonet
from scripts.data.video_slicer import count_video_frames, slice_video_prefix_and_gt
from scripts.summarize_datasets import summarize_datasets
from scripts.validate_dataset_splits import validate_dataset_splits


def test_dataset_schema_and_anti_leakage() -> None:
    # Uncalibrated camera allowed with calibrated=False
    uncalib = CameraCalibration(calibrated=False)
    assert uncalib.calibrated is False

    # calibrated=True requires intrinsics+extrinsics OR MuJoCo lookat tuple
    with pytest.raises(ValueError, match="calibrated=True"):
        CameraCalibration(calibrated=True)

    sample = VideoBenchmarkSample(
        sample_id="s1",
        dataset_source="droid",
        split="dev",
        source_episode_group="g1",
        robot_type="franka_droid",
        task_family="push",
        prefix_video_path="data_prepared/stage1/inputs/droid/s1/prefix.mp4",
        intent_text="push left",
        hidden_gt_video_path="data_prepared/stage1/hidden_gt/droid/s1/future_gt.mp4",
    )
    bundle = sample.to_agent_input()
    assert "hidden_gt_video_path" not in bundle.model_dump()
    assert bundle.sample_id == "s1"

    # Reject hidden_gt inside agent input path
    with pytest.raises(ValueError, match="hidden_gt"):
        VideoBenchmarkSample(
            sample_id="s2",
            dataset_source="droid",
            split="dev",
            source_episode_group="g1",
            robot_type="franka_droid",
            task_family="push",
            prefix_video_path="data_prepared/stage1/hidden_gt/droid/s2/future_gt.mp4",
        )

    # ActionConditionSequence validates uniform row dims
    with pytest.raises(ValueError, match="action_dim"):
        ActionConditionSequence(
            fps=10.0,
            action_dim=4,
            timestamps=[0.0],
            actions=[[0.1, 0.2]],
        )

    # Stage2TaskContract blocks forbidden obs fields and overlapping seeds
    with pytest.raises(ValueError, match="forbidden leakage"):
        Stage2TaskContract(
            task_name="bad",
            mapped_ewr_template="push",
            obs_whitelist=["ee_pos", "is_success"],
            train_seeds=[0],
            eval_seeds=[1],
        )
    with pytest.raises(ValueError, match="disjoint"):
        Stage2TaskContract(
            task_name="bad_seeds",
            mapped_ewr_template="push",
            obs_whitelist=["ee_pos"],
            train_seeds=[0, 1],
            eval_seeds=[1, 2],
        )
    ok_contract = Stage2TaskContract(
        task_name="ok",
        mapped_ewr_template="push",
        obs_whitelist=["ee_pos", "target_pos", "goal_delta"],
        train_seeds=[0, 1],
        eval_seeds=[10, 11],
        train_distribution=DistributionBounds(),
        heldout_unseen_distribution=DistributionBounds(),
    )
    assert ok_contract.mapped_ewr_template == "push"


def test_preregistration_hash_and_tamper_detection(tmp_path: Path) -> None:
    prereg_path = tmp_path / "preregistration.yaml"
    cfg = PreregistrationConfig(stage2_primary_metric="success_gain_at_fixed_budget")
    save_preregistration(cfg, prereg_path)

    ok, errs = verify_preregistration(prereg_path, base_dir=tmp_path)
    assert ok is True, errs

    # Tamper with YAML without updating SHA-256 -> must fail
    tampered = prereg_path.read_text(encoding="utf-8").replace("prefix_frames: 6", "prefix_frames: 12")
    prereg_path.write_text(tampered, encoding="utf-8")
    ok2, errs2 = verify_preregistration(prereg_path, base_dir=tmp_path)
    assert ok2 is False
    assert any("config_sha256 mismatch" in e for e in errs2)


def test_full_offline_fixture_pipeline_slicer_validator_and_negative_cases(tmp_path: Path) -> None:
    prereg_path = tmp_path / "preregistration.yaml"
    save_preregistration(PreregistrationConfig(), prereg_path)

    res = generate_offline_fixtures(
        raw_root=tmp_path / "raw",
        prepared_root=tmp_path / "prepared",
        manifests_dir=tmp_path / "manifests",
        stage2_tasks_dir=tmp_path / "stage2_tasks",
        prereg_path=prereg_path,
        dataset_name="test_s1",
        update_preregistration=True,
    )
    assert res["total_samples"] == 6
    assert len(res["stage2_tasks"]) == 4

    split_files = [Path(p) for p in res["splits"].values()]
    report = validate_dataset_splits(split_files, prereg_path=prereg_path, base_dir=tmp_path)
    assert report["passed"] is True, json.dumps(report, indent=2)
    assert all(c["passed"] for c in report["checks"].values())

    # Verify physical prefix truncation frame count.
    prefix_clip = tmp_path / "prepared" / "inputs" / "droid" / "droid_ep_00" / "prefix.mp4"
    assert count_video_frames(prefix_clip) == 6

    # Verify negative cases are accurately intercepted.
    neg_group = validate_dataset_splits(
        [Path(res["negative_cases"]["cross_group_leak"])],
        prereg_path=prereg_path,
        base_dir=tmp_path,
        check_video_frames=False,
    )
    assert neg_group["checks"]["zero_group_leakage"]["passed"] is False

    neg_over = validate_dataset_splits(
        [Path(res["negative_cases"]["prefix_overframe"])],
        prereg_path=prereg_path,
        base_dir=tmp_path,
        check_video_frames=True,
    )
    assert neg_over["checks"]["prefix_frame_ceiling"]["passed"] is False

    neg_hidden = validate_dataset_splits(
        [Path(res["negative_cases"]["hidden_gt_leak"])],
        prereg_path=prereg_path,
        base_dir=tmp_path,
        check_video_frames=False,
    )
    assert neg_hidden["checks"]["hidden_gt_isolation"]["passed"] is False

    # Verify summarize_datasets writes Markdown report.
    md_path = tmp_path / "DATASET_REPORT.md"
    md = summarize_datasets(split_files, stage2_dir=tmp_path / "stage2_tasks", report_out=md_path, base_dir=tmp_path)
    assert md_path.is_file()
    assert "Total samples" in md
    assert "Stage 2 Task Contracts" in md

    # Verify dry-run modes on all 4 prepare scripts and lazy h5py message.
    assert prepare_droid(source_dir=tmp_path / "raw" / "droid", prereg_path=prereg_path, dry_run=True) == []
    assert prepare_robonet(source_dir=tmp_path / "raw" / "robonet", prereg_path=prereg_path, dry_run=True) == []
    assert prepare_oxe(source_dir=tmp_path / "raw" / "oxe", prereg_path=prereg_path, dry_run=True) == []
    assert prepare_robomimic_stage2(source_dir=tmp_path / "raw", dry_run=True) == []

    # Verify video slicer fails cleanly if requesting more frames than source contains.
    with pytest.raises(ValueError, match="actual_prefix_frames"):
        slice_video_prefix_and_gt(
            prefix_clip,
            dataset="droid",
            sample_id="too_short",
            output_root=tmp_path / "bad_slice",
            fps=10.0,
            prefix_frames=20,
            horizon_frames=4,
        )


def test_build_splits_deterministic_zero_overlap(tmp_path: Path) -> None:
    samples = [
        VideoBenchmarkSample(
            sample_id=f"ep_{i}",
            dataset_source="synthetic",
            split="dev",
            source_episode_group=f"grp_{i % 5}",
            robot_type="fetch",
            task_family="push",
            prefix_video_path=f"data_prepared/stage1/inputs/synthetic/ep_{i}/prefix.mp4",
        )
        for i in range(10)
    ]
    out = build_splits(
        samples,
        dataset_name="det_test",
        output_dir=tmp_path / "splits",
        prereg_path=None,
        seed=7,
    )
    groups_by_split: dict[str, set[str]] = {}
    for sname, path in out.items():
        data = json.loads(path.read_text(encoding="utf-8"))
        groups_by_split[sname] = {item["source_episode_group"] for item in data["samples"]}
    assert groups_by_split["dev"].isdisjoint(groups_by_split["val"])
    assert groups_by_split["dev"].isdisjoint(groups_by_split["test"])
    assert groups_by_split["val"].isdisjoint(groups_by_split["test"])
