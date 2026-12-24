"""End-to-end tests for the unified real-video-prefix + intent -> interactive EWR -> 7-layer -> RSI pipeline."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from adapters import (
    AdapterResponse,
    ManualBridgeAdapter,
    OpenAICompatibleAdapter,
    PrefixReuseAdapter,
    ResponseCache,
)
from benchmarks.video_tasks import (
    VideoTaskSpec,
    load_intent20_video_tasks,
    make_custom_video_task,
)
from ewr.schema import ObservationConfig, VideoConditioningMeta
from ewr.video_bridge import (
    encode_real_video_prefix,
    infer_intent_direction_xy,
    sol_episode_to_ewr,
    sol_model_to_ewr,
)
from harness import PlaybookStore, run_video_harness
from trajectory_harness.media import mp4_writer
from validators.pipeline import validate_ewr


def _write_test_mp4(path: Path, *, num_frames: int = 10, width: int = 96, height: int = 96) -> Path:
    """Create a small valid MP4 clip via FFmpeg for testing strict prefix-only decoding."""
    with mp4_writer(path, width, height, 10.0) as stream:
        for i in range(num_frames):
            frame = np.full((height, width, 3), 40, dtype=np.uint8)
            x = min(width - 14, 10 + i * 6)
            frame[36:56, x : x + 12] = (220, 80, 60)
            stream.write(frame.tobytes())
    return path


def _sample_sol_model_dict() -> dict:
    return {
        "scene": {
            "camera": {
                "target": [0.0, 0.0, 0.12],
                "distance": 0.9,
                "azimuth": 90.0,
                "elevation": -30.0,
                "fovy": 45.0,
            },
            "floor_color": [0.72, 0.68, 0.60],
            "bodies": [
                {
                    "name": "table",
                    "shape": "box",
                    "size": [0.45, 0.45, 0.02],
                    "color": [0.72, 0.68, 0.60],
                    "poses": [{"t": 0.0, "xyz": [0.0, 0.0, -0.02], "rpy": [0.0, 0.0, 0.0]}],
                },
                {
                    "name": "palm",
                    "shape": "box",
                    "size": [0.03, 0.02, 0.015],
                    "color": [0.25, 0.25, 0.28],
                    "poses": [{"t": 0.0, "xyz": [0.10, 0.0, 0.05], "rpy": [0.0, 0.0, 0.0]}],
                },
                {
                    "name": "plush_toy",
                    "shape": "capsule",
                    "size": [0.022, 0.025],
                    "color": [0.85, 0.30, 0.22],
                    "poses": [{"t": 0.0, "xyz": [0.0, 0.0, 0.022], "rpy": [90.0, 0.0, 0.0]}],
                },
                {
                    "name": "side_prop",
                    "shape": "sphere",
                    "size": [0.024],
                    "color": [0.20, 0.60, 0.85],
                    "poses": [{"t": 0.0, "xyz": [0.0, 0.15, 0.024], "rpy": [0.0, 0.0, 0.0]}],
                },
            ],
        },
        "rigid_group": ["palm"],
        "supported": ["plush_toy", "side_prop"],
        "movable": ["plush_toy"],
        "state": {
            "palm_px": [110.0, 96.0],
            "velocity_px_s": [-40.0, 0.0],
            "cue": "gripper palm right of plush toy",
        },
        "rule": {
            "gain": 1.0,
            "damping_per_s": 0.0,
            "turn_deg_s": 0.0,
            "turn_delay_s": 0.0,
            "segments": [{"end_s": 0.5, "target_px_s": [-50.0, 0.0]}],
        },
    }


def test_intent20_manifest_loader_and_anti_leakage() -> None:
    tasks = load_intent20_video_tasks()
    assert len(tasks) == 20
    assert all(t.video_sha256 for t in tasks)
    assert all(t.intent_prompt.startswith("机械臂") for t in tasks)

    blind_tasks = load_intent20_video_tasks(blind=True, limit=5)
    assert len(blind_tasks) == 5
    assert all(t.intent_prompt == "" for t in blind_tasks)

    assert infer_intent_direction_xy("机械臂试着把玩偶往左推。")[0] < 0
    assert infer_intent_direction_xy("机械臂往右移动后折向左侧。")[0] < 0
    assert infer_intent_direction_xy("机械臂朝镜头方向移动。")[1] < 0

    for forbidden in ("source_video", "video_id", "intent_prompt"):
        with pytest.raises(ValueError, match="forbidden leakage field"):
            ObservationConfig(fields=["ee_pos", forbidden])


def test_unified_multimodal_adapters_sol_protocol_and_manual_frame_export(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://llm-api.net/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-sol-test")

    cache = ResponseCache(tmp_path / "prior" / "responses")
    adapter = OpenAICompatibleAdapter(
        model="gpt-6.2-sol",
        max_cost_usd=0.5,
        cache=cache,
    )

    seen_kwargs: list[dict] = []

    def fake_create(**kwargs):
        seen_kwargs.append(dict(kwargs))
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='{"ok": true}'),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(prompt_tokens=200, completion_tokens=50),
        )

    adapter._client.chat.completions.create = fake_create  # type: ignore[method-assign]

    fake_jpg_b64 = base64.b64encode(b"\xff\xd8\xff\xe0test-jpeg-bytes").decode("ascii")
    mm_messages = [
        {"role": "system", "content": "sys"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "TASK_ID: stanford_fetch_traj1167\n机械臂试着把玩偶往左推。"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{fake_jpg_b64}"}},
            ],
        },
    ]
    resp = adapter.generate("build", mm_messages, None, 1024, 0.5, seed=0)
    assert resp.parsed_json == {"ok": True}
    assert seen_kwargs[0]["max_completion_tokens"] == 1024
    assert seen_kwargs[0]["reasoning_effort"] == "low"
    assert "seed" not in seen_kwargs[0]

    # PrefixReuseAdapter hits the prior response directory with zero live calls.
    reuser = PrefixReuseAdapter(None, tmp_path / "prior", model="gpt-6.2-sol", base_url="https://llm-api.net/v1")
    reused = reuser.generate("build", mm_messages, None, 1024, 0.5, seed=0)
    assert reused.cached is True
    assert reused.parsed_json == {"ok": True}

    # ManualBridgeAdapter writes base64 frames to .jpg files instead of dumping raw base64 into Markdown.
    prompt_dir = tmp_path / "manual_prompts"
    replies_dir = tmp_path / "manual_replies"
    replies_dir.mkdir()
    (replies_dir / "stanford_fetch_traj1167_round1.json").write_text('{"ok": 1}', encoding="utf-8")
    manual = ManualBridgeAdapter(prompt_dir=prompt_dir, responses_dir=replies_dir)
    mresp = manual.generate("ewr_video_generator", mm_messages, None, 1024, 1.0)
    assert mresp.parsed_json == {"ok": 1}
    assert (prompt_dir / "stanford_fetch_traj1167_round1_frame_01.jpg").is_file()
    md_text = (prompt_dir / "stanford_fetch_traj1167_round1_prompt.md").read_text(encoding="utf-8")
    assert "stanford_fetch_traj1167_round1_frame_01.jpg" in md_text
    assert fake_jpg_b64 not in md_text


def test_sol_model_to_interactive_ewr_passes_all_7_validation_layers(tmp_path: Path) -> None:
    sol_model = _sample_sol_model_dict()
    ewr = sol_model_to_ewr(
        sol_model,
        task_id="stanford_fetch_traj1167",
        intent_prompt="机械臂试着把玩偶往左推。",
        source_video=VideoConditioningMeta(
            video_id="stanford_fetch_traj1167",
            prefix_frames=6,
            cut_frame=5,
            intent_prompt="机械臂试着把玩偶往左推。",
        ),
    )

    assert ewr.task.template == "push"
    assert ewr.task.target_entity == "plush_toy"
    assert ewr.task.source_video is not None
    assert ewr.task.source_video.intent_prompt == "机械臂试着把玩偶往左推。"
    # Lying-flat capsule should be preserved and validated cleanly through all 7 layers.
    plush = next(o for o in ewr.entities.objects if o.name == "plush_toy")
    assert plush.shape == "capsule"

    report = validate_ewr(ewr, replay_seeds=5, replay_steps=50)
    assert report.passed is True, report.summary_text()
    assert len(report.layers) == 7

    # Also test loading directly from a Sol episode directory.
    ep_dir = tmp_path / "stanford_fetch_traj1167"
    (ep_dir / "history").mkdir(parents=True)
    (ep_dir / "history" / "model.json").write_text(json.dumps(sol_model), encoding="utf-8")
    (ep_dir / "condition.json").write_text(
        json.dumps({"id": "stanford_fetch_traj1167", "instruction": "机械臂试着把玩偶往左推。", "cut": 6}),
        encoding="utf-8",
    )
    bridged = sol_episode_to_ewr(ep_dir)
    assert bridged.task.task_id == "stanford_fetch_traj1167"
    assert validate_ewr(bridged, replay_seeds=3, replay_steps=30).passed is True


def test_real_video_prefix_direct_ewr_and_sol_bridge_end_to_end(tmp_path: Path) -> None:
    mp4_path = _write_test_mp4(tmp_path / "real_fetch_clip.mp4", num_frames=10)

    # 1. Verify strict prefix-only FFmpeg decoding (prefix_frames=6 < total 10 frames).
    vtask_fault = make_custom_video_task(
        mp4_path,
        "机械臂试着把玩偶往左推。",
        task_id="real_clip_repair",
        prefix_frames=6,
        sample_frames=4,
        category="video_fix_clipping",
    )
    blocks, records, meta = encode_real_video_prefix(vtask_fault)
    assert len(records) == 4
    assert max(r["frame"] for r in records) <= 5  # strictly within prefix_frames=6
    assert any(b.get("type") == "image_url" for b in blocks)
    assert meta["prefix_frames"] == 6

    # 2. Direct-EWR video-intent closed loop: Round-1 clipping -> Round-2 repair -> Playbook + WorldBank.
    wb_direct = tmp_path / "wb_direct"
    pb_direct = tmp_path / "playbook_direct.json"
    res_direct = run_video_harness(
        video_tasks=[vtask_fault],
        adapter_name="mock",
        video_pipeline="direct-ewr",
        world_bank_dir=wb_direct,
        playbook_path=pb_direct,
        max_rounds=3,
        replay_seeds=3,
        require_video_file=True,
        verbose=False,
    )
    assert res_direct.input_mode == "video-intent"
    assert res_direct.video_pipeline == "direct-ewr"
    assert res_direct.passed_tasks == 1
    assert res_direct.results[0].repaired is True
    assert res_direct.results[0].rounds_used == 2
    assert (wb_direct / "real_clip_repair" / "ewr.json").is_file()
    pb = PlaybookStore(pb_direct)
    assert len(pb.doc.entries) == 1
    assert pb.doc.entries[0].category == "geometry"

    # 3. Sol-Bridge two-stage closed loop: existing Sol model.json -> lifted EWR -> passes Round 1 (0 extra LLM calls).
    sol_ep_dir = tmp_path / "sol_runs" / "stanford_fetch_traj1167"
    (sol_ep_dir / "history").mkdir(parents=True)
    (sol_ep_dir / "history" / "model.json").write_text(
        json.dumps(_sample_sol_model_dict()), encoding="utf-8"
    )
    vtask_sol = VideoTaskSpec(
        task_id="stanford_fetch_traj1167",
        intent_prompt="机械臂试着把玩偶往左推。",
        template="push",
        video_path=str(mp4_path),
        prefix_frames=6,
        cut_frame=5,
        sol_run_dir=str(sol_ep_dir),
    )
    wb_bridge = tmp_path / "wb_bridge"
    res_bridge = run_video_harness(
        video_tasks=[vtask_sol],
        adapter_name="mock",
        video_pipeline="sol-bridge",
        world_bank_dir=wb_bridge,
        playbook_path=tmp_path / "playbook_bridge.json",
        max_rounds=3,
        replay_seeds=3,
        require_video_file=True,
        verbose=False,
    )
    assert res_bridge.passed_tasks == 1
    assert res_bridge.pass_at_1 == 1.0
    assert res_bridge.results[0].rounds_used == 1
    saved_ewr = json.loads((wb_bridge / "stanford_fetch_traj1167" / "ewr.json").read_text(encoding="utf-8"))
    assert saved_ewr["task"]["source_video"]["sol_source_dir"] == str(sol_ep_dir.resolve())


def test_h3_targeted_diagnostics_cover_keyerror_corridor_dynamics_and_standoff() -> None:
    from harness.video_pipeline import (
        _build_targeted_compile_and_dynamics_hints,
        _build_targeted_geometry_hints,
        _build_targeted_unsolvable_hints,
    )
    from validators.types import LayerResult, ValidationReport

    # 1. KeyError on missing observation field ('target_pos')
    bad_obs_ewr = json.dumps(
        {
            "entities": {
                "table": {"top_z": 0.0},
                "agent": {"kind": "cartesian_pusher", "init_pos": [0.0, -0.1, 0.03]},
                "objects": [],
                "fixtures": [],
            },
            "dynamics": {"timestep": 0.002, "solver_iterations": 50},
            "task": {"template": "drawer", "goal_pos": [0.0, 0.0, 0.0]},
            "observation": {"fields": ["ee_pos", "ee_vel"], "include_images": False},
        }
    )
    rep_key = ValidationReport(
        passed=False,
        failed_layer="compile",
        error_category="compile",
        layers=[LayerResult(layer="compile", passed=False, category="compile", message="KeyError: 'target_pos'")],
        repair_hints=["Fix MJCF compilation errors"],
    )
    hints_key = _build_targeted_compile_and_dynamics_hints(rep_key, bad_obs_ewr)
    assert any("target_pos" in h and "goal_delta" in h and "joint_pos" in h for h in hints_key)

    # 2. Push corridor blockage by static bin & oversized push target
    blocked_push_ewr = json.dumps(
        {
            "entities": {
                "table": {"top_z": 0.0},
                "agent": {"kind": "cartesian_pusher", "init_pos": [0.0, -0.2, 0.03]},
                "objects": [
                    {
                        "name": "target",
                        "shape": "box",
                        "size": [0.04, 0.06, 0.025],
                        "mass": 0.2,
                        "friction": [0.4, 0.005, 0.0001],
                        "init_pos": [0.0, -0.12, 0.0255],
                        "movable": True,
                    },
                    {
                        "name": "bin",
                        "shape": "box",
                        "size": [0.18, 0.14, 0.02],
                        "mass": 1.0,
                        "init_pos": [0.0, 0.13, 0.02],
                        "movable": False,
                    },
                ],
                "fixtures": [],
            },
            "task": {"template": "push", "target_entity": "target", "goal_pos": [0.0, 0.02, 0.0255], "goal_tolerance": 0.04},
            "observation": {"fields": ["ee_pos", "ee_vel", "target_pos", "goal_delta"]},
        }
    )
    hints_push = _build_targeted_unsolvable_hints(blocked_push_ewr, include_h2_checks=True, include_h3_checks=True)
    assert any("bin" in h and "corridor" in h for h in hints_push)
    assert any("XY half-extent" in h for h in hints_push)

    # 3. Dynamics acceleration explosion hint with light clutter detection
    dyn_ewr = json.dumps(
        {
            "entities": {
                "table": {"top_z": 0.0},
                "objects": [
                    {"name": "target", "movable": True, "mass": 0.2},
                    {"name": "yellow_ball", "movable": True, "mass": 0.055},
                ],
            },
            "dynamics": {"timestep": 0.002, "solver_iterations": 50},
            "task": {"template": "pick_place", "target_entity": "target"},
            "observation": {"fields": ["ee_pos", "ee_vel", "target_pos", "goal_delta", "gripper_width"]},
        }
    )
    rep_dyn = ValidationReport(
        passed=False,
        failed_layer="dynamics",
        error_category="dynamics",
        layers=[LayerResult(layer="dynamics", passed=False, category="dynamics", message="max(|qacc|)=6402.7 > 5000.0")],
    )
    hints_dyn = _build_targeted_compile_and_dynamics_hints(rep_dyn, dyn_ewr)
    assert any("yellow_ball" in h and "solver_iterations=100" in h for h in hints_dyn)

    # 4. Agent-on-target geometry standoff hint
    colliding_push_ewr = json.dumps(
        {
            "entities": {
                "table": {"name": "table", "size": [0.45, 0.45, 0.04], "top_z": 0.0},
                "agent": {
                    "name": "agent",
                    "kind": "cartesian_pusher",
                    "init_pos": [0.0, -0.12, 0.035],
                    "workspace_min": [-0.3, -0.3, 0.012],
                    "workspace_max": [0.3, 0.3, 0.3],
                },
                "objects": [
                    {
                        "name": "target",
                        "shape": "box",
                        "size": [0.03, 0.03, 0.025],
                        "mass": 0.2,
                        "friction": [0.4, 0.005, 0.0001],
                        "init_pos": [0.0, -0.12, 0.0255],
                        "movable": True,
                    }
                ],
                "fixtures": [],
            },
            "relations": [],
            "dynamics": {"timestep": 0.0015, "frame_skip": 10, "integrator": "implicitfast", "solver_iterations": 80},
            "task": {
                "task_id": "t_geo",
                "template": "push",
                "description": "Push box.",
                "target_entity": "target",
                "goal_pos": [0.0, 0.04, 0.0255],
                "goal_tolerance": 0.04,
                "max_steps": 140,
            },
            "observation": {"fields": ["ee_pos", "ee_vel", "target_pos", "goal_delta"], "include_images": False},
            "randomization": {},
        }
    )
    geo_hints = _build_targeted_geometry_hints(colliding_push_ewr, include_h3_checks=True)
    assert any("Agent overlaps" in h and "agent.init_pos" in h for h in geo_hints)


def test_h4_preflight_normalizer_fixes_mechanical_errors_safely() -> None:
    from harness.video_pipeline import _h4_preflight_normalize_ewr

    spec = VideoTaskSpec(
        task_id="norm_test",
        intent_prompt="Push the capsule forward",
        template="push",
        workspace_min=[-0.3, -0.3, 0.012],
        workspace_max=[0.3, 0.3, 0.3],
    )

    # Malformed JSON passes through untouched
    raw_bad = "{not valid json"
    out_bad, notes_bad = _h4_preflight_normalize_ewr(raw_bad, spec)
    assert out_bad == raw_bad
    assert notes_bad == []

    # Horizontal capsule overlap + forbidden obs + missing core obs + z < workspace_min[2] + dyn floors
    raw_ewr = json.dumps(
        {
            "entities": {
                "table": {"name": "table", "size": [0.45, 0.45, 0.04], "top_z": 0.0},
                "agent": {
                    "kind": "cartesian_pusher",
                    "init_pos": [-0.08, 0.0, 0.03],
                    "workspace_min": [-0.3, -0.3, 0.012],
                    "workspace_max": [0.3, 0.3, 0.3],
                },
                "objects": [
                    {
                        "name": "plush",
                        "shape": "capsule",
                        "size": [0.025, 0.055],
                        "mass": 0.08,
                        "init_pos": [0.0, 0.0, 0.0255],
                        "init_quat": [0.7071, 0.0, 0.7071, 0.0],
                        "movable": True,
                    },
                    {
                        "name": "flat_spatula",
                        "shape": "box",
                        "size": [0.012, 0.045, 0.008],
                        "mass": 0.18,
                        "init_pos": [0.12, -0.07, 0.0085],
                        "movable": False,
                    },
                ],
                "fixtures": [],
            },
            "dynamics": {"timestep": 0.002, "solver_iterations": 50, "contact_damping_ratio": 1.0},
            "task": {
                "task_id": "norm_test",
                "template": "push",
                "target_entity": "plush",
                "goal_pos": [0.12, 0.0, 0.0255],
            },
            "observation": {"fields": ["ee_pos", "object_id", "intent_prompt"], "include_images": True},
        }
    )
    out_str, notes = _h4_preflight_normalize_ewr(raw_ewr, spec)
    out = json.loads(out_str)
    assert out["observation"]["include_images"] is False
    assert "object_id" not in out["observation"]["fields"]
    assert "intent_prompt" not in out["observation"]["fields"]
    for req in ("ee_pos", "ee_vel", "target_pos", "goal_delta"):
        assert req in out["observation"]["fields"]
    assert out["dynamics"]["timestep"] == 0.0015
    assert out["dynamics"]["solver_iterations"] == 80
    assert out["dynamics"]["contact_damping_ratio"] == 1.2
    assert out["entities"]["objects"][0]["mass"] == 0.15
    assert out["entities"]["objects"][1]["init_pos"][2] >= 0.012
    # Horizontal capsule has half_x = 0.025 + 0.055 = 0.080 -> agent must be pushed back <= -0.140
    assert out["entities"]["agent"]["init_pos"][0] <= -0.14
    assert len(notes) >= 6


def test_h5_distilled_prompt_prefix_compression_and_skill_scoping(tmp_path: Path) -> None:
    from harness.video_pipeline import _extract_template_scoped_skill, build_video_initial_messages

    mp4_path = _write_test_mp4(tmp_path / "h5_prefix.mp4", num_frames=10, width=160, height=120)
    spec = VideoTaskSpec(
        task_id="h5_clip",
        intent_prompt="Push the block forward",
        template="push",
        video_path=str(mp4_path),
        prefix_frames=6,
        sample_frames=6,
    )
    skill_md = (
        "# Task Skill: `pick_place`\n"
        "## Verified parameters\n- pp_only\n"
        "# Task Skill: `push`\n"
        "## Judging\n- skip me\n"
        "## Verified parameters\n- push_only_param\n"
        "## Common failures and fixes\n- push_only_fix\n"
        "## Typical step costs\n- skip cost\n"
    )
    scoped = _extract_template_scoped_skill(skill_md, "push")
    assert "push_only_param" in scoped
    assert "push_only_fix" in scoped
    assert "pp_only" not in scoped
    assert "skip me" not in scoped

    msgs_h4, meta_h4 = build_video_initial_messages(spec, "pb", harness_version="H4", skill_context=skill_md)
    msgs_h5, meta_h5 = build_video_initial_messages(spec, "pb", harness_version="H5", skill_context=skill_md)
    assert meta_h5["sampled_frames"] == 3
    assert meta_h5["max_edge"] == 384
    assert max(r["frame"] for r in meta_h5["frame_records"]) <= 5  # strict prefix boundary
    assert len(msgs_h5[0]["content"]) < len(msgs_h4[0]["content"])


def test_h5_preflight_normalizer_aliases_drawer_close_and_solid_goal() -> None:
    from harness.video_pipeline import _h5_preflight_normalize_ewr

    spec_drawer = VideoTaskSpec(task_id="d_close", intent_prompt="close middle drawer", template="drawer")
    # Malformed JSON passthrough
    assert _h5_preflight_normalize_ewr("{bad", spec_drawer) == ("{bad", [])

    # Drawer close auto-stage + clearing stray objects + task_phase injection + obs alias mapping
    raw_drawer = json.dumps(
        {
            "entities": {
                "agent": {"kind": "cartesian_gripper", "init_pos": [0.0, -0.04, 0.055]},
                "objects": [{"name": "stray", "shape": "box", "size": [0.02, 0.02, 0.02], "init_pos": [0.0, 0.18, 0.05]}],
                "fixtures": [
                    {
                        "name": "main_drawer",
                        "kind": "drawer",
                        "base_pos": [0.0, 0.18, 0.055],
                        "box_size": [0.11, 0.10, 0.045],
                        "init_qpos": 0.16,
                    }
                ],
            },
            "dynamics": {"timestep": 0.002, "solver_iterations": 50},
            "task": {
                "task_id": "d_close",
                "template": "drawer",
                "target_entity": "main_drawer",
                "goal_joint_pos": 0.02,
            },
            "observation": {"fields": ["agent_pos", "agent_vel", "object_pos"]},
        }
    )
    out_d_str, notes_d = _h5_preflight_normalize_ewr(raw_drawer, spec_drawer)
    out_d = json.loads(out_d_str)
    assert out_d["entities"]["objects"] == []
    assert out_d["relations"] == []
    assert "randomization" in out_d
    assert out_d["task"]["stages"][0]["stage_id"] == "close_drawer"
    assert out_d["task"]["stages"][0]["goal_direction"] == "le"
    assert "name" not in out_d["task"]["stages"][0]
    for f in ("ee_pos", "ee_vel", "target_pos", "goal_delta", "gripper_width", "joint_pos", "task_phase"):
        assert f in out_d["observation"]["fields"]
    assert any("drawer.auto_close_stage" in n for n in notes_d)

    # Pick-place goal inside low static cylinder -> lift goal_pos[2] onto top surface
    spec_pp = VideoTaskSpec(task_id="pp_lift", intent_prompt="put cube on pad", template="pick_place")
    raw_pp = json.dumps(
        {
            "entities": {
                "table": {"name": "table", "size": [0.45, 0.45, 0.04], "top_z": 0.0},
                "agent": {"kind": "cartesian_gripper", "init_pos": [0.0, 0.0, 0.12]},
                "objects": [
                    {
                        "name": "cube",
                        "shape": "box",
                        "size": [0.022, 0.022, 0.022],
                        "mass": 0.2,
                        "friction": [0.5, 0.01, 0.001],
                        "init_pos": [-0.1, 0.0, 0.0225],
                        "movable": True,
                    },
                    {
                        "name": "low_pad",
                        "shape": "cylinder",
                        "size": [0.05, 0.015],
                        "mass": 1.0,
                        "init_pos": [0.1, 0.0, 0.015],
                        "movable": False,
                    },
                ],
                "fixtures": [],
            },
            "dynamics": {"timestep": 0.0015, "solver_iterations": 80, "contact_damping_ratio": 1.2},
            "task": {
                "task_id": "pp_lift",
                "template": "pick_place",
                "target_entity": "cube",
                "goal_pos": [0.1, 0.0, 0.0225],
            },
            "observation": {"fields": ["ee_pos", "ee_vel", "gripper_width", "target_pos", "goal_delta"], "include_images": False},
        }
    )
    out_pp_str, notes_pp = _h5_preflight_normalize_ewr(raw_pp, spec_pp)
    out_pp = json.loads(out_pp_str)
    # low_pad top_z = 0.015 + 0.015 = 0.030; cube half_z = 0.022 -> lifted z >= 0.052
    assert out_pp["task"]["goal_pos"][2] >= 0.052
    assert out_pp["entities"]["objects"][0]["friction"][0] >= 1.15
    assert any("pick_place.lift_goal_on_low_pad" in n for n in notes_pp)
