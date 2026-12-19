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
