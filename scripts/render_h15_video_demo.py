"""H15_HF Offline ($0 API) Video Demo Renderer.

Generates under `harness_runs/h15_rsi_closed_loop/` and stages into the artifact directory:
  1. 5 `evolved_harness` Real-vs-Sim split GIFs (`t1..t5_h15.gif`)
  2. Concatenated 5-video MP4 (`h15_flagship_5videos_demo.mp4`, 10 FPS)
  3. 2 animated side-by-side Before-vs-After GIFs:
     - `h15_t1_before_after_fix.gif` (T1: 33mm clipping FAIL -> 0.0mm clean PASS)
     - `h15_t5_before_after_fix.gif` (T5: bottle-top stacking z=0.270m FAIL -> tabletop beside bottle z=0.042m PASS)
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from harness.hf_resilience import auto_calibrate_spec_on_prefix, auto_repair_visual_clipping_and_semantics
from scripts.run_h11_flagship_and_6series_benchmark import (
    _font,
    _load_full_episode,
    _save_split_gif_and_frames,
)
from scripts.run_h12_grounded_polish_benchmark import H12_TASKS
from scripts.run_h15_rsi_closed_loop import _eval_hf_world, _load_5_source_specs
from trajectory_harness.media import mp4_writer

RUN_ROOT = REPO_ROOT / "harness_runs" / "h15_rsi_closed_loop"
ART_DIR = Path(r"C:\Users\27367\.gemini\antigravity\brain\77872134-37a8-4d40-956c-710a3e63ea7a")


def _render_side_by_side_fix_gif(
    *,
    title: str,
    real_frames: list[np.ndarray],
    before_frames: list[np.ndarray],
    after_frames: list[np.ndarray],
    before_lbl: str,
    after_lbl: str,
    out_path: Path,
) -> Path:
    n = min(len(real_frames), len(before_frames), len(after_frames))
    tw, th = 240, 180
    pad = 8
    hdr = 48
    W = pad * 4 + tw * 3
    H = hdr + th + pad
    f_t = _font(14)
    f_s = _font(11)
    pil_frames: list[Image.Image] = []
    for i in range(n):
        canvas = Image.new("RGB", (W, H), (14, 18, 26))
        draw = ImageDraw.Draw(canvas)
        draw.text((pad, 6), f"{title}  |  t={i * 0.1:.1f}s", font=f_t, fill=(245, 248, 255))
        draw.text((pad, 27), "LEFT: Real Video   |   CENTER: BEFORE fixed_harness (FAIL)   |   RIGHT: AFTER evolved_harness (PASS)", font=f_s, fill=(160, 214, 252))
        for ci, (arr, lbl, col) in enumerate(
            (
                (real_frames[i], "REAL VIDEO", (245, 204, 96)),
                (before_frames[i], before_lbl, (246, 118, 108)),
                (after_frames[i], after_lbl, (94, 224, 152)),
            )
        ):
            x = pad + ci * (tw + pad)
            canvas.paste(Image.fromarray(arr).resize((tw, th), Image.Resampling.BILINEAR), (x, hdr))
            draw.rectangle([x + 2, hdr + 2, x + tw - 4, hdr + 18], fill=(10, 14, 22))
            draw.text((x + 6, hdr + 4), lbl, font=f_s, fill=col)
        pil_frames.append(canvas)
    # Hold last frame briefly
    pil_frames.extend([pil_frames[-1]] * 8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=100, loop=0)
    print(f"[H15 VIDEO] Saved before/after GIF -> {out_path.name} ({len(pil_frames)} frames)", flush=True)
    return out_path


def main() -> None:
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    sources = _load_5_source_specs()
    all_mp4_frames: list[np.ndarray] = []

    for tmeta in H12_TASKS:
        slug = tmeta["slug"]
        ep = _load_full_episode(REPO_ROOT / tmeta["raw_video"], REPO_ROOT / tmeta["raw_actions"], tmeta["prefix_sec"])
        spec_raw, _lsum = sources[slug]

        spec_ev, heal_fixes = auto_repair_visual_clipping_and_semantics(spec_raw)
        if any(fx.startswith(("trimmed_", "shifted_")) for fx in heal_fixes):
            spec_ev, _cal_info = auto_calibrate_spec_on_prefix(
                spec_ev,
                np.stack(ep["frames"][: ep["n_prefix"]], axis=0),
                prefix_actions=ep["actions"][: ep["n_prefix"]],
            )

        j_ev, ao_ev, pf_ev, rf_ev, pace = _eval_hf_world(
            label=f"h15_video_{slug}",
            spec=spec_ev,
            ep=ep,
            expected_robot=tmeta["expected_robot"],
            expected_skill=tmeta["expected_skill"],
            expected_scene_style=tmeta["expected_scene_style"],
            allow_legacy_stacking=False,
            render_wh=(240, 180),
        )
        assert j_ev.passed_strict_gate, f"Unexpected strict gate regression on {slug}: {j_ev.hard_gate_failures}"
        pr = j_ev.physics_robustness
        gif_path = RUN_ROOT / f"{slug}_h15.gif"
        clip_frames = _save_split_gif_and_frames(
            title=tmeta["short_title"],
            ep=ep,
            sim_pref_frames=pf_ev,
            sim_fut_frames=ao_ev["frames"],
            real_fut_10hz=rf_ev,
            auto_out=ao_ev,
            judgment=j_ev,
            routing_tag=f"H15:RSI|PeakClip={pr.peak_rollout_visual_clip_mm:.1f}mm|pace={pace['recommended_pacing_profile']}",
            gif_path=gif_path,
        )
        all_mp4_frames.extend(clip_frames)
        all_mp4_frames.extend([clip_frames[-1]] * 8)
        print(f"[H15 VIDEO] Rendered {gif_path.name} | Grade {j_ev.grade} ({j_ev.composite_score:.1f}) | PeakClip={pr.peak_rollout_visual_clip_mm:.1f}mm | DR={pr.perturbed_success_count}/5", flush=True)

        # Render side-by-side animated Before-vs-After GIFs for T1 & T5
        if slug in ("t1_droid_marker_pot", "t5_fractal_push_can"):
            j_fix, ao_fix, pf_fix, rf_fix, _pfix = _eval_hf_world(
                label=f"h15_video_before_{slug}",
                spec=spec_raw,
                ep=ep,
                expected_robot=tmeta["expected_robot"],
                expected_skill=tmeta["expected_skill"],
                expected_scene_style=tmeta["expected_scene_style"],
                allow_legacy_stacking=(slug == "t5_fractal_push_can"),
                legacy_open_wall_back=(slug == "t1_droid_marker_pot"),
                render_wh=(240, 180),
            )
            real_full = list(ep["frames"][: ep["n_prefix"]]) + list(rf_fix)
            before_full = list(pf_fix) + list(ao_fix["frames"])
            after_full = list(pf_ev) + list(ao_ev["frames"])
            b_lbl = (
                f"FAIL: PeakClip={j_fix.physics_robustness.peak_rollout_visual_clip_mm:.1f}mm"
                if slug == "t1_droid_marker_pot"
                else "FAIL: Stacked z=0.270m"
            )
            a_lbl = (
                f"PASS: PeakClip={pr.peak_rollout_visual_clip_mm:.1f}mm"
                if slug == "t1_droid_marker_pot"
                else "PASS: Tabletop z=0.042m"
            )
            short_tag = "t1" if slug == "t1_droid_marker_pot" else "t5"
            _render_side_by_side_fix_gif(
                title=f"H15 RSI Fix — {tmeta['short_title']}",
                real_frames=real_full,
                before_frames=before_full,
                after_frames=after_full,
                before_lbl=b_lbl,
                after_lbl=a_lbl,
                out_path=RUN_ROOT / f"h15_{short_tag}_before_after_fix.gif",
            )

    mp4_path = RUN_ROOT / "h15_flagship_5videos_demo.mp4"
    mp4_path.unlink(missing_ok=True)
    h_m, w_m, _ = all_mp4_frames[0].shape
    mw, mh = (w_m if w_m % 2 == 0 else w_m + 1), (h_m if h_m % 2 == 0 else h_m + 1)
    with mp4_writer(mp4_path, width=mw, height=mh, fps=10.0) as stream:
        for fr in all_mp4_frames:
            if fr.shape[1] != mw or fr.shape[0] != mh:
                buf = np.zeros((mh, mw, 3), dtype=np.uint8)
                buf[: fr.shape[0], : fr.shape[1]] = fr
                stream.write(buf.tobytes())
            else:
                stream.write(fr.tobytes())
    print(f"[H15 VIDEO] Saved 5-video MP4 -> {mp4_path} ({len(all_mp4_frames)} frames)", flush=True)

    ART_DIR.mkdir(parents=True, exist_ok=True)
    for name in (
        "h15_flagship_5videos_demo.mp4",
        "h15_t1_before_after_fix.gif",
        "h15_t5_before_after_fix.gif",
        "t1_droid_marker_pot_h15.gif",
        "t5_fractal_push_can_h15.gif",
    ):
        src = RUN_ROOT / name
        dst = ART_DIR / name
        assert src.is_file(), f"Missing {src}"
        shutil.copy2(src, dst)
        print(f"[H15 VIDEO] Staged {name} -> {dst}", flush=True)


if __name__ == "__main__":
    main()
