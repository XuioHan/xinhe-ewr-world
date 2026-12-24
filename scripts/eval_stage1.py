"""CLI for Stage 1 video/physics evaluation and defense-ready A/B comparison tables."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.dataset_schema import (
    DatasetSplitManifest,
    VideoBenchmarkSample,
    resolve_sample_path,
)
from benchmarks.preregistration import DEFAULT_PREREG_PATH, load_preregistration
from evaluation.stage1_eval import (
    build_comparison_report,
    evaluate_batch,
    render_comparison_markdown,
)
from ewr.serialization import ewr_from_json
from ewr.video_bridge import build_ewr_from_video_task_spec
from benchmarks.video_tasks import video_task_from_benchmark_sample
from sim.execution_modes import DualEngineExecutor, ExecutionCondition, UnifiedRolloutRecord


def _load_or_build_ewr(sample: VideoBenchmarkSample, worlds_dir: Path | None):
    if worlds_dir is not None:
        ewr_path = worlds_dir / sample.sample_id / "ewr.json"
        if ewr_path.is_file():
            return ewr_from_json(ewr_path.read_text(encoding="utf-8"))
    vspec = video_task_from_benchmark_sample(sample, base_dir=REPO_ROOT)
    return build_ewr_from_video_task_spec(vspec, repaired=True)


def _run_rollouts(
    samples: list[VideoBenchmarkSample],
    *,
    mode: str,
    worlds_dir: Path | None,
    prereg,
) -> dict[str, UnifiedRolloutRecord]:
    out: dict[str, UnifiedRolloutRecord] = {}
    for s in samples:
        ewr = _load_or_build_ewr(s, worlds_dir)
        ac_path = resolve_sample_path(s.action_condition_path, REPO_ROOT)
        cond = ExecutionCondition(
            mode=mode,  # type: ignore[arg-type]
            seed=0,
            fps=prereg.fps,
            action_condition_path=str(ac_path) if ac_path and ac_path.is_file() else None,
            camera_calibration=s.camera_calibration,
            horizon_steps=(s.prefix_frames + s.horizon_frames) if ac_path and ac_path.is_file() else s.horizon_frames,
            contact_force_threshold=prereg.contact_eval.normal_force_threshold,
            penetration_limit_m=prereg.contact_eval.penetration_limit_m,
        )
        out[s.sample_id] = DualEngineExecutor(ewr).run(cond)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 1 unified evaluator (JSON + Markdown).")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--preregistration", type=Path, default=DEFAULT_PREREG_PATH)
    parser.add_argument(
        "--comparison-mode",
        choices=["engine_ab", "harness_ab", "both"],
        default="engine_ab",
    )
    parser.add_argument("--worlds-a", type=Path, default=None)
    parser.add_argument("--worlds-b", type=Path, default=None)
    parser.add_argument("--ewr-dir", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=Path("harness_runs/stage1_eval/report.json"))
    parser.add_argument("--md-out", type=Path, default=Path("harness_runs/stage1_eval/report.md"))
    args = parser.parse_args()

    prereg = load_preregistration(args.preregistration)
    manifest = DatasetSplitManifest.model_validate_json(args.manifest.read_text(encoding="utf-8"))
    samples = manifest.samples

    reports = {}
    md_sections: list[str] = []

    if args.comparison_mode in ("engine_ab", "both"):
        r_anim = _run_rollouts(samples, mode="animation_engine", worlds_dir=args.ewr_dir or args.worlds_a, prereg=prereg)
        r_phys = _run_rollouts(samples, mode="physics_engine", worlds_dir=args.ewr_dir or args.worlds_a, prereg=prereg)
        b_anim = evaluate_batch(samples, r_anim, prereg, label="animation_engine", base_dir=REPO_ROOT)
        b_phys = evaluate_batch(samples, r_phys, prereg, label="physics_engine", base_dir=REPO_ROOT)
        rep_eng = build_comparison_report(b_anim, b_phys, comparison_type="engine_ab")
        reports["engine_ab"] = rep_eng.model_dump(mode="json")
        md_sections.append(render_comparison_markdown(rep_eng))

    if args.comparison_mode in ("harness_ab", "both"):
        r_fixed = _run_rollouts(samples, mode="physics_engine", worlds_dir=args.worlds_a, prereg=prereg)
        r_evol = _run_rollouts(samples, mode="physics_engine", worlds_dir=args.worlds_b, prereg=prereg)
        b_fixed = evaluate_batch(samples, r_fixed, prereg, label="fixed_harness", base_dir=REPO_ROOT)
        b_evol = evaluate_batch(samples, r_evol, prereg, label="evolved_harness", base_dir=REPO_ROOT)
        rep_h = build_comparison_report(b_fixed, b_evol, comparison_type="harness_ab")
        reports["harness_ab"] = rep_h.model_dump(mode="json")
        md_sections.append(render_comparison_markdown(rep_h))

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = "\n\n".join(md_sections)
    args.md_out.write_text(md_text, encoding="utf-8")
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
