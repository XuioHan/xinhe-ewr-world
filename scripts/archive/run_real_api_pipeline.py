"""Full real-API experiment runner using OpenAICompatibleAdapter (Responses API + disk cache).

Never prints or stores OPENAI_API_KEY in logs or reports.
Supports:
  --stage smoke  : Stage A (1 real video sample smoke check)
  --stage full   : Stages B-E (dev evolution, unseen test frozen iso-budget A/B, dual-engine eval,
                   Meta-Harness aggregation, Stage 2 real generated worlds + robomimic HDF5 MLP-BC)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adapters.cache import ResponseCache
from adapters.openai_adapter import OpenAICompatibleAdapter, load_dotenv_defaults
from benchmarks.dataset_schema import DatasetSplitManifest, VideoBenchmarkSample, resolve_sample_path
from benchmarks.preregistration import DEFAULT_PREREG_PATH, load_preregistration
from benchmarks.video_tasks import video_task_from_benchmark_sample
from evaluation.stage1_eval import (
    build_comparison_report,
    evaluate_batch,
    render_comparison_markdown,
)
from ewr.serialization import ewr_from_json
from harness.frozen_ab import FrozenHarnessSpec, run_frozen_harness_ab, seal_frozen_spec
from harness.meta_proposer import aggregate_harness_runs
from harness.promote import compute_validator_hash
from harness.video_pipeline import run_video_harness
from rl import (
    OfflineMLPBehaviorCloningPolicy,
    collect_world_trajectories,
    load_robomimic_hdf5_demos,
)
from sim.execution_modes import DualEngineExecutor, ExecutionCondition
from sim.policies import make_expert_policy


def _pick_diverse_dev_samples(samples: list[VideoBenchmarkSample], limit: int = 6) -> list[VideoBenchmarkSample]:
    """Select diverse samples covering droid, robonet, and oxe (and drawer if present)."""
    chosen: list[VideoBenchmarkSample] = []
    used_ids: set[str] = set()
    for s in samples:
        if s.task_family == "drawer":
            chosen.append(s)
            used_ids.add(s.sample_id)
            break
    by_src: dict[str, list[VideoBenchmarkSample]] = {}
    for s in samples:
        if s.sample_id not in used_ids:
            by_src.setdefault(s.dataset_source, []).append(s)
    src_order = sorted(by_src.keys())
    idx = 0
    while len(chosen) < limit and any(by_src.values()):
        src = src_order[idx % len(src_order)]
        if by_src[src]:
            pick = by_src[src].pop(0)
            chosen.append(pick)
            used_ids.add(pick.sample_id)
        idx += 1
    return chosen


def _make_adapter(cache_dir: Path, max_cost_usd: float, timeout: float = 120.0) -> OpenAICompatibleAdapter:
    return OpenAICompatibleAdapter(
        max_cost_usd=max_cost_usd,
        cache=ResponseCache(cache_dir),
        timeout=timeout,
    )


def run_stage_smoke(
    *,
    test_manifest: DatasetSplitManifest,
    cache_dir: Path,
    runs_root: Path,
    max_cost_usd: float,
) -> dict[str, Any]:
    sample = test_manifest.samples[0]
    vtask = video_task_from_benchmark_sample(sample, base_dir=REPO_ROOT)
    adapter = _make_adapter(cache_dir, max_cost_usd)
    archive_dir = runs_root / "real_api_smoke"
    res = run_video_harness(
        video_tasks=[vtask],
        adapter_name="openai",
        adapter=adapter,
        video_pipeline="direct-ewr",
        playbook_mode="none",
        strategy="iterative-repair",
        world_bank_dir=archive_dir / "world_bank",
        playbook_path=archive_dir / "playbook.json",
        max_rounds=3,
        max_cost_usd=max_cost_usd,
        replay_seeds=3,
        require_video_file=True,
        project_root=REPO_ROOT,
        verbose=True,
        run_archive_dir=archive_dir,
    )
    out = res.model_dump(mode="json")
    out["sample_id"] = sample.sample_id
    out["dataset_source"] = sample.dataset_source
    out["model"] = adapter.model
    out["wire_api"] = adapter.wire_api
    (archive_dir / "smoke_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def run_stage_full(
    *,
    dev_manifest: DatasetSplitManifest,
    test_manifest: DatasetSplitManifest,
    prereg_path: Path,
    cache_dir: Path,
    runs_root: Path,
    dev_limit: int,
    dev_max_cost_usd: float,
    ab_max_cost_usd: float,
    ab_max_calls: int,
    ab_max_tokens: int,
    report_out: Path,
) -> dict[str, Any]:
    prereg = load_preregistration(prereg_path)
    vhash = compute_validator_hash()
    model_name = os.environ.get("OPENAI_MODEL", "unknown")
    wire_api = os.environ.get("OPENAI_WIRE_API", "unknown")

    dev_samples = _pick_diverse_dev_samples(dev_manifest.samples, limit=dev_limit)
    dev_vtasks = [video_task_from_benchmark_sample(s, base_dir=REPO_ROOT) for s in dev_samples]
    dev_dir = runs_root / "real_api_dev"
    dev_pb_path = dev_dir / "playbook.json"
    dev_adapter = _make_adapter(cache_dir, dev_max_cost_usd)

    print(f"\n=== Stage B: Dev Playbook Evolution ({len(dev_vtasks)} diverse real samples, model={model_name}) ===")
    dev_res = run_video_harness(
        video_tasks=dev_vtasks,
        adapter_name="openai",
        adapter=dev_adapter,
        video_pipeline="direct-ewr",
        playbook_mode="cross_task",
        strategy="iterative-repair",
        world_bank_dir=dev_dir / "world_bank",
        playbook_path=dev_pb_path,
        max_rounds=3,
        max_cost_usd=dev_max_cost_usd,
        replay_seeds=3,
        require_video_file=True,
        project_root=REPO_ROOT,
        verbose=True,
        run_archive_dir=dev_dir,
    )

    print(f"\n=== Stage C: Frozen Iso-Budget A/B on {len(test_manifest.samples)} Unseen Test Samples ===")
    fixed_spec = seal_frozen_spec(
        FrozenHarnessSpec(
            name="fixed_harness",
            adapter_name="openai",
            playbook_mode="none",
            playbook_path=None,
            video_pipeline="direct-ewr",
            strategy="one-shot",
            max_rounds=1,
            max_calls=ab_max_calls,
            max_total_tokens=ab_max_tokens,
            max_cost_usd=ab_max_cost_usd,
            validator_sha256=vhash,
        )
    )
    evolved_spec = seal_frozen_spec(
        FrozenHarnessSpec(
            name="evolved_harness",
            adapter_name="openai",
            playbook_mode="cross_task",
            playbook_path=str(dev_pb_path),
            video_pipeline="direct-ewr",
            strategy="iterative-repair",
            max_rounds=3,
            max_calls=ab_max_calls,
            max_total_tokens=ab_max_tokens,
            max_cost_usd=ab_max_cost_usd,
            validator_sha256=vhash,
        )
    )
    ab_res = run_frozen_harness_ab(
        test_manifest=test_manifest,
        prereg=prereg,
        fixed_spec=fixed_spec,
        evolved_spec=evolved_spec,
        adapter_factory=lambda _vtasks, cap: _make_adapter(cache_dir, cap),
        runs_root=runs_root,
        run_id="real_api_ab",
        expected_validator_sha256=vhash,
        base_dir=REPO_ROOT,
        replay_seeds=3,
    )
    ab_out_dir = runs_root / "real_api_frozen_ab"
    ab_out_dir.mkdir(parents=True, exist_ok=True)
    (ab_out_dir / "report.json").write_text(json.dumps(ab_res, indent=2, ensure_ascii=False), encoding="utf-8")
    (ab_out_dir / "report.md").write_text(ab_res["markdown"], encoding="utf-8")

    evolved_wb = runs_root / "real_api_ab_evolved" / "world_bank"
    anim_rollouts, phys_rollouts = {}, {}
    generated_ewrs: list[tuple[str, Any]] = []
    for s in test_manifest.samples:
        ewr_file = evolved_wb / s.sample_id / "ewr.json"
        if not ewr_file.is_file():
            continue
        ewr = ewr_from_json(ewr_file.read_text(encoding="utf-8"))
        generated_ewrs.append((s.sample_id, ewr))
        ac_path = resolve_sample_path(s.action_condition_path, REPO_ROOT)
        ex = DualEngineExecutor(ewr)
        for mode, dst in (("animation_engine", anim_rollouts), ("physics_engine", phys_rollouts)):
            dst[s.sample_id] = ex.run(
                ExecutionCondition(
                    mode=mode,  # type: ignore[arg-type]
                    seed=0,
                    fps=prereg.fps,
                    action_condition_path=str(ac_path) if ac_path and ac_path.is_file() else None,
                    camera_calibration=s.camera_calibration,
                    horizon_steps=(s.prefix_frames + s.horizon_frames) if ac_path and ac_path.is_file() else s.horizon_frames,
                    contact_force_threshold=prereg.contact_eval.normal_force_threshold,
                    penetration_limit_m=prereg.contact_eval.penetration_limit_m,
                )
            )

    dual_engine_md = "_No validated evolved worlds available for dual-engine comparison._\n"
    if generated_ewrs:
        b_anim = evaluate_batch(test_manifest.samples, anim_rollouts, prereg, label="animation_engine", base_dir=REPO_ROOT)
        b_phys = evaluate_batch(test_manifest.samples, phys_rollouts, prereg, label="physics_engine", base_dir=REPO_ROOT)
        dual_comp = build_comparison_report(b_anim, b_phys, comparison_type="engine_ab")
        dual_engine_md = render_comparison_markdown(dual_comp)

    meta_brief = aggregate_harness_runs(runs_root, output_dir=runs_root / "real_api_meta_summary")

    stage2_gen_results: list[dict[str, Any]] = []
    for sid, ewr in generated_ewrs:
        try:
            expert = make_expert_policy(ewr)
            trajs = collect_world_trajectories(ewr, expert, seeds=[0, 1, 2], max_steps=min(80, ewr.task.max_steps))
            if sum(len(t["actions"]) for t in trajs) >= 10:
                pol = OfflineMLPBehaviorCloningPolicy(
                    obs_fields=list(ewr.observation.fields),
                    hidden_dim=32,
                    policy_id=f"mlp_bc_{sid}",
                    seed=42,
                )
                hist = pol.fit(trajs, epochs=40, lr=5e-3, batch_size=32)
                stage2_gen_results.append(
                    {
                        "sample_id": sid,
                        "template": ewr.task.template,
                        "num_steps": hist["num_samples"],
                        "initial_val_mse": round(hist["initial_val_mse"], 5),
                        "final_val_mse": round(hist["final_val_mse"], 5),
                    }
                )
        except Exception as exc:
            stage2_gen_results.append({"sample_id": sid, "error": str(exc)})

    rm_results: list[dict[str, Any]] = []
    rm_dir = REPO_ROOT / "data_raw" / "robomimic"
    for task in ("lift", "can"):
        cand = rm_dir / f"{task}_ph_sample10.hdf5"
        if cand.is_file():
            bundle = load_robomimic_hdf5_demos(cand, max_demos=10)
            pol = OfflineMLPBehaviorCloningPolicy(obs_fields=bundle["obs_keys"], hidden_dim=64, policy_id=f"mlp_bc_{task}")
            hist = pol.fit(bundle["trajectories"], epochs=40, lr=5e-3, batch_size=64)
            rm_results.append(
                {
                    "task": task,
                    "obs_dim": bundle["obs_dim"],
                    "action_dim": bundle["action_dim"],
                    "num_demos": bundle["num_demos"],
                    "initial_val_mse": round(hist["initial_val_mse"], 5),
                    "final_val_mse": round(hist["final_val_mse"], 5),
                    "mse_drop_pct": round(
                        100.0 * (hist["initial_val_mse"] - hist["final_val_mse"]) / max(hist["initial_val_mse"], 1e-9),
                        1,
                    ),
                }
            )

    dev_pb_entries = 0
    if dev_pb_path.is_file():
        dev_pb_entries = len(json.loads(dev_pb_path.read_text(encoding="utf-8")).get("entries", []))

    lines = [
        "# Real-API Experiment Report (`xinhe-ewr-world` Unified Harness v1.4)",
        "",
        f"- **Model**: `{model_name}`",
        f"- **Wire API**: `{wire_api}`",
        f"- **Relay**: `{os.environ.get('OPENAI_BASE_URL', 'unknown')}` (credentials omitted)",
        f"- **`validators/pipeline.py` SHA-256**: `{vhash}`",
        f"- **Persistent Cache**: `response_cache/real_api/`",
        "",
        "## 1. Stage B — Dev Split Playbook Evolution (`real_all24_dev`)",
        "",
        f"- **Samples run**: `{dev_res.total_tasks}` ({', '.join(s.sample_id for s in dev_samples)})",
        f"- **Passed / Total**: `{dev_res.passed_tasks}/{dev_res.total_tasks}` (Valid Rate: **`{dev_res.valid_world_rate:.1%}`**)",
        f"- **Pass@1**: `{dev_res.pass_at_1:.1%}` | **Avg Rounds**: `{dev_res.avg_rounds:.2f}`",
        f"- **Elapsed**: `{dev_res.total_elapsed_sec:.1f}s` | **Total Cost (USD)**: `${dev_res.total_cost_usd:.5f}`",
        f"- **Playbook lessons recorded**: `{dev_pb_entries}` (exported 5-section skills under `harness_runs/real_api_dev/skills/`)",
        "",
        "| Task ID | Template | Passed | Rounds | Repaired | Error Categories | Cost (USD) |",
        "| --- | --- | :---: | ---: | :---: | --- | ---: |",
    ]
    for r in dev_res.results:
        lines.append(
            f"| `{r.task_id}` | `{r.template}` | `{r.passed}` | {r.rounds_used} | `{r.repaired}` | "
            f"`{r.error_categories}` | ${r.cost_usd:.5f} |"
        )

    lines.extend(["", "## 2. Stage C — Unseen Test Split Frozen Iso-Budget A/B (`real_all24_test`)", "", ab_res["markdown"]])
    lines.extend(["", "## 3. Stage D — Dual Execution Engine Eval (Real LLM-Generated Worlds)", "", dual_engine_md])
    lines.extend(
        [
            "## 4. Stage D — Meta-Harness Experience Aggregation",
            "",
            f"- **Runs scanned**: `{meta_brief.runs_scanned}`",
            f"- **Top-ranked run**: `{meta_brief.best_run_id}`",
            f"- **Failure category counts**: `{meta_brief.failure_category_counts}`",
            f"- **Merged brief**: `harness_runs/real_api_meta_summary/meta_proposal_brief.md`",
            "",
            "## 5. Stage E — Stage 2 MLP-BC on Real LLM-Generated Worlds & Real robomimic HDF5",
            "",
            "### Real LLM-Generated Worlds (EWR -> MuJoCo -> Expert Demos -> MLP-BC)",
            "",
            "| Sample ID | Template | Steps | Initial Val MSE | Final Val MSE |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for row in stage2_gen_results:
        if "error" in row:
            lines.append(f"| `{row['sample_id']}` | err | - | - | `{row['error']}` |")
        else:
            lines.append(
                f"| `{row['sample_id']}` | `{row['template']}` | {row['num_steps']} | "
                f"{row['initial_val_mse']:.5f} | {row['final_val_mse']:.5f} |"
            )

    lines.extend(
        [
            "",
            "### Real robomimic HDF5 (`Lift` / `Can`, Pure CPU NumPy MLP-BC)",
            "",
            "| Task | Obs Dim | Action Dim | Demos | Initial Val MSE | Final Val MSE | Drop |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rm_results:
        lines.append(
            f"| `{row['task']}` | {row['obs_dim']} | {row['action_dim']} | {row['num_demos']} | "
            f"{row['initial_val_mse']:.5f} | {row['final_val_mse']:.5f} | **-{row['mse_drop_pct']:.1f}%** |"
        )

    md_text = "\n".join(lines) + "\n"
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(md_text, encoding="utf-8")
    print(f"\n[real_api_pipeline] DONE -> {report_out}")
    return {
        "model": model_name,
        "wire_api": wire_api,
        "dev_summary": dev_res.model_dump(mode="json"),
        "ab_summary": ab_res,
        "meta_best_run_id": meta_brief.best_run_id,
        "stage2_gen": stage2_gen_results,
        "stage2_robomimic": rm_results,
        "report_path": str(report_out),
    }


def main() -> int:
    load_dotenv_defaults(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Run real-API experiments safely with disk cache and cost caps.")
    parser.add_argument("--stage", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--dev-manifest", type=Path, default=Path("benchmarks/video_manifests/real_all24_dev.json"))
    parser.add_argument("--test-manifest", type=Path, default=Path("benchmarks/video_manifests/real_all24_test.json"))
    parser.add_argument("--preregistration", type=Path, default=DEFAULT_PREREG_PATH)
    parser.add_argument("--cache-dir", type=Path, default=Path("response_cache/real_api"))
    parser.add_argument("--runs-root", type=Path, default=Path("harness_runs"))
    parser.add_argument("--dev-limit", type=int, default=6)
    parser.add_argument("--smoke-max-cost", type=float, default=0.50)
    parser.add_argument("--dev-max-cost", type=float, default=2.00)
    parser.add_argument("--ab-max-cost", type=float, default=2.00)
    parser.add_argument("--ab-max-calls", type=int, default=20)
    parser.add_argument("--ab-max-tokens", type=int, default=200_000)
    parser.add_argument("--report-out", type=Path, default=Path("docs/reports/REAL_API_EXPERIMENT_REPORT.md"))
    args = parser.parse_args()

    dev_m = DatasetSplitManifest.model_validate_json(args.dev_manifest.read_text(encoding="utf-8"))
    test_m = DatasetSplitManifest.model_validate_json(args.test_manifest.read_text(encoding="utf-8"))

    if args.stage == "smoke":
        res = run_stage_smoke(
            test_manifest=test_m,
            cache_dir=args.cache_dir,
            runs_root=args.runs_root,
            max_cost_usd=args.smoke_max_cost,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    run_stage_full(
        dev_manifest=dev_m,
        test_manifest=test_m,
        prereg_path=args.preregistration,
        cache_dir=args.cache_dir,
        runs_root=args.runs_root,
        dev_limit=args.dev_limit,
        dev_max_cost_usd=args.dev_max_cost,
        ab_max_cost_usd=args.ab_max_cost,
        ab_max_calls=args.ab_max_calls,
        ab_max_tokens=args.ab_max_tokens,
        report_out=args.report_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
