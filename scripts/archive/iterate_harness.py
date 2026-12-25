"""Real-API Harness-only RSI iteration runner: H0 -> H1 -> H2 (strictly frozen validators).

Never prints or logs OPENAI_API_KEY. Strictly separates dev (playbook/skill learning)
from unseen test (iso-budget frozen comparison + RSI promotion gate).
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
from harness.frozen_ab import IsoBudgetAdapterWrapper
from harness.meta_proposer import aggregate_harness_runs
from harness.playbook import PlaybookStore
from harness.promote import compute_validator_hash, evaluate_promotion
from harness.video_pipeline import HarnessVersion, run_video_harness
from sim.execution_modes import DualEngineExecutor, ExecutionCondition


def _pick_diverse_dev(samples: list[VideoBenchmarkSample], limit: int = 6) -> list[VideoBenchmarkSample]:
    chosen: list[VideoBenchmarkSample] = []
    used: set[str] = set()
    # Always include a drawer task if present in dev.
    for s in samples:
        if s.task_family == "drawer":
            chosen.append(s)
            used.add(s.sample_id)
            break
    by_src: dict[str, list[VideoBenchmarkSample]] = {}
    for s in samples:
        if s.sample_id not in used:
            by_src.setdefault(s.dataset_source, []).append(s)
    srcs = sorted(by_src.keys())
    idx = 0
    while len(chosen) < limit and any(by_src.values()):
        src = srcs[idx % len(srcs)]
        if by_src[src]:
            pick = by_src[src].pop(0)
            chosen.append(pick)
            used.add(pick.sample_id)
        idx += 1
    return chosen


def _make_iso_adapter(cache_dir: Path, max_calls: int, max_tokens: int, max_cost_usd: float) -> IsoBudgetAdapterWrapper:
    inner = OpenAICompatibleAdapter(
        max_cost_usd=max_cost_usd,
        cache=ResponseCache(cache_dir),
        timeout=120.0,
    )
    return IsoBudgetAdapterWrapper(
        inner,
        max_calls=max_calls,
        max_total_tokens=max_tokens,
        max_cost_usd=max_cost_usd,
    )


def _run_eval_version(
    *,
    label: str,
    harness_version: HarnessVersion,
    samples: list[VideoBenchmarkSample],
    playbook_mode: str,
    playbook_path: Path,
    strategy: str,
    max_rounds: int,
    max_calls: int,
    max_tokens: int,
    max_cost_usd: float,
    cache_dir: Path,
    archive_dir: Path,
    skill_context: str = "",
) -> dict[str, Any]:
    vtasks = [video_task_from_benchmark_sample(s, base_dir=REPO_ROOT) for s in samples]
    adapter = _make_iso_adapter(cache_dir, max_calls=max_calls, max_tokens=max_tokens, max_cost_usd=max_cost_usd)
    print(
        f"\n=== [{label}] version={harness_version} | tasks={len(vtasks)} | "
        f"playbook={playbook_mode} | strategy={strategy} | rounds={max_rounds} ===",
        flush=True,
    )
    res = run_video_harness(
        video_tasks=vtasks,
        adapter_name="openai",
        adapter=adapter,
        video_pipeline="direct-ewr",
        playbook_mode=playbook_mode,  # type: ignore[arg-type]
        strategy=strategy,  # type: ignore[arg-type]
        world_bank_dir=archive_dir / "world_bank",
        playbook_path=playbook_path,
        max_rounds=max_rounds,
        max_cost_usd=max_cost_usd,
        replay_seeds=3,
        require_video_file=True,
        project_root=REPO_ROOT,
        verbose=True,
        run_archive_dir=archive_dir,
        harness_version=harness_version,
        skill_context=skill_context,
        candidate_config={
            "label": label,
            "harness_version": harness_version,
            "model": adapter.inner.model,  # type: ignore[attr-defined]
            "playbook_mode": playbook_mode,
            "strategy": strategy,
            "max_rounds": max_rounds,
            "max_calls": max_calls,
            "max_total_tokens": max_tokens,
            "max_cost_usd": max_cost_usd,
            "validator_sha256": compute_validator_hash(),
        },
    )
    payload = res.model_dump(mode="json")
    payload["budget_usage"] = adapter.usage_summary()
    payload["archive_dir"] = str(archive_dir)
    (archive_dir / "summary_with_budget.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def _eval_world_bank_stage1(
    samples: list[VideoBenchmarkSample],
    wb_dir: Path,
    prereg,
    *,
    label: str,
    mode: str = "physics_engine",
):
    rollouts = {}
    for s in samples:
        ewr_file = wb_dir / s.sample_id / "ewr.json"
        if not ewr_file.is_file():
            continue
        ewr = ewr_from_json(ewr_file.read_text(encoding="utf-8"))
        ac_path = resolve_sample_path(s.action_condition_path, REPO_ROOT)
        rollouts[s.sample_id] = DualEngineExecutor(ewr).run(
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
    return evaluate_batch(samples, rollouts, prereg, label=label, base_dir=REPO_ROOT)


def _format_skills_text(skills_dir: Path) -> str:
    if not skills_dir.is_dir():
        return ""
    parts = [p.read_text(encoding="utf-8").strip() for p in sorted(skills_dir.glob("*.md"))]
    return "\n\n".join(parts)


def _fmt_cpvw(val: float | None) -> str:
    return f"${val:.5f}" if val is not None else "N/A"


def _fair_token_cost_usd(
    s: dict[str, Any],
    *,
    input_rate: float = 0.50,
    output_rate: float = 1.50,
) -> float:
    """Cache-invariant token-equivalent USD cost computed strictly from prompt/completion tokens."""
    b = s.get("budget_usage", {})
    pt = int(b.get("prompt_tokens", 0) or 0)
    ct = int(b.get("completion_tokens", 0) or 0)
    return (pt * input_rate + ct * output_rate) / 1_000_000.0


def _fair_cpvw(s: dict[str, Any]) -> float | None:
    passed = int(s.get("passed_tasks", 0) or 0)
    if passed <= 0:
        return None
    return _fair_token_cost_usd(s) / passed


def _fair_promo_dict(s: dict[str, Any]) -> dict[str, Any]:
    cp = dict(s)
    fair_total = _fair_token_cost_usd(s)
    cp["total_cost_usd"] = fair_total
    passed = int(s.get("passed_tasks", 0) or 0)
    cp["cost_per_valid_world"] = (fair_total / passed) if passed > 0 else fair_total
    return cp


def _row_md(label: str, s: dict[str, Any]) -> str:
    b = s["budget_usage"]
    fair_tot = _fair_token_cost_usd(s)
    fair_cpvw = _fair_cpvw(s)
    return (
        f"| `{label}` | {s['passed_tasks']}/{s['total_tasks']} (**{s['valid_world_rate']:.1%}**) | "
        f"{s['pass_at_1']:.1%} | {s['avg_rounds']:.2f} | "
        f"{b['calls']}/{b['max_calls']} | {b['prompt_tokens']} / {b['completion_tokens']} | "
        f"${fair_tot:.5f} | {_fmt_cpvw(fair_cpvw)} | ${b['total_cost_usd']:.5f} |"
    )


def main() -> int:
    load_dotenv_defaults(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Run real-API Harness-only RSI iterations H0 -> H1 -> H2.")
    parser.add_argument(
        "--phase",
        choices=[
            "h0_h1", "h2_and_report", "fast2", "fast2_h2", "unseen2",
            "val_h3", "val_h4", "test5_ab",
            "dev14_h5", "val5_h5", "all24_ab", "all",
        ],
        default="fast2_h2",
    )
    parser.add_argument("--sample-ids", nargs="*", default=None)
    parser.add_argument("--dev-limit", type=int, default=2)
    parser.add_argument("--test-limit", type=int, default=2)
    parser.add_argument("--max-calls-dev", type=int, default=24)
    parser.add_argument("--max-calls-test", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=250_000)
    parser.add_argument("--max-cost-usd", type=float, default=2.0)
    parser.add_argument("--runs-root", type=Path, default=Path("harness_runs"))
    parser.add_argument("--cache-dir", type=Path, default=Path("response_cache/real_api"))
    parser.add_argument("--report-out", type=Path, default=Path("docs/reports/HARNESS_ITERATION_REPORT.md"))
    parser.add_argument("--require-human-audit", action="store_true", help="Require manual human audit sign-off on test5 promotion gates.")
    args = parser.parse_args()

    prereg = load_preregistration(DEFAULT_PREREG_PATH)
    vhash = compute_validator_hash()
    dev_m = DatasetSplitManifest.model_validate_json(
        (REPO_ROOT / "benchmarks/video_manifests/real_all24_dev.json").read_text(encoding="utf-8")
    )
    val_m = DatasetSplitManifest.model_validate_json(
        (REPO_ROOT / "benchmarks/video_manifests/real_all24_val.json").read_text(encoding="utf-8")
    )
    test_m = DatasetSplitManifest.model_validate_json(
        (REPO_ROOT / "benchmarks/video_manifests/real_all24_test.json").read_text(encoding="utf-8")
    )
    all_by_id = {s.sample_id: s for s in (dev_m.samples + val_m.samples + test_m.samples)}
    if args.sample_ids:
        picked_samples = [all_by_id[sid] for sid in args.sample_ids if sid in all_by_id]
    else:
        picked_samples = _pick_diverse_dev(dev_m.samples, limit=args.dev_limit)
    dev_samples = picked_samples
    test_samples = test_m.samples[: args.test_limit]

    rr = args.runs_root
    if args.phase == "fast2":
        fast_h0 = _run_eval_version(
            label="H0_fast2",
            harness_version="H0",
            samples=dev_samples,
            playbook_mode="none",
            playbook_path=rr / "iter_fast2_H0" / "playbook.json",
            strategy="iterative-repair",
            max_rounds=3,
            max_calls=12,
            max_tokens=args.max_tokens,
            max_cost_usd=args.max_cost_usd,
            cache_dir=args.cache_dir,
            archive_dir=rr / "iter_fast2_H0",
        )
        fast_h1 = _run_eval_version(
            label="H1_fast2",
            harness_version="H1",
            samples=dev_samples,
            playbook_mode="cross_task",
            playbook_path=rr / "iter_fast2_H1" / "playbook.json",
            strategy="iterative-repair",
            max_rounds=3,
            max_calls=12,
            max_tokens=args.max_tokens,
            max_cost_usd=args.max_cost_usd,
            cache_dir=args.cache_dir,
            archive_dir=rr / "iter_fast2_H1",
        )
        print(
            json.dumps(
                {
                    "samples": [s.sample_id for s in dev_samples],
                    "H0_fast2": {
                        "passed": f"{fast_h0['passed_tasks']}/{fast_h0['total_tasks']}",
                        "valid_rate": fast_h0["valid_world_rate"],
                        "pass_at_1": fast_h0["pass_at_1"],
                        "avg_rounds": fast_h0["avg_rounds"],
                        "cost_usd": fast_h0["total_cost_usd"],
                    },
                    "H1_fast2": {
                        "passed": f"{fast_h1['passed_tasks']}/{fast_h1['total_tasks']}",
                        "valid_rate": fast_h1["valid_world_rate"],
                        "pass_at_1": fast_h1["pass_at_1"],
                        "avg_rounds": fast_h1["avg_rounds"],
                        "cost_usd": fast_h1["total_cost_usd"],
                    },
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.phase == "fast2_h2":
        h2_dir = rr / "iter_fast2_H2"
        h2_pb = h2_dir / "playbook.json"
        h2_skill_ctx = _format_skills_text(rr / "iter_fast2_H1" / "skills")
        fast_h2 = _run_eval_version(
            label="H2_fast2",
            harness_version="H2",
            samples=dev_samples,
            playbook_mode="cross_task",
            playbook_path=h2_pb,
            strategy="iterative-repair",
            max_rounds=3,
            max_calls=12,
            max_tokens=args.max_tokens,
            max_cost_usd=args.max_cost_usd,
            cache_dir=args.cache_dir,
            archive_dir=h2_dir,
            skill_context=h2_skill_ctx,
        )
        print(
            json.dumps(
                {
                    "samples": [s.sample_id for s in dev_samples],
                    "H2_fast2": {
                        "passed": f"{fast_h2['passed_tasks']}/{fast_h2['total_tasks']}",
                        "valid_rate": fast_h2["valid_world_rate"],
                        "pass_at_1": fast_h2["pass_at_1"],
                        "avg_rounds": fast_h2["avg_rounds"],
                        "cost_usd": fast_h2["total_cost_usd"],
                        "results": [
                            {
                                "task_id": r["task_id"],
                                "passed": r["passed"],
                                "rounds": r["rounds_used"],
                                "errors": r["error_categories"],
                            }
                            for r in fast_h2["results"]
                        ],
                    },
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.phase == "unseen2":
        # Strictly unseen test samples (default: exclude droid_real_0000).
        unseen_pool = [s for s in test_m.samples if s.sample_id != "droid_real_0000"]
        if args.sample_ids:
            unseen = [all_by_id[sid] for sid in args.sample_ids if sid in all_by_id]
        else:
            # Prefer 1 push (robonet) + 1 pick_place/other (droid or oxe).
            by_src = {}
            for s in unseen_pool:
                by_src.setdefault(s.dataset_source, []).append(s)
            unseen = []
            for src in ("robonet", "droid", "oxe"):
                if by_src.get(src) and len(unseen) < args.test_limit:
                    unseen.append(by_src[src][0])
        h0_u = _run_eval_version(
            label="H0_unseen2",
            harness_version="H0",
            samples=unseen,
            playbook_mode="none",
            playbook_path=rr / "iter_unseen2_H0" / "playbook.json",
            strategy="iterative-repair",
            max_rounds=3,
            max_calls=12,
            max_tokens=args.max_tokens,
            max_cost_usd=args.max_cost_usd,
            cache_dir=args.cache_dir,
            archive_dir=rr / "iter_unseen2_H0",
        )
        h2_u_dir = rr / "iter_unseen2_H2"
        h2_u_pb = h2_u_dir / "playbook.json"
        h2_u_pb.parent.mkdir(parents=True, exist_ok=True)
        src_pb = rr / "iter_fast2_H2" / "playbook.json"
        if src_pb.is_file():
            h2_u_pb.write_text(src_pb.read_text(encoding="utf-8"), encoding="utf-8")
        h2_u_skills = _format_skills_text(rr / "iter_fast2_H2" / "skills")
        h2_u = _run_eval_version(
            label="H2_unseen2",
            harness_version="H2",
            samples=unseen,
            playbook_mode="cross_task",
            playbook_path=h2_u_pb,
            strategy="iterative-repair",
            max_rounds=3,
            max_calls=12,
            max_tokens=args.max_tokens,
            max_cost_usd=args.max_cost_usd,
            cache_dir=args.cache_dir,
            archive_dir=h2_u_dir,
            skill_context=h2_u_skills,
        )
        def _promo_dict(d: dict[str, Any]) -> dict[str, Any]:
            cp = dict(d)
            if cp.get("cost_per_valid_world") is None:
                cp["cost_per_valid_world"] = float(cp.get("total_cost_usd", 0.0))
            return cp

        p_0_2 = evaluate_promotion(
            _promo_dict(h0_u),
            _promo_dict(h2_u),
            expected_validator_hash=vhash,
            world_bank_dir=h2_u_dir / "world_bank",
            output_dir=rr / "promotions" / "unseen2_H0_to_H2",
        )
        dual_anim = _eval_world_bank_stage1(unseen, h2_u_dir / "world_bank", prereg, label="animation_engine", mode="animation_engine")
        dual_phys = _eval_world_bank_stage1(unseen, h2_u_dir / "world_bank", prereg, label="physics_engine", mode="physics_engine")
        dual_md = render_comparison_markdown(build_comparison_report(dual_anim, dual_phys, comparison_type="engine_ab"))

        f0 = json.loads((rr / "iter_fast2_H0" / "summary_with_budget.json").read_text(encoding="utf-8"))
        f1 = json.loads((rr / "iter_fast2_H1" / "summary_with_budget.json").read_text(encoding="utf-8"))
        f2 = json.loads((rr / "iter_fast2_H2" / "summary_with_budget.json").read_text(encoding="utf-8"))
        meta_brief = aggregate_harness_runs(rr, output_dir=rr / "iter_meta_summary")

        lines = [
            "# Real-API Harness RSI Iteration Report (`H0 -> H1 -> H2`)",
            "",
            f"- **Model**: `{os.environ.get('OPENAI_MODEL', 'unknown')}` (`wire_api={os.environ.get('OPENAI_WIRE_API', 'responses')}`)",
            f"- **Frozen `validators/pipeline.py` SHA-256**: `{vhash}`",
            f"- **Diagnostic 2 videos**: `droid_real_0000` (pick_place), `oxe_fractal20220817_data_0000` (drawer)",
            f"- **Unseen Test 2 videos**: `{', '.join(s.sample_id + ' (' + s.dataset_source + '/' + s.task_family + ')' for s in unseen)}`",
            "",
            "## 1. Full Iteration Scoreboard (Real `gpt-6.3-astra`, Frozen Validator)",
            "",
            "| Run | Valid Worlds (Rate) | Pass@1 | Avg Rounds | Calls | Total Tokens | Cost (USD) | Cost / Valid |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            _row_md("H0_fast2", f0),
            _row_md("H1_fast2", f1),
            _row_md("H2_fast2", f2),
            _row_md("H0_unseen2", h0_u),
            _row_md("H2_unseen2", h2_u),
            "",
            "## 2. Official RSI Promotion Gate (`harness/promote.py`: `H0_unseen2 -> H2_unseen2`)",
            "",
            f"- **Decision**: **`{p_0_2.decision}`**",
            f"- **Hidden Valid Rate Delta**: `{p_0_2.hidden_valid_rate_delta:+.1%}`",
            f"- **Cost Reduction Ratio**: `{p_0_2.cost_reduction_ratio:+.1%}`",
            f"- **Human Audit Samples (>=20%)**: `{p_0_2.audit_sample_count}`",
            f"- **Reasons**: `{p_0_2.reasons or ['All promotion gates passed']}`",
            "",
            "## 3. Per-Task Repair Trace (Unseen 2 Videos)",
            "",
            "| Sample ID | Source / Family | H0 | H2 |",
            "| --- | --- | --- | --- |",
        ]
        m0 = {r["task_id"]: r for r in h0_u["results"]}
        m2 = {r["task_id"]: r for r in h2_u["results"]}
        for s in unseen:
            def _fmt(mp, tid):
                r = mp[tid]
                return f"{'PASS' if r['passed'] else 'FAIL'} (r={r['rounds_used']}, err={r['error_categories']})"
            lines.append(f"| `{s.sample_id}` | `{s.dataset_source}/{s.task_family}` | {_fmt(m0, s.sample_id)} | {_fmt(m2, s.sample_id)} |")

        lines.extend(
            [
                "",
                "## 4. Stage 1 Dual-Engine Check on Validated `H2_unseen2` Worlds",
                "",
                dual_md,
                "## 5. Meta-Harness Synthesis & Next-Iteration (`H3`) Hypotheses",
                "",
                f"- **Runs aggregated**: `{meta_brief.runs_scanned}` (top-ranked: `{meta_brief.best_run_id}`)",
                f"- **Failure category counts**: `{meta_brief.failure_category_counts}`",
            ]
        )
        for hyp in meta_brief.recommended_hypotheses:
            lines.append(f"- {hyp}")

        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n[iterate_harness] UNSEEN2 DONE -> {args.report_out}")
        print(json.dumps({"H0_unseen2": h0_u["valid_world_rate"], "H2_unseen2": h2_u["valid_world_rate"], "decision": p_0_2.decision}, indent=2))
        return 0

    if args.phase in ("dev14_h5", "val5_h5"):
        is_dev = args.phase == "dev14_h5"
        target_samples = list(dev_m.samples) if is_dev else list(val_m.samples)
        if args.sample_ids:
            target_samples = [all_by_id[sid] for sid in args.sample_ids if sid in all_by_id]
        out_dir = rr / ("iter_dev14_H5" if is_dev else "iter_val5_H5")
        pb_path = out_dir / "playbook.json"
        pb_path.parent.mkdir(parents=True, exist_ok=True)
        # Strict split order: dev14_h5 learns on dev only; val5_h5 seeds from dev14_h5 only.
        seed_dir = rr / ("iter_val_H4" if is_dev else "iter_dev14_H5")
        if (seed_dir / "playbook.json").is_file():
            pb_path.write_text((seed_dir / "playbook.json").read_text(encoding="utf-8"), encoding="utf-8")
        skills_txt = _format_skills_text(seed_dir / "skills")
        res_h5 = _run_eval_version(
            label="H5_dev14" if is_dev else "H5_val5",
            harness_version="H5",
            samples=target_samples,
            playbook_mode="cross_task",
            playbook_path=pb_path,
            strategy="iterative-repair",
            max_rounds=3,
            max_calls=45 if is_dev else 20,
            max_tokens=400_000 if is_dev else args.max_tokens,
            max_cost_usd=args.max_cost_usd,
            cache_dir=args.cache_dir,
            archive_dir=out_dir,
            skill_context=skills_txt,
        )
        print(
            json.dumps(
                {
                    "label": "H5_dev14" if is_dev else "H5_val5",
                    "passed": f"{res_h5['passed_tasks']}/{res_h5['total_tasks']}",
                    "valid_rate": res_h5["valid_world_rate"],
                    "pass_at_1": res_h5["pass_at_1"],
                    "avg_rounds": res_h5["avg_rounds"],
                    "calls": res_h5["budget_usage"]["calls"],
                    "prompt_tokens": res_h5["budget_usage"]["prompt_tokens"],
                    "completion_tokens": res_h5["budget_usage"]["completion_tokens"],
                    "fair_cost_usd": round(_fair_token_cost_usd(res_h5), 6),
                    "fair_cost_per_valid": round(_fair_cpvw(res_h5) or 0.0, 6),
                    "billed_cost_usd": round(res_h5["total_cost_usd"], 6),
                    "tasks": [
                        {
                            "task_id": r["task_id"],
                            "template": r["template"],
                            "passed": r["passed"],
                            "rounds": r["rounds_used"],
                            "errors": r["error_categories"],
                        }
                        for r in res_h5["results"]
                    ],
                },
                indent=2,
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 0

    if args.phase == "all24_ab":
        full_test = list(test_m.samples)
        all24_samples = list(dev_m.samples) + list(val_m.samples) + list(test_m.samples)
        iso_calls = 20
        iso_tokens = args.max_tokens
        iso_cost = args.max_cost_usd

        def _seed_pb24(dst_dir: Path, src_pb_dir: Path) -> tuple[Path, str]:
            dst_pb = dst_dir / "playbook.json"
            dst_pb.parent.mkdir(parents=True, exist_ok=True)
            src_pb = src_pb_dir / "playbook.json"
            if src_pb.is_file():
                dst_pb.write_text(src_pb.read_text(encoding="utf-8"), encoding="utf-8")
            return dst_pb, _format_skills_text(src_pb_dir / "skills")

        def _load_or_run(lbl: str, ver: HarnessVersion, run_dir: Path, seed_dir: Path | None) -> dict[str, Any]:
            sum_p = run_dir / "summary_with_budget.json"
            if sum_p.is_file():
                print(f"[all24_ab] Reusing existing archive for {lbl}: {sum_p}", flush=True)
                return json.loads(sum_p.read_text(encoding="utf-8"))
            if seed_dir is not None:
                pb_p, sk = _seed_pb24(run_dir, seed_dir)
                pbm = "cross_task"
            else:
                pb_p, sk = run_dir / "playbook.json", ""
                pbm = "none"
            return _run_eval_version(
                label=lbl,
                harness_version=ver,
                samples=full_test,
                playbook_mode=pbm,
                playbook_path=pb_p,
                strategy="iterative-repair",
                max_rounds=3,
                max_calls=iso_calls,
                max_tokens=iso_tokens,
                max_cost_usd=iso_cost,
                cache_dir=args.cache_dir,
                archive_dir=run_dir,
                skill_context=sk,
            )

        t_h0 = _load_or_run("H0_test5", "H0", rr / "iter_test5_H0", None)
        t_h2 = _load_or_run("H2_test5", "H2", rr / "iter_test5_H2", rr / "iter_fast2_H2")
        t_h3 = _load_or_run("H3_test5", "H3", rr / "iter_test5_H3", rr / "iter_val_H3")
        t_h4 = _load_or_run("H4_test5", "H4", rr / "iter_test5_H4", rr / "iter_val_H4")
        t_h5 = _load_or_run("H5_test5", "H5", rr / "iter_test5_H5", rr / "iter_val5_H5")

        # Evaluate Stage 1 physics fidelity on EVERY test5 world bank for strict dual-track promotion gates.
        b_h0 = _eval_world_bank_stage1(full_test, rr / "iter_test5_H0" / "world_bank", prereg, label="H0_test5")
        b_h2 = _eval_world_bank_stage1(full_test, rr / "iter_test5_H2" / "world_bank", prereg, label="H2_test5")
        b_h3 = _eval_world_bank_stage1(full_test, rr / "iter_test5_H3" / "world_bank", prereg, label="H3_test5")
        b_h4 = _eval_world_bank_stage1(full_test, rr / "iter_test5_H4" / "world_bank", prereg, label="H4_test5")
        b_h5 = _eval_world_bank_stage1(full_test, rr / "iter_test5_H5" / "world_bank", prereg, label="H5_test5")

        def _compute_scene_fidelity(wb_dir: Path, sample_list: list[VideoBenchmarkSample]) -> dict[str, Any]:
            counts: list[int] = []
            for s in sample_list:
                ewr_p = wb_dir / s.sample_id / "ewr.json"
                if not ewr_p.is_file():
                    continue
                ewr_obj = json.loads(ewr_p.read_text(encoding="utf-8"))
                if ewr_obj.get("task", {}).get("template") != "drawer":
                    counts.append(len(ewr_obj.get("entities", {}).get("objects", [])))
            return {
                "mean_non_drawer_objects": (sum(counts) / len(counts)) if counts else None,
                "non_drawer_worlds": len(counts),
            }

        def _strict_promo_payload(
            summary: dict[str, Any],
            wb_dir: Path,
            sample_list: list[VideoBenchmarkSample],
        ) -> dict[str, Any]:
            cp = _fair_promo_dict(summary)
            usage = dict(cp.get("budget_usage", {}))
            usage.setdefault("model", os.environ.get("OPENAI_MODEL", "gpt-6.3-astra"))
            cp["budget_usage"] = usage
            cp["scene_fidelity"] = _compute_scene_fidelity(wb_dir, sample_list)
            return cp

        # Official strict dual-track RSI promotion gates (harness/promote.py).
        p_0_2 = evaluate_promotion(
            _strict_promo_payload(t_h0, rr / "iter_test5_H0" / "world_bank", full_test),
            _strict_promo_payload(t_h2, rr / "iter_test5_H2" / "world_bank", full_test),
            expected_validator_hash=vhash,
            world_bank_dir=rr / "iter_test5_H2" / "world_bank",
            output_dir=rr / "promotions" / "strict_test5_H0_to_H2",
            strict_fidelity=True,
            use_uncached_cost=True,
            min_eval_samples=len(full_test),
            stage1_baseline=b_h0.model_dump(mode="json"),
            stage1_candidate=b_h2.model_dump(mode="json"),
            require_human_audit=args.require_human_audit,
        )
        p_2_4 = evaluate_promotion(
            _strict_promo_payload(t_h2, rr / "iter_test5_H2" / "world_bank", full_test),
            _strict_promo_payload(t_h4, rr / "iter_test5_H4" / "world_bank", full_test),
            expected_validator_hash=vhash,
            world_bank_dir=rr / "iter_test5_H4" / "world_bank",
            output_dir=rr / "promotions" / "strict_test5_H2_to_H4",
            strict_fidelity=True,
            use_uncached_cost=True,
            min_eval_samples=len(full_test),
            stage1_baseline=b_h2.model_dump(mode="json"),
            stage1_candidate=b_h4.model_dump(mode="json"),
            require_human_audit=args.require_human_audit,
        )
        p_2_5 = evaluate_promotion(
            _strict_promo_payload(t_h2, rr / "iter_test5_H2" / "world_bank", full_test),
            _strict_promo_payload(t_h5, rr / "iter_test5_H5" / "world_bank", full_test),
            expected_validator_hash=vhash,
            world_bank_dir=rr / "iter_test5_H5" / "world_bank",
            output_dir=rr / "promotions" / "strict_test5_H2_to_H5",
            strict_fidelity=True,
            use_uncached_cost=True,
            min_eval_samples=len(full_test),
            stage1_baseline=b_h2.model_dump(mode="json"),
            stage1_candidate=b_h5.model_dump(mode="json"),
            require_human_audit=args.require_human_audit,
        )
        p_4_5 = evaluate_promotion(
            _strict_promo_payload(t_h4, rr / "iter_test5_H4" / "world_bank", full_test),
            _strict_promo_payload(t_h5, rr / "iter_test5_H5" / "world_bank", full_test),
            expected_validator_hash=vhash,
            world_bank_dir=rr / "iter_test5_H5" / "world_bank",
            output_dir=rr / "promotions" / "strict_test5_H4_to_H5",
            strict_fidelity=True,
            use_uncached_cost=True,
            min_eval_samples=len(full_test),
            stage1_baseline=b_h4.model_dump(mode="json"),
            stage1_candidate=b_h5.model_dump(mode="json"),
            require_human_audit=args.require_human_audit,
        )
        p_0_5 = evaluate_promotion(
            _strict_promo_payload(t_h0, rr / "iter_test5_H0" / "world_bank", full_test),
            _strict_promo_payload(t_h5, rr / "iter_test5_H5" / "world_bank", full_test),
            expected_validator_hash=vhash,
            world_bank_dir=rr / "iter_test5_H5" / "world_bank",
            output_dir=rr / "promotions" / "strict_test5_H0_to_H5",
            strict_fidelity=True,
            use_uncached_cost=True,
            min_eval_samples=len(full_test),
            stage1_baseline=b_h0.model_dump(mode="json"),
            stage1_candidate=b_h5.model_dump(mode="json"),
            require_human_audit=args.require_human_audit,
        )

        # Merge all 24 H5 worlds into a unified folder for Stage 1 physics evaluation.
        h5_dev = json.loads((rr / "iter_dev14_H5" / "summary_with_budget.json").read_text(encoding="utf-8"))
        h5_val = json.loads((rr / "iter_val5_H5" / "summary_with_budget.json").read_text(encoding="utf-8"))
        merged_wb = rr / "iter_all24_H5_world_bank"
        merged_wb.mkdir(parents=True, exist_ok=True)
        import shutil
        for src_wb in (
            rr / "iter_dev14_H5" / "world_bank",
            rr / "iter_val5_H5" / "world_bank",
            rr / "iter_test5_H5" / "world_bank",
        ):
            if src_wb.is_dir():
                for child in src_wb.iterdir():
                    if child.is_dir():
                        dst = merged_wb / child.name
                        if dst.exists():
                            shutil.rmtree(dst)
                        shutil.copytree(child, dst)

        all_res_h5 = list(h5_dev["results"]) + list(h5_val["results"]) + list(t_h5["results"])
        by_id_h5 = {r["task_id"]: r for r in all_res_h5}
        tot24 = len(all24_samples)
        pass24 = sum(1 for r in all_res_h5 if r["passed"])
        pass1_24 = sum(1 for r in all_res_h5 if r["passed"] and r["rounds_used"] == 1)
        avg_r24 = sum(r["rounds_used"] for r in all_res_h5) / max(1, len(all_res_h5))
        pt24 = h5_dev["budget_usage"]["prompt_tokens"] + h5_val["budget_usage"]["prompt_tokens"] + t_h5["budget_usage"]["prompt_tokens"]
        ct24 = h5_dev["budget_usage"]["completion_tokens"] + h5_val["budget_usage"]["completion_tokens"] + t_h5["budget_usage"]["completion_tokens"]
        fair24 = (pt24 * 0.50 + ct24 * 1.50) / 1_000_000.0
        billed24 = h5_dev["total_cost_usd"] + h5_val["total_cost_usd"] + t_h5["total_cost_usd"]

        # Per-dataset breakdown across all 24 real videos.
        ds_rows: list[str] = []
        for ds_name in ("droid", "oxe", "robonet"):
            ds_s = [s for s in all24_samples if s.dataset_source == ds_name]
            ds_r = [by_id_h5[s.sample_id] for s in ds_s if s.sample_id in by_id_h5]
            dp = sum(1 for r in ds_r if r["passed"])
            dp1 = sum(1 for r in ds_r if r["passed"] and r["rounds_used"] == 1)
            dar = sum(r["rounds_used"] for r in ds_r) / max(1, len(ds_r))
            ds_rows.append(
                f"| `{ds_name}` | {dp}/{len(ds_s)} (**{dp/max(1,len(ds_s)):.1%}**) | "
                f"{dp1}/{len(ds_s)} ({dp1/max(1,len(ds_s)):.1%}) | {dar:.2f} |"
            )

        dual_anim24 = _eval_world_bank_stage1(all24_samples, merged_wb, prereg, label="animation_engine", mode="animation_engine")
        dual_phys24 = _eval_world_bank_stage1(all24_samples, merged_wb, prereg, label="physics_engine", mode="physics_engine")
        dual_md24 = render_comparison_markdown(build_comparison_report(dual_anim24, dual_phys24, comparison_type="engine_ab"))

        # Full 24-video strict dual-track promotion gate WITH mandatory >=20% human audit checklist for sign-off.
        h5_all24_summary = {
            "total_tasks": tot24,
            "passed_tasks": pass24,
            "valid_world_rate": pass24 / max(1, tot24),
            "hidden_valid_world_rate": t_h5["valid_world_rate"],
            "pass_at_1": pass1_24 / max(1, tot24),
            "repair_success_rate": pass24 / max(1, tot24),
            "total_cost_usd": fair24,
            "cost_per_valid_world": (fair24 / pass24) if pass24 > 0 else fair24,
            "uncached_cost_per_valid_world": (fair24 / pass24) if pass24 > 0 else fair24,
            "validator_sha256": vhash,
            "budget_usage": {
                "prompt_tokens": pt24,
                "completion_tokens": ct24,
                "model": os.environ.get("OPENAI_MODEL", "gpt-6.3-astra"),
            },
            "scene_fidelity": _compute_scene_fidelity(merged_wb, all24_samples),
            "results": [
                {**r, "world_dir": str(merged_wb / r["task_id"])}
                for r in all_res_h5
                if r["passed"]
            ],
        }
        p_all24_signoff = evaluate_promotion(
            _strict_promo_payload(t_h0, rr / "iter_test5_H0" / "world_bank", full_test),
            h5_all24_summary,
            expected_validator_hash=vhash,
            world_bank_dir=merged_wb,
            output_dir=rr / "promotions" / "strict_all24_H5_signoff",
            strict_fidelity=True,
            use_uncached_cost=True,
            min_eval_samples=10,
            stage1_baseline=b_h0.model_dump(mode="json"),
            stage1_candidate=dual_phys24.model_dump(mode="json"),
            require_human_audit=True,
        )

        # Automatic EE RMSE exceedance & empty/generic-intent sample audit.
        all_samples_by_id = {s.sample_id: s for s in all24_samples}
        flagged_rmse_rows: list[str] = []
        flagged_intent_ids: list[dict[str, Any]] = []
        explicit_rmses: list[float] = []
        ambiguous_rmses: list[float] = []
        for sm in dual_phys24.per_sample:
            s_obj = all_samples_by_id.get(sm.sample_id)
            intent_str = (s_obj.intent_text if s_obj else "").strip()
            low_intent = intent_str.lower()
            if not intent_str:
                intent_tag = "empty_intent"
            elif low_intent == "interact with the objects in the bin":
                intent_tag = "generic_intent"
            else:
                intent_tag = "explicit_intent"
            if intent_tag == "explicit_intent":
                explicit_rmses.append(float(sm.ee_pos_rmse))
            else:
                ambiguous_rmses.append(float(sm.ee_pos_rmse))
            if sm.ee_pos_rmse > 0.95 or intent_tag != "explicit_intent":
                flagged_rmse_rows.append(
                    f"| `{s_obj.split if s_obj else 'n/a'}` | `{sm.sample_id}` | "
                    f"`{sm.dataset_source}/{sm.task_family}` | `{intent_tag}` | "
                    f"{sm.ee_pos_rmse:.4f} | {sm.contact_event_time_error_ms:.1f} | "
                    f"{intent_str or '(EMPTY)'} |"
                )
                flagged_intent_ids.append(
                    {
                        "sample_id": sm.sample_id,
                        "split": s_obj.split if s_obj else "n/a",
                        "intent_tag": intent_tag,
                        "ee_pos_rmse": round(float(sm.ee_pos_rmse), 4),
                        "intent_text": intent_str,
                    }
                )
        explicit_mean_rmse = (sum(explicit_rmses) / len(explicit_rmses)) if explicit_rmses else 0.0
        ambiguous_mean_rmse = (sum(ambiguous_rmses) / len(ambiguous_rmses)) if ambiguous_rmses else 0.0

        meta_brief = aggregate_harness_runs(rr, output_dir=rr / "iter_meta_summary")

        hist_rows: list[str] = []
        for lbl, rel in (
            ("H0_fast2", "iter_fast2_H0/summary_with_budget.json"),
            ("H1_fast2", "iter_fast2_H1/summary_with_budget.json"),
            ("H2_fast2", "iter_fast2_H2/summary_with_budget.json"),
            ("H3_val", "iter_val_H3/summary_with_budget.json"),
            ("H4_val", "iter_val_H4/summary_with_budget.json"),
            ("H5_dev14", "iter_dev14_H5/summary_with_budget.json"),
            ("H5_val5", "iter_val5_H5/summary_with_budget.json"),
        ):
            p = rr / rel
            if p.is_file():
                hist_rows.append(_row_md(lbl, json.loads(p.read_text(encoding="utf-8"))))

        def _promo_row_md(lbl: str, p: Any) -> str:
            u_red = f"{p.uncached_cost_reduction_ratio:+.1%}" if p.uncached_cost_reduction_ratio is not None else "N/A"
            p1_d = f"{p.pass_at_1_delta:+.1%}" if p.pass_at_1_delta is not None else "N/A"
            ee_s = f"{p.stage1_candidate_ee_rmse:.4f}" if p.stage1_candidate_ee_rmse is not None else "N/A"
            ee_d = f"{p.stage1_ee_rmse_delta:+.4f}" if p.stage1_ee_rmse_delta is not None else "N/A"
            ct_s = f"{p.stage1_candidate_contact_err_ms:.1f}" if p.stage1_candidate_contact_err_ms is not None else "N/A"
            vl_s = f"{p.stage1_candidate_violation_rate:.4f}" if p.stage1_candidate_violation_rate is not None else "N/A"
            return (
                f"| `{lbl}` | **`{p.decision}`** | `{p.hidden_valid_rate_delta:+.1%}` | `{u_red}` | "
                f"`{p1_d}` | `{ee_s} / {ee_d}` | `{ct_s}` | `{vl_s}` | `{p.audit_status}` | "
                f"{'; '.join(p.reasons) or 'All strict dual-track gates passed'} |"
            )

        lines = [
            "# Real-API Harness RSI Iteration Report (`H0 -> H1 -> H2 -> H3 -> H4 -> H5`, Full 24 Videos)",
            "",
            f"- **Model**: `{os.environ.get('OPENAI_MODEL', 'unknown')}` (`wire_api={os.environ.get('OPENAI_WIRE_API', 'responses')}`)",
            f"- **Frozen `validators/pipeline.py` SHA-256**: `{vhash}`",
            f"- **Fair Cost Basis**: Cache-invariant token-equivalent USD (`$0.50 / 1M` input, `$1.50 / 1M` output); actual billed cash USD also shown.",
            f"- **Strict Split Hygiene**: `H5_dev14` (14 dev videos) -> `H5_val5` (5 val videos) -> `H5_test5` (5 unseen test videos); zero test peeking.",
            "",
            "## 1. Full Iteration Scoreboard (Real `gpt-6.3-astra`, Frozen Validator)",
            "",
            "| Run | Valid Worlds (Rate) | Pass@1 | Avg Rounds | Calls | Prompt / Comp Tokens | Fair Cost | Fair Cost/Valid | Billed USD |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            *hist_rows,
            _row_md("H0_test5", t_h0),
            _row_md("H2_test5", t_h2),
            _row_md("H3_test5", t_h3),
            _row_md("H4_test5", t_h4),
            _row_md("H5_test5", t_h5),
            "",
            "## 2. Official Strict Dual-Track RSI Promotion Gate Verdicts (`harness/promote.py`)",
            "",
            "- Enabled flags: `strict_fidelity=True`, `use_uncached_cost=True`, `stage1_baseline`/`stage1_candidate` attached.",
            f"- Sign-off decision JSON: `{p_all24_signoff.decision_json_path}`",
            f"- Human audit checklist (manual intent/fidelity checkboxes, >=20% worlds): `{p_all24_signoff.checklist_markdown_path}`",
            "",
            "| Transition | Decision | Valid Delta | Uncached Cost Red. | Pass@1 Delta | EE RMSE (Cand/Delta) | Contact Err (ms) | Violation | Audit | Reasons |",
            "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |",
            _promo_row_md("test5 H0->H2", p_0_2),
            _promo_row_md("test5 H2->H4", p_2_4),
            _promo_row_md("test5 H2->H5", p_2_5),
            _promo_row_md("test5 H4->H5", p_4_5),
            _promo_row_md("test5 H0->H5", p_0_5),
            _promo_row_md("all24 H0->H5 (signoff)", p_all24_signoff),
            "",
            "## 2b. EE RMSE Exceedance & Empty/Generic-Intent Sample Audit (`all24` `H5`)",
            "",
            f"- **Explicit-intent subset (`n={len(explicit_rmses)}`) mean EE RMSE**: `{explicit_mean_rmse:.4f}`",
            f"- **Empty/Generic-intent subset (`n={len(ambiguous_rmses)}`) mean EE RMSE**: `{ambiguous_mean_rmse:.4f}`",
            "- The samples below either exceeded `max_ee_pos_rmse=0.95` OR had empty/generic intent prompts (recommended for natural-language intent annotation and controlled re-evaluation):",
            "",
            "| Split | Sample ID | Source / Family | Intent Type | EE RMSE | Contact Err (ms) | Current Intent Text |",
            "| --- | --- | --- | :---: | ---: | ---: | --- |",
            *(flagged_rmse_rows or ["| - | (none) | - | - | - | - | - |"]),
            "",
            "## 3. Full 24-Video `H5` Stress-Test Aggregate (`14 dev + 5 val + 5 test`)",
            "",
            f"- **Valid Worlds**: **`{pass24}/{tot24}` ({pass24/max(1,tot24):.1%})**",
            f"- **Pass@1**: **`{pass1_24}/{tot24}` ({pass1_24/max(1,tot24):.1%})**",
            f"- **Avg Rounds**: **`{avg_r24:.2f}`**",
            f"- **Total Tokens**: `{pt24}` prompt / `{ct24}` completion (`{pt24+ct24}` total)",
            f"- **Fair Token-Equiv Cost**: `${fair24:.5f}` (`${fair24/max(1,pass24):.5f}` / valid world) | **Billed Cash**: `${billed24:.5f}`",
            "",
            "| Dataset Source | Valid Worlds (Rate) | Pass@1 | Avg Rounds |",
            "| --- | --- | --- | ---: |",
            *ds_rows,
            "",
            "## 4. Per-Task Repair Trace (Unseen Test 5: `H0` vs `H2` vs `H4` vs `H5`)",
            "",
            "| Sample ID | Source / Family | H0 | H2 | H4 | H5 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        m0 = {r["task_id"]: r for r in t_h0["results"]}
        m2 = {r["task_id"]: r for r in t_h2["results"]}
        m4 = {r["task_id"]: r for r in t_h4["results"]}
        m5 = {r["task_id"]: r for r in t_h5["results"]}
        for s in full_test:
            def _fmt_t5(mp: dict[str, Any], tid: str) -> str:
                r = mp[tid]
                return f"{'PASS' if r['passed'] else 'FAIL'} (r={r['rounds_used']}, err={r['error_categories']})"
            lines.append(
                f"| `{s.sample_id}` | `{s.dataset_source}/{s.task_family}` | "
                f"{_fmt_t5(m0, s.sample_id)} | {_fmt_t5(m2, s.sample_id)} | "
                f"{_fmt_t5(m4, s.sample_id)} | {_fmt_t5(m5, s.sample_id)} |"
            )

        lines.extend(
            [
                "",
                "## 5. Full 24-Video Per-Task Trace (`H5`: Dev + Val + Test)",
                "",
                "| Split | Sample ID | Source / Family | Result | Rounds | Errors |",
                "| --- | --- | --- | :---: | ---: | --- |",
            ]
        )
        for s in all24_samples:
            r = by_id_h5.get(s.sample_id)
            if r:
                lines.append(
                    f"| `{s.split}` | `{s.sample_id}` | `{s.dataset_source}/{s.task_family}` | "
                    f"{'PASS' if r['passed'] else 'FAIL'} | {r['rounds_used']} | `{r['error_categories']}` |"
                )

        lines.extend(
            [
                "",
                "## 6. Stage 1 Dual-Engine Physics Evaluation (All Validated `H5` Worlds)",
                "",
                dual_md24,
                "## 7. Meta-Harness Synthesis",
                "",
                f"- **Runs aggregated**: `{meta_brief.runs_scanned}` (top-ranked: `{meta_brief.best_run_id}`)",
                f"- **Failure category counts**: `{meta_brief.failure_category_counts}`",
            ]
        )
        for hyp in meta_brief.recommended_hypotheses:
            lines.append(f"- {hyp}")

        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n[iterate_harness] ALL24_AB DONE -> {args.report_out}", flush=True)
        print(
            json.dumps(
                {
                    "H5_all24": f"{pass24}/{tot24}",
                    "H5_all24_pass_at_1": f"{pass1_24}/{tot24}",
                    "H5_all24_fair_cpvw": round(fair24 / max(1, pass24), 6),
                    "H0_to_H5": p_0_5.decision,
                    "H2_to_H5": p_2_5.decision,
                    "H4_to_H5": p_4_5.decision,
                    "H2_to_H5_fair_cost_red": round(p_2_5.cost_reduction_ratio, 4),
                    "H4_to_H5_fair_cost_red": round(p_4_5.cost_reduction_ratio, 4),
                    "all24_signoff_decision": p_all24_signoff.decision,
                    "all24_signoff_checklist": p_all24_signoff.checklist_markdown_path,
                    "explicit_intent_mean_ee_rmse": round(explicit_mean_rmse, 4),
                    "ambiguous_intent_mean_ee_rmse": round(ambiguous_mean_rmse, 4),
                    "flagged_rmse_or_intent_samples": flagged_intent_ids,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    if args.phase in ("val_h3", "val_h4"):
        is_h4 = args.phase == "val_h4"
        ver: HarnessVersion = "H4" if is_h4 else "H3"
        val_default_ids = ["droid_real_0002", "oxe_bridge_0001", "robonet_real_0000_sawyer"]
        val_by_id = {s.sample_id: s for s in val_m.samples}
        if args.sample_ids:
            val_samples = [all_by_id[sid] for sid in args.sample_ids if sid in all_by_id]
        else:
            val_samples = [val_by_id[sid] for sid in val_default_ids if sid in val_by_id]
        out_dir = rr / ("iter_val_H4" if is_h4 else "iter_val_H3")
        pb_path = out_dir / "playbook.json"
        pb_path.parent.mkdir(parents=True, exist_ok=True)
        # Seed strictly from dev/val runs (zero test peeking!).
        seed_dir = rr / ("iter_val_H3" if is_h4 else "iter_fast2_H2")
        if (seed_dir / "playbook.json").is_file():
            pb_path.write_text((seed_dir / "playbook.json").read_text(encoding="utf-8"), encoding="utf-8")
        skills_txt = _format_skills_text(seed_dir / "skills")
        res_v = _run_eval_version(
            label=f"{ver}_val",
            harness_version=ver,
            samples=val_samples,
            playbook_mode="cross_task",
            playbook_path=pb_path,
            strategy="iterative-repair",
            max_rounds=3,
            max_calls=max(args.max_calls_dev, 18),
            max_tokens=args.max_tokens,
            max_cost_usd=args.max_cost_usd,
            cache_dir=args.cache_dir,
            archive_dir=out_dir,
            skill_context=skills_txt,
        )
        print(
            json.dumps(
                {
                    "label": f"{ver}_val",
                    "samples": [s.sample_id for s in val_samples],
                    "passed": f"{res_v['passed_tasks']}/{res_v['total_tasks']}",
                    "valid_rate": res_v["valid_world_rate"],
                    "pass_at_1": res_v["pass_at_1"],
                    "avg_rounds": res_v["avg_rounds"],
                    "cost_usd": res_v["total_cost_usd"],
                    "cost_per_valid": res_v.get("cost_per_valid_world"),
                    "tasks": [
                        {
                            "task_id": r["task_id"],
                            "passed": r["passed"],
                            "rounds": r["rounds_used"],
                            "errors": r["error_categories"],
                            "round_dir": str(out_dir / "tasks" / r["task_id"]),
                        }
                        for r in res_v["results"]
                    ],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.phase == "test5_ab":
        full_test = list(test_m.samples)
        iso_calls = 20
        iso_tokens = args.max_tokens
        iso_cost = args.max_cost_usd

        def _promo_dict(d: dict[str, Any]) -> dict[str, Any]:
            cp = dict(d)
            if cp.get("cost_per_valid_world") is None:
                cp["cost_per_valid_world"] = float(cp.get("total_cost_usd", 0.0))
            return cp

        def _seed_pb(dst_dir: Path, src_pb_dir: Path) -> tuple[Path, str]:
            dst_pb = dst_dir / "playbook.json"
            dst_pb.parent.mkdir(parents=True, exist_ok=True)
            src_pb = src_pb_dir / "playbook.json"
            if src_pb.is_file():
                dst_pb.write_text(src_pb.read_text(encoding="utf-8"), encoding="utf-8")
            return dst_pb, _format_skills_text(src_pb_dir / "skills")

        # Strict train/test separation: seed H2/H3/H4 ONLY from dev/val archives.
        t_h0 = _run_eval_version(
            label="H0_test5",
            harness_version="H0",
            samples=full_test,
            playbook_mode="none",
            playbook_path=rr / "iter_test5_H0" / "playbook.json",
            strategy="iterative-repair",
            max_rounds=3,
            max_calls=iso_calls,
            max_tokens=iso_tokens,
            max_cost_usd=iso_cost,
            cache_dir=args.cache_dir,
            archive_dir=rr / "iter_test5_H0",
        )
        pb2, sk2 = _seed_pb(rr / "iter_test5_H2", rr / "iter_fast2_H2")
        t_h2 = _run_eval_version(
            label="H2_test5",
            harness_version="H2",
            samples=full_test,
            playbook_mode="cross_task",
            playbook_path=pb2,
            strategy="iterative-repair",
            max_rounds=3,
            max_calls=iso_calls,
            max_tokens=iso_tokens,
            max_cost_usd=iso_cost,
            cache_dir=args.cache_dir,
            archive_dir=rr / "iter_test5_H2",
            skill_context=sk2,
        )
        pb3, sk3 = _seed_pb(rr / "iter_test5_H3", rr / "iter_val_H3")
        t_h3 = _run_eval_version(
            label="H3_test5",
            harness_version="H3",
            samples=full_test,
            playbook_mode="cross_task",
            playbook_path=pb3,
            strategy="iterative-repair",
            max_rounds=3,
            max_calls=iso_calls,
            max_tokens=iso_tokens,
            max_cost_usd=iso_cost,
            cache_dir=args.cache_dir,
            archive_dir=rr / "iter_test5_H3",
            skill_context=sk3,
        )
        pb4, sk4 = _seed_pb(rr / "iter_test5_H4", rr / "iter_val_H4")
        t_h4 = _run_eval_version(
            label="H4_test5",
            harness_version="H4",
            samples=full_test,
            playbook_mode="cross_task",
            playbook_path=pb4,
            strategy="iterative-repair",
            max_rounds=3,
            max_calls=iso_calls,
            max_tokens=iso_tokens,
            max_cost_usd=iso_cost,
            cache_dir=args.cache_dir,
            archive_dir=rr / "iter_test5_H4",
            skill_context=sk4,
        )

        # Official RSI promotion gates (harness/promote.py, frozen validator SHA-256).
        p_0_2 = evaluate_promotion(
            _promo_dict(t_h0), _promo_dict(t_h2),
            expected_validator_hash=vhash,
            world_bank_dir=rr / "iter_test5_H2" / "world_bank",
            output_dir=rr / "promotions" / "test5_H0_to_H2",
        )
        p_2_3 = evaluate_promotion(
            _promo_dict(t_h2), _promo_dict(t_h3),
            expected_validator_hash=vhash,
            world_bank_dir=rr / "iter_test5_H3" / "world_bank",
            output_dir=rr / "promotions" / "test5_H2_to_H3",
        )
        p_3_4 = evaluate_promotion(
            _promo_dict(t_h3), _promo_dict(t_h4),
            expected_validator_hash=vhash,
            world_bank_dir=rr / "iter_test5_H4" / "world_bank",
            output_dir=rr / "promotions" / "test5_H3_to_H4",
        )
        p_0_4 = evaluate_promotion(
            _promo_dict(t_h0), _promo_dict(t_h4),
            expected_validator_hash=vhash,
            world_bank_dir=rr / "iter_test5_H4" / "world_bank",
            output_dir=rr / "promotions" / "test5_H0_to_H4",
        )

        b_h0 = _eval_world_bank_stage1(full_test, rr / "iter_test5_H0" / "world_bank", prereg, label="H0_test5")
        b_h2 = _eval_world_bank_stage1(full_test, rr / "iter_test5_H2" / "world_bank", prereg, label="H2_test5")
        b_h3 = _eval_world_bank_stage1(full_test, rr / "iter_test5_H3" / "world_bank", prereg, label="H3_test5")
        b_h4 = _eval_world_bank_stage1(full_test, rr / "iter_test5_H4" / "world_bank", prereg, label="H4_test5")
        dual_anim = _eval_world_bank_stage1(full_test, rr / "iter_test5_H4" / "world_bank", prereg, label="animation_engine", mode="animation_engine")
        dual_phys = _eval_world_bank_stage1(full_test, rr / "iter_test5_H4" / "world_bank", prereg, label="physics_engine", mode="physics_engine")
        dual_md = render_comparison_markdown(build_comparison_report(dual_anim, dual_phys, comparison_type="engine_ab"))

        meta_brief = aggregate_harness_runs(rr, output_dir=rr / "iter_meta_summary")

        def _load_opt(p: Path) -> dict[str, Any] | None:
            return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

        hist_rows: list[str] = []
        for lbl, rel in (
            ("H0_fast2", "iter_fast2_H0/summary_with_budget.json"),
            ("H1_fast2", "iter_fast2_H1/summary_with_budget.json"),
            ("H2_fast2", "iter_fast2_H2/summary_with_budget.json"),
            ("H3_val", "iter_val_H3/summary_with_budget.json"),
            ("H4_val", "iter_val_H4/summary_with_budget.json"),
        ):
            obj_opt = _load_opt(rr / rel)
            if obj_opt is not None:
                hist_rows.append(_row_md(lbl, obj_opt))

        lines = [
            "# Real-API Harness RSI Iteration Report (`H0 -> H1 -> H2 -> H3 -> H4`)",
            "",
            f"- **Model**: `{os.environ.get('OPENAI_MODEL', 'unknown')}` (`wire_api={os.environ.get('OPENAI_WIRE_API', 'responses')}`)",
            f"- **Frozen `validators/pipeline.py` SHA-256**: `{vhash}`",
            f"- **Iso-Budget caps (per test5 run)**: `max_rounds=3`, `max_calls={iso_calls}`, `max_tokens={iso_tokens}`, `max_cost_usd={iso_cost}`",
            f"- **Unseen Test 5 videos (`real_all24_test.json`)**: `{', '.join(s.sample_id + ' (' + s.dataset_source + '/' + s.task_family + ')' for s in full_test)}`",
            f"- **Playbook/Skill provenance**: Strictly dev/val-only (`H2 <- iter_fast2_H2`, `H3 <- iter_val_H3`, `H4 <- iter_val_H4`); zero test peeking.",
            "",
            "## 1. Full Iteration Scoreboard (Real `gpt-6.3-astra`, Frozen Validator)",
            "",
            "| Run | Valid Worlds (Rate) | Pass@1 | Avg Rounds | Calls | Total Tokens | Cost (USD) | Cost / Valid |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            *hist_rows,
            _row_md("H0_test5", t_h0),
            _row_md("H2_test5", t_h2),
            _row_md("H3_test5", t_h3),
            _row_md("H4_test5", t_h4),
            "",
            "## 2. Official RSI Promotion Gate Verdicts (`harness/promote.py`, Unseen Test 5)",
            "",
            "| Transition | Decision | Hidden Valid Rate Delta | Cost Reduction | Audit Samples | Reasons |",
            "| --- | :---: | ---: | ---: | ---: | --- |",
            f"| `H0 -> H2` | **`{p_0_2.decision}`** | `{p_0_2.hidden_valid_rate_delta:+.1%}` | `{p_0_2.cost_reduction_ratio:+.1%}` | {p_0_2.audit_sample_count} | {'; '.join(p_0_2.reasons) or 'All gates passed'} |",
            f"| `H2 -> H3` | **`{p_2_3.decision}`** | `{p_2_3.hidden_valid_rate_delta:+.1%}` | `{p_2_3.cost_reduction_ratio:+.1%}` | {p_2_3.audit_sample_count} | {'; '.join(p_2_3.reasons) or 'All gates passed'} |",
            f"| `H3 -> H4` | **`{p_3_4.decision}`** | `{p_3_4.hidden_valid_rate_delta:+.1%}` | `{p_3_4.cost_reduction_ratio:+.1%}` | {p_3_4.audit_sample_count} | {'; '.join(p_3_4.reasons) or 'All gates passed'} |",
            f"| `H0 -> H4` | **`{p_0_4.decision}`** | `{p_0_4.hidden_valid_rate_delta:+.1%}` | `{p_0_4.cost_reduction_ratio:+.1%}` | {p_0_4.audit_sample_count} | {'; '.join(p_0_4.reasons) or 'All gates passed'} |",
            "",
            "## 3. Per-Task Repair Trace (All 5 Unseen Test Videos)",
            "",
            "| Sample ID | Source / Family | H0 | H2 | H3 | H4 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        m0 = {r["task_id"]: r for r in t_h0["results"]}
        m2 = {r["task_id"]: r for r in t_h2["results"]}
        m3 = {r["task_id"]: r for r in t_h3["results"]}
        m4 = {r["task_id"]: r for r in t_h4["results"]}
        for s in full_test:
            def _fmt5(mp: dict[str, Any], tid: str) -> str:
                r = mp[tid]
                return f"{'PASS' if r['passed'] else 'FAIL'} (r={r['rounds_used']}, err={r['error_categories']})"
            lines.append(
                f"| `{s.sample_id}` | `{s.dataset_source}/{s.task_family}` | "
                f"{_fmt5(m0, s.sample_id)} | {_fmt5(m2, s.sample_id)} | "
                f"{_fmt5(m3, s.sample_id)} | {_fmt5(m4, s.sample_id)} |"
            )

        lines.extend(
            [
                "",
                "## 4. Stage 1 Physics Quality on Validated `test5` Worlds",
                "",
                "| Version | Evaluated Worlds | Mean EE RMSE | Mean Contact Err (ms) | Mean Constraint Violation Rate |",
                "| --- | ---: | ---: | ---: | ---: |",
                f"| `H0_test5` | {b_h0.sample_count} | {b_h0.mean_ee_pos_rmse:.4f} | {b_h0.mean_contact_event_time_error_ms:.2f} | {b_h0.mean_constraint_violation_rate:.4f} |",
                f"| `H2_test5` | {b_h2.sample_count} | {b_h2.mean_ee_pos_rmse:.4f} | {b_h2.mean_contact_event_time_error_ms:.2f} | {b_h2.mean_constraint_violation_rate:.4f} |",
                f"| `H3_test5` | {b_h3.sample_count} | {b_h3.mean_ee_pos_rmse:.4f} | {b_h3.mean_contact_event_time_error_ms:.2f} | {b_h3.mean_constraint_violation_rate:.4f} |",
                f"| `H4_test5` | {b_h4.sample_count} | {b_h4.mean_ee_pos_rmse:.4f} | {b_h4.mean_contact_event_time_error_ms:.2f} | {b_h4.mean_constraint_violation_rate:.4f} |",
                "",
                "### Dual-Engine Comparison on Validated `H4_test5` Worlds",
                "",
                dual_md,
                "## 5. Meta-Harness Synthesis",
                "",
                f"- **Runs aggregated**: `{meta_brief.runs_scanned}` (top-ranked: `{meta_brief.best_run_id}`)",
                f"- **Failure category counts**: `{meta_brief.failure_category_counts}`",
            ]
        )
        for hyp in meta_brief.recommended_hypotheses:
            lines.append(f"- {hyp}")

        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n[iterate_harness] TEST5_AB DONE -> {args.report_out}")
        print(
            json.dumps(
                {
                    "H0_test5": f"{t_h0['passed_tasks']}/{t_h0['total_tasks']}",
                    "H2_test5": f"{t_h2['passed_tasks']}/{t_h2['total_tasks']}",
                    "H3_test5": f"{t_h3['passed_tasks']}/{t_h3['total_tasks']}",
                    "H4_test5": f"{t_h4['passed_tasks']}/{t_h4['total_tasks']}",
                    "H0_to_H2": p_0_2.decision,
                    "H2_to_H3": p_2_3.decision,
                    "H3_to_H4": p_3_4.decision,
                    "H0_to_H4": p_0_4.decision,
                    "total_test5_cost_usd": round(
                        t_h0["total_cost_usd"] + t_h2["total_cost_usd"] + t_h3["total_cost_usd"] + t_h4["total_cost_usd"],
                        6,
                    ),
                },
                indent=2,
            )
        )
        return 0

    if args.phase in ("h0_h1", "all"):
        h0_dev = _run_eval_version(
            label="H0_dev",
            harness_version="H0",
            samples=dev_samples,
            playbook_mode="none",
            playbook_path=rr / "iter_H0_dev" / "playbook.json",
            strategy="iterative-repair",
            max_rounds=3,
            max_calls=args.max_calls_dev,
            max_tokens=args.max_tokens,
            max_cost_usd=args.max_cost_usd,
            cache_dir=args.cache_dir,
            archive_dir=rr / "iter_H0_dev",
        )
        h1_dev = _run_eval_version(
            label="H1_dev",
            harness_version="H1",
            samples=dev_samples,
            playbook_mode="cross_task",
            playbook_path=rr / "iter_H1_dev" / "playbook.json",
            strategy="iterative-repair",
            max_rounds=3,
            max_calls=args.max_calls_dev,
            max_tokens=args.max_tokens,
            max_cost_usd=args.max_cost_usd,
            cache_dir=args.cache_dir,
            archive_dir=rr / "iter_H1_dev",
        )
        if args.phase == "h0_h1":
            print(
                json.dumps(
                    {
                        "H0_dev_valid_rate": h0_dev["valid_world_rate"],
                        "H1_dev_valid_rate": h1_dev["valid_world_rate"],
                    },
                    indent=2,
                )
            )
            return 0
    else:
        h0_dev = json.loads((rr / "iter_H0_dev" / "summary_with_budget.json").read_text(encoding="utf-8"))
        h1_dev = json.loads((rr / "iter_H1_dev" / "summary_with_budget.json").read_text(encoding="utf-8"))

    # Test runs (strictly unseen real_all24_test under identical iso-budget caps).
    h0_test = _run_eval_version(
        label="H0_test",
        harness_version="H0",
        samples=test_samples,
        playbook_mode="none",
        playbook_path=rr / "iter_H0_test" / "playbook.json",
        strategy="iterative-repair",
        max_rounds=3,
        max_calls=args.max_calls_test,
        max_tokens=args.max_tokens,
        max_cost_usd=args.max_cost_usd,
        cache_dir=args.cache_dir,
        archive_dir=rr / "iter_H0_test",
    )
    h1_test = _run_eval_version(
        label="H1_test",
        harness_version="H1",
        samples=test_samples,
        playbook_mode="none",
        playbook_path=rr / "iter_H1_test" / "playbook.json",
        strategy="iterative-repair",
        max_rounds=3,
        max_calls=args.max_calls_test,
        max_tokens=args.max_tokens,
        max_cost_usd=args.max_cost_usd,
        cache_dir=args.cache_dir,
        archive_dir=rr / "iter_H1_test",
    )

    # Seed H2 strictly from H1 DEV playbook & 5-section skills (zero test peeking!).
    h2_dir = rr / "iter_H2_test"
    h2_pb_path = h2_dir / "playbook.json"
    h2_pb_path.parent.mkdir(parents=True, exist_ok=True)
    h1_dev_pb = rr / "iter_H1_dev" / "playbook.json"
    if h1_dev_pb.is_file():
        h2_pb_path.write_text(h1_dev_pb.read_text(encoding="utf-8"), encoding="utf-8")
    h1_skill_ctx = _format_skills_text(rr / "iter_H1_dev" / "skills")
    h2_test = _run_eval_version(
        label="H2_test",
        harness_version="H2",
        samples=test_samples,
        playbook_mode="cross_task",
        playbook_path=h2_pb_path,
        strategy="iterative-repair",
        max_rounds=3,
        max_calls=args.max_calls_test,
        max_tokens=args.max_tokens,
        max_cost_usd=args.max_cost_usd,
        cache_dir=args.cache_dir,
        archive_dir=h2_dir,
        skill_context=h1_skill_ctx,
    )

    # Stage 1 physics evaluation & dual-engine check on best test worlds.
    b_h0 = _eval_world_bank_stage1(test_samples, rr / "iter_H0_test" / "world_bank", prereg, label="H0_test")
    b_h1 = _eval_world_bank_stage1(test_samples, rr / "iter_H1_test" / "world_bank", prereg, label="H1_test")
    b_h2 = _eval_world_bank_stage1(test_samples, rr / "iter_H2_test" / "world_bank", prereg, label="H2_test")
    dual_anim = _eval_world_bank_stage1(test_samples, rr / "iter_H2_test" / "world_bank", prereg, label="animation_engine", mode="animation_engine")
    dual_phys = _eval_world_bank_stage1(test_samples, rr / "iter_H2_test" / "world_bank", prereg, label="physics_engine", mode="physics_engine")
    dual_md = render_comparison_markdown(build_comparison_report(dual_anim, dual_phys, comparison_type="engine_ab"))

    # Official RSI promotion gates (harness/promote.py, frozen validator SHA-256).
    p_0_1 = evaluate_promotion(
        h0_test,
        h1_test,
        expected_validator_hash=vhash,
        world_bank_dir=rr / "iter_H1_test" / "world_bank",
        output_dir=rr / "promotions" / "H0_to_H1",
    )
    p_1_2 = evaluate_promotion(
        h1_test,
        h2_test,
        expected_validator_hash=vhash,
        world_bank_dir=rr / "iter_H2_test" / "world_bank",
        output_dir=rr / "promotions" / "H1_to_H2",
    )
    p_0_2 = evaluate_promotion(
        h0_test,
        h2_test,
        expected_validator_hash=vhash,
        world_bank_dir=rr / "iter_H2_test" / "world_bank",
        output_dir=rr / "promotions" / "H0_to_H2",
    )

    meta_brief = aggregate_harness_runs(rr, output_dir=rr / "iter_meta_summary")

    model_name = os.environ.get("OPENAI_MODEL", "unknown")
    lines = [
        "# Real-API Harness RSI Iteration Report (`H0 -> H1 -> H2`)",
        "",
        f"- **Model**: `{model_name}` (`wire_api={os.environ.get('OPENAI_WIRE_API', 'responses')}`)",
        f"- **Frozen `validators/pipeline.py` SHA-256**: `{vhash}`",
        f"- **Dev samples (`real_all24_dev`, {len(dev_samples)})**: `{', '.join(s.sample_id for s in dev_samples)}`",
        f"- **Unseen Test samples (`real_all24_test`, {len(test_samples)})**: `{', '.join(s.sample_id for s in test_samples)}`",
        "",
        "## 1. Iteration Scoreboard (Dev & Unseen Test, Iso-Budget Caps)",
        "",
        "| Run | Valid Worlds (Rate) | Pass@1 | Avg Rounds | Calls | Total Tokens | Cost (USD) | Cost / Valid |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        _row_md("H0_dev", h0_dev),
        _row_md("H1_dev", h1_dev),
        _row_md("H0_test", h0_test),
        _row_md("H1_test", h1_test),
        _row_md("H2_test", h2_test),
        "",
        "## 2. Official RSI Promotion Gate Verdicts (`harness/promote.py`)",
        "",
        "| Transition | Decision | Hidden Valid Rate Delta | Cost Reduction | Audit Samples | Reasons |",
        "| --- | :---: | ---: | ---: | ---: | --- |",
        f"| `H0 -> H1` | **`{p_0_1.decision}`** | `{p_0_1.hidden_valid_rate_delta:+.1%}` | `{p_0_1.cost_reduction_ratio:+.1%}` | {p_0_1.audit_sample_count} | {'; '.join(p_0_1.reasons) or 'All gates passed'} |",
        f"| `H1 -> H2` | **`{p_1_2.decision}`** | `{p_1_2.hidden_valid_rate_delta:+.1%}` | `{p_1_2.cost_reduction_ratio:+.1%}` | {p_1_2.audit_sample_count} | {'; '.join(p_1_2.reasons) or 'All gates passed'} |",
        f"| `H0 -> H2` | **`{p_0_2.decision}`** | `{p_0_2.hidden_valid_rate_delta:+.1%}` | `{p_0_2.cost_reduction_ratio:+.1%}` | {p_0_2.audit_sample_count} | {'; '.join(p_0_2.reasons) or 'All gates passed'} |",
        "",
        "## 3. Per-Task Trace on Unseen Test Split",
        "",
        "| Sample ID | Template | H0 | H1 | H2 |",
        "| --- | --- | --- | --- | --- |",
    ]
    h0_map = {r["task_id"]: r for r in h0_test["results"]}
    h1_map = {r["task_id"]: r for r in h1_test["results"]}
    h2_map = {r["task_id"]: r for r in h2_test["results"]}
    for s in test_samples:
        def _fmt_t(rmap, tid):
            r = rmap[tid]
            st = "PASS" if r["passed"] else "FAIL"
            return f"{st} (r={r['rounds_used']}, err={r['error_categories']})"
        lines.append(
            f"| `{s.sample_id}` | `{s.task_family}` | {_fmt_t(h0_map, s.sample_id)} | "
            f"{_fmt_t(h1_map, s.sample_id)} | {_fmt_t(h2_map, s.sample_id)} |"
        )

    lines.extend(
        [
            "",
            "## 4. Stage 1 Physics Quality on Validated Test Worlds (`H0` / `H1` / `H2`)",
            "",
            "| Version | Evaluated Worlds | Mean EE RMSE | Mean Contact Err (ms) | Mean Constraint Violation Rate |",
            "| --- | ---: | ---: | ---: | ---: |",
            f"| `H0_test` | {b_h0.sample_count} | {b_h0.mean_ee_pos_rmse:.4f} | {b_h0.mean_contact_event_time_error_ms:.2f} | {b_h0.mean_constraint_violation_rate:.4f} |",
            f"| `H1_test` | {b_h1.sample_count} | {b_h1.mean_ee_pos_rmse:.4f} | {b_h1.mean_contact_event_time_error_ms:.2f} | {b_h1.mean_constraint_violation_rate:.4f} |",
            f"| `H2_test` | {b_h2.sample_count} | {b_h2.mean_ee_pos_rmse:.4f} | {b_h2.mean_contact_event_time_error_ms:.2f} | {b_h2.mean_constraint_violation_rate:.4f} |",
            "",
            dual_md,
            "## 5. Meta-Harness Synthesis & Next-Iteration (`H3`) Hypotheses",
            "",
            f"- **Top-ranked run across archive**: `{meta_brief.best_run_id}`",
            f"- **Failure counts**: `{meta_brief.failure_category_counts}`",
        ]
    )
    for hyp in meta_brief.recommended_hypotheses:
        lines.append(f"- {hyp}")

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[iterate_harness] DONE -> {args.report_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
