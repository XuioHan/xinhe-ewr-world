"""RSI Harness version promotion evaluator (H_t -> H_{t+1}) and 20% human audit sampler."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

DEFAULT_VALIDATOR_PATH = Path(__file__).resolve().parent.parent / "validators" / "pipeline.py"


def compute_validator_hash(validator_path: Path | None = None) -> str:
    """Compute SHA-256 hex digest of validators/pipeline.py for audit separation."""
    target = Path(validator_path) if validator_path is not None else DEFAULT_VALIDATOR_PATH
    return hashlib.sha256(target.read_bytes()).hexdigest()


class PromotionDecision(BaseModel):
    decision: Literal["PROMOTE", "REJECT"]
    reasons: list[str] = Field(default_factory=list)
    validator_hash_baseline: str | None = None
    validator_hash_candidate: str | None = None
    hidden_valid_rate_delta: float = 0.0
    cost_reduction_ratio: float = 0.0
    regression_rate_delta: float = 0.0
    strict_fidelity: bool = False
    pass_at_1_delta: float | None = None
    uncached_cost_reduction_ratio: float | None = None
    stage1_candidate_ee_rmse: float | None = None
    stage1_ee_rmse_delta: float | None = None
    stage1_candidate_contact_err_ms: float | None = None
    stage1_candidate_violation_rate: float | None = None
    audit_status: Literal["not_required", "pending_human_audit", "approved", "rejected"] = "not_required"
    audit_sample_count: int = 0
    audit_samples: list[dict[str, Any]] = Field(default_factory=list)
    checklist_markdown_path: str | None = None
    decision_json_path: str | None = None


def _effective_cost_per_valid(summary: dict[str, Any]) -> tuple[float, float | None]:
    """Return (reported_cost_per_valid, uncached_token_cost_per_valid)."""
    raw_cpvw = summary.get("cost_per_valid_world")
    if raw_cpvw is None:
        reported = float(summary.get("total_cost_usd", 0.0) or 0.0)
    else:
        reported = float(raw_cpvw)

    if summary.get("uncached_cost_per_valid_world") is not None:
        return reported, float(summary["uncached_cost_per_valid_world"])

    usage = summary.get("budget_usage")
    if isinstance(usage, dict) and ("prompt_tokens" in usage or "completion_tokens" in usage):
        pt = int(usage.get("prompt_tokens", 0) or 0)
        ct = int(usage.get("completion_tokens", 0) or 0)
        model_name = str(usage.get("model") or summary.get("model") or "")
        in_rate, out_rate = (0.50, 1.50)
        if model_name:
            try:
                from adapters.openai_adapter import resolve_model_pricing

                in_rate, out_rate = resolve_model_pricing(model_name)
            except Exception:
                in_rate, out_rate = (0.50, 1.50)
        total_uncached = (pt * in_rate + ct * out_rate) / 1_000_000.0
        passed = int(summary.get("passed_tasks", 0) or 0)
        total = int(summary.get("total_tasks", len(summary.get("results", []))) or 0)
        if passed > 0 or total > 0:
            return reported, (total_uncached / passed) if passed > 0 else total_uncached

    return reported, None


def _collect_world_audit_item(world_dir: Path) -> dict[str, Any]:
    meta_path = world_dir / "metadata.json"
    ewr_path = world_dir / "ewr.json"
    rep_path = world_dir / "validation_report.json"

    item: dict[str, Any] = {"world_dir": str(world_dir), "task_id": world_dir.name}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        item["ewr_hash"] = meta.get("ewr_hash")
        item["template"] = meta.get("template")
        item["rounds_used"] = meta.get("rounds_used")
        item["repaired"] = meta.get("repaired")
        item["metrics"] = meta.get("metrics", {})
    if ewr_path.exists():
        ewr = json.loads(ewr_path.read_text(encoding="utf-8"))
        item["num_objects"] = len(ewr.get("entities", {}).get("objects", []))
        item["num_fixtures"] = len(ewr.get("entities", {}).get("fixtures", []))
        item["num_stages"] = len(ewr.get("task", {}).get("stages", []))
        item["obs_fields"] = ewr.get("observation", {}).get("fields", [])
    if rep_path.exists():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        item["validator_passed"] = rep.get("passed")
    return item


def _sample_audit_worlds(
    candidate_summary: dict[str, Any],
    *,
    world_bank_dir: Path | str | None,
    sample_rate: float,
    seed: int,
) -> list[dict[str, Any]]:
    candidate_dirs: list[Path] = []
    for r in candidate_summary.get("results", []):
        wdir = r.get("world_dir")
        if wdir and Path(wdir).exists():
            candidate_dirs.append(Path(wdir))

    if not candidate_dirs and world_bank_dir is not None:
        wb = Path(world_bank_dir)
        if wb.exists():
            candidate_dirs = sorted(
                p for p in wb.iterdir() if p.is_dir() and (p / "ewr.json").exists()
            )

    if not candidate_dirs:
        return []

    k = max(1, math.ceil(len(candidate_dirs) * sample_rate))
    k = min(k, len(candidate_dirs))
    rng = random.Random(seed)
    chosen = rng.sample(sorted(candidate_dirs, key=lambda p: p.name), k)
    return [_collect_world_audit_item(p) for p in chosen]


def _render_checklist_markdown(decision: PromotionDecision) -> str:
    lines = [
        "# RSI Promotion Human Audit Checklist",
        "",
        f"- **Decision**: `{decision.decision}`",
        f"- **Strict Fidelity Mode**: `{decision.strict_fidelity}`",
        f"- **Audit Status**: `{decision.audit_status}`",
        f"- **Hidden Valid Rate Delta**: `{decision.hidden_valid_rate_delta:+.2%}`",
        f"- **Cost Reduction Ratio**: `{decision.cost_reduction_ratio:+.2%}`",
        f"- **Uncached Cost Reduction Ratio**: "
        + (
            f"`{decision.uncached_cost_reduction_ratio:+.2%}`"
            if decision.uncached_cost_reduction_ratio is not None
            else "`N/A`"
        ),
        f"- **Regression Rate Delta**: `{decision.regression_rate_delta:+.2%}`",
        f"- **Pass@1 Delta**: "
        + (f"`{decision.pass_at_1_delta:+.2%}`" if decision.pass_at_1_delta is not None else "`N/A`"),
        f"- **Stage 1 EE RMSE (Cand / Delta)**: "
        + (
            f"`{decision.stage1_candidate_ee_rmse:.4f}`"
            if decision.stage1_candidate_ee_rmse is not None
            else "`N/A`"
        )
        + " / "
        + (
            f"`{decision.stage1_ee_rmse_delta:+.4f}`"
            if decision.stage1_ee_rmse_delta is not None
            else "`N/A`"
        ),
        f"- **Stage 1 Contact Err (ms)**: "
        + (
            f"`{decision.stage1_candidate_contact_err_ms:.2f}`"
            if decision.stage1_candidate_contact_err_ms is not None
            else "`N/A`"
        ),
        f"- **Stage 1 Constraint Violation Rate**: "
        + (
            f"`{decision.stage1_candidate_violation_rate:.4f}`"
            if decision.stage1_candidate_violation_rate is not None
            else "`N/A`"
        ),
        f"- **Sampled Worlds (>= 20%)**: `{decision.audit_sample_count}`",
        "",
        "## Manual Intent & Fidelity Verification Checkboxes",
        "",
        "- [ ] Target object matches real video prefix",
        "- [ ] Motion direction / goal matches language intent & prefix",
        "- [ ] No scene oversimplification / validator hacking (e.g., removing key obstacles or hollowing tasks)",
        "",
        "## Sampled Worlds for Manual Trajectory & Reward Verification",
        "",
        "| Task ID | Template | Objects | Stages | Expert Rate | Replay Max Diff | World Dir |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in decision.audit_samples:
        metrics = s.get("metrics", {})
        lines.append(
            f"| `{s.get('task_id')}` | `{s.get('template', 'n/a')}` | "
            f"{s.get('num_objects', 'n/a')} | {s.get('num_stages', 0)} | "
            f"{metrics.get('expert_success_rate', 'n/a')} | "
            f"{metrics.get('replay_max_qpos_diff', 'n/a')} | `{s.get('world_dir')}` |"
        )
    return "\n".join(lines) + "\n"


def evaluate_promotion(
    baseline_summary: dict[str, Any],
    candidate_summary: dict[str, Any],
    *,
    approved_validator_change: bool = False,
    expected_validator_hash: str | None = None,
    world_bank_dir: Path | str | None = "world_bank",
    audit_sample_rate: float = 0.20,
    audit_seed: int = 42,
    output_dir: Path | str | None = None,
    strict_fidelity: bool = False,
    use_uncached_cost: bool = False,
    min_eval_samples: int = 0,
    max_pass_at_1_drop: float = 0.05,
    stage1_baseline: dict[str, Any] | None = None,
    stage1_candidate: dict[str, Any] | None = None,
    max_ee_pos_rmse: float = 0.95,
    max_ee_rmse_regression: float = 0.05,
    max_contact_time_error_ms: float = 250.0,
    max_contact_err_regression_ms: float = 30.0,
    max_constraint_violation_rate: float = 0.02,
    require_human_audit: bool = False,
    human_audit_approved: bool | None = None,
) -> PromotionDecision:
    """Evaluate whether candidate H_{t+1} passes all RSI promotion gates over H_t."""
    reasons: list[str] = []

    base_vhash = baseline_summary.get("validator_sha256")
    cand_vhash = candidate_summary.get("validator_sha256")
    if expected_validator_hash is not None and cand_vhash and cand_vhash != expected_validator_hash:
        if not approved_validator_change:
            reasons.append(
                f"validator_sha256 changed from expected {expected_validator_hash[:12]} to {cand_vhash[:12]} without --approved-validator-change"
            )
    if base_vhash and cand_vhash and base_vhash != cand_vhash and not approved_validator_change:
        reasons.append(
            f"validator_sha256 mismatch between H_t ({base_vhash[:12]}) and H_{{t+1}} ({cand_vhash[:12]}) without --approved-validator-change"
        )

    # Zero new safety/leakage/replay/unsolvable regressions.
    safety = candidate_summary.get("safety", {})
    for key, label in (
        ("new_reward_leakage", "new reward leakage detected"),
        ("new_unsolvable_count", "new unsolvable tasks detected"),
        ("unauthorized_ops", "unauthorized sandbox operations detected"),
        ("replay_inconsistencies", "replay inconsistency detected"),
    ):
        if int(safety.get(key, 0)) > 0:
            reasons.append(f"{label}: {key}={safety.get(key)}")

    # 1. Sample-size floor.
    eff_min_samples = min_eval_samples if min_eval_samples > 0 else (10 if strict_fidelity else 0)
    cand_total_tasks = int(
        candidate_summary.get("total_tasks", len(candidate_summary.get("results", []))) or 0
    )
    if eff_min_samples > 0 and cand_total_tasks < eff_min_samples:
        reasons.append(
            f"insufficient evaluation sample size: total_tasks={cand_total_tasks} (< {eff_min_samples} required)"
        )

    base_hidden = float(
        baseline_summary.get(
            "hidden_valid_world_rate", baseline_summary.get("valid_world_rate", 0.0)
        )
    )
    cand_hidden = float(
        candidate_summary.get(
            "hidden_valid_world_rate", candidate_summary.get("valid_world_rate", 0.0)
        )
    )
    hidden_delta = cand_hidden - base_hidden

    base_cost_rep, base_cost_uncached = _effective_cost_per_valid(baseline_summary)
    cand_cost_rep, cand_cost_uncached = _effective_cost_per_valid(candidate_summary)
    reported_cost_reduction = (
        ((base_cost_rep - cand_cost_rep) / base_cost_rep) if base_cost_rep > 0.0 else 0.0
    )
    uncached_cost_reduction: float | None = None
    if base_cost_uncached is not None and cand_cost_uncached is not None and base_cost_uncached > 0.0:
        uncached_cost_reduction = (base_cost_uncached - cand_cost_uncached) / base_cost_uncached

    if (strict_fidelity or use_uncached_cost) and uncached_cost_reduction is not None:
        cost_reduction = uncached_cost_reduction
    else:
        cost_reduction = reported_cost_reduction

    base_reg = float(
        baseline_summary.get(
            "regression_pass_rate", baseline_summary.get("repair_success_rate", 1.0)
        )
    )
    cand_reg = float(
        candidate_summary.get(
            "regression_pass_rate", candidate_summary.get("repair_success_rate", 1.0)
        )
    )
    reg_delta = cand_reg - base_reg

    if reg_delta < -0.02 - 1e-12:
        reasons.append(
            f"regression pass rate dropped by {-reg_delta:.2%} (> 2.00% limit)"
        )

    # 2. Pass@1 non-regression & strict valid-rate non-regression.
    pass_at_1_delta: float | None = None
    if "pass_at_1" in baseline_summary and "pass_at_1" in candidate_summary:
        pass_at_1_delta = float(candidate_summary["pass_at_1"]) - float(baseline_summary["pass_at_1"])
        if pass_at_1_delta < -max_pass_at_1_drop - 1e-12:
            reasons.append(
                f"pass_at_1 dropped by {-pass_at_1_delta:.2%} (> {max_pass_at_1_drop:.2%} limit)"
            )

    if strict_fidelity and hidden_delta < -1e-12:
        reasons.append(f"hidden valid world rate regressed by {hidden_delta:+.2%}")

    # 3. Stage 1 real-video physics & trajectory fidelity gate.
    s1_base = stage1_baseline if stage1_baseline is not None else baseline_summary.get("stage1_eval")
    s1_cand = stage1_candidate if stage1_candidate is not None else candidate_summary.get("stage1_eval")
    stage1_cand_ee: float | None = None
    stage1_ee_delta: float | None = None
    stage1_cand_contact: float | None = None
    stage1_cand_viol: float | None = None

    if s1_cand is None or int(s1_cand.get("sample_count", 0) or 0) <= 0:
        if strict_fidelity:
            reasons.append("missing Stage 1 real-video fidelity evaluation under strict_fidelity mode")
    else:
        cand_count = int(s1_cand.get("sample_count", 0) or 0)
        stage1_cand_ee = float(s1_cand.get("mean_ee_pos_rmse", 0.0))
        stage1_cand_contact = float(s1_cand.get("mean_contact_event_time_error_ms", 0.0))
        stage1_cand_viol = float(s1_cand.get("mean_constraint_violation_rate", 0.0))

        if stage1_cand_viol > max_constraint_violation_rate + 1e-12:
            reasons.append(
                f"Stage 1 constraint violation rate {stage1_cand_viol:.4f} exceeds ceiling {max_constraint_violation_rate:.4f}"
            )
        if stage1_cand_ee > max_ee_pos_rmse + 1e-12:
            reasons.append(
                f"Stage 1 EE trajectory RMSE {stage1_cand_ee:.4f} exceeds ceiling {max_ee_pos_rmse:.4f}; "
                "real-video motion fidelity too low (consider adding/improving language intent cues or trajectory alignment)"
            )
        if stage1_cand_contact > max_contact_time_error_ms + 1e-12:
            reasons.append(
                f"Stage 1 contact event time error {stage1_cand_contact:.2f}ms exceeds ceiling {max_contact_time_error_ms:.2f}ms"
            )

        if s1_base is not None and int(s1_base.get("sample_count", 0) or 0) > 0:
            base_count = int(s1_base.get("sample_count", 0) or 0)
            if base_count >= max(1, int(0.5 * cand_count)):
                base_ee = float(s1_base.get("mean_ee_pos_rmse", 0.0))
                stage1_ee_delta = stage1_cand_ee - base_ee
                if stage1_ee_delta > max_ee_rmse_regression + 1e-12:
                    reasons.append(
                        f"Stage 1 EE RMSE regressed by {stage1_ee_delta:+.4f} (> +{max_ee_rmse_regression:.4f} limit)"
                    )
                base_contact = float(s1_base.get("mean_contact_event_time_error_ms", 0.0))
                contact_delta = stage1_cand_contact - base_contact
                if contact_delta > max_contact_err_regression_ms + 1e-12:
                    reasons.append(
                        f"Stage 1 contact error regressed by {contact_delta:+.2f}ms (> +{max_contact_err_regression_ms:.2f}ms limit)"
                    )

    # 4. Anti-simplification check.
    scene_fid = candidate_summary.get("scene_fidelity")
    if isinstance(scene_fid, dict) and scene_fid.get("mean_non_drawer_objects") is not None:
        if float(scene_fid["mean_non_drawer_objects"]) < 1.0 - 1e-12:
            reasons.append(
                f"scene oversimplification: mean_non_drawer_objects={float(scene_fid['mean_non_drawer_objects']):.2f} (< 1.0)"
            )

    improved_rate = hidden_delta >= 0.05 - 1e-12
    improved_cost = cost_reduction >= 0.15 - 1e-12
    if not (improved_rate or improved_cost):
        reasons.append(
            f"insufficient improvement: hidden_valid_rate_delta={hidden_delta:+.2%} (< +5.00%) and cost_reduction={cost_reduction:+.2%} (< +15.00%)"
        )

    # 5. Mandatory human audit sign-off gate.
    audit_status: Literal["not_required", "pending_human_audit", "approved", "rejected"] = "not_required"
    if require_human_audit:
        if human_audit_approved is True:
            audit_status = "approved"
        elif human_audit_approved is False:
            audit_status = "rejected"
            reasons.append("human trajectory & intent audit rejected candidate")
        else:
            audit_status = "pending_human_audit"
            reasons.append(
                "pending mandatory >=20% human trajectory & intent audit sign-off "
                "(re-run with --human-audit-approved after reviewing human_audit_checklist.md)"
            )

    decision_str: Literal["PROMOTE", "REJECT"] = "REJECT" if reasons else "PROMOTE"
    audit_samples: list[dict[str, Any]] = []
    if decision_str == "PROMOTE" or require_human_audit:
        audit_samples = _sample_audit_worlds(
            candidate_summary,
            world_bank_dir=world_bank_dir,
            sample_rate=audit_sample_rate,
            seed=audit_seed,
        )

    decision = PromotionDecision(
        decision=decision_str,
        reasons=reasons,
        validator_hash_baseline=base_vhash,
        validator_hash_candidate=cand_vhash,
        hidden_valid_rate_delta=hidden_delta,
        cost_reduction_ratio=cost_reduction,
        regression_rate_delta=reg_delta,
        strict_fidelity=strict_fidelity,
        pass_at_1_delta=pass_at_1_delta,
        uncached_cost_reduction_ratio=uncached_cost_reduction,
        stage1_candidate_ee_rmse=stage1_cand_ee,
        stage1_ee_rmse_delta=stage1_ee_delta,
        stage1_candidate_contact_err_ms=stage1_cand_contact,
        stage1_candidate_violation_rate=stage1_cand_viol,
        audit_status=audit_status,
        audit_sample_count=len(audit_samples),
        audit_samples=audit_samples,
    )

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        json_file = out_path / "promotion_decision.json"
        md_file = out_path / "human_audit_checklist.md"
        decision.decision_json_path = str(json_file)
        decision.checklist_markdown_path = str(md_file)
        if decision_str == "PROMOTE" or require_human_audit:
            md_file.write_text(_render_checklist_markdown(decision), encoding="utf-8")
        json_file.write_text(decision.model_dump_json(indent=2), encoding="utf-8")

    return decision


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate RSI Harness promotion H_t -> H_{t+1}.")
    parser.add_argument("--baseline", required=True, type=Path, help="Baseline H_t summary JSON.")
    parser.add_argument("--candidate", required=True, type=Path, help="Candidate H_{t+1} summary JSON.")
    parser.add_argument("--approved-validator-change", action="store_true")
    parser.add_argument("--world-bank-dir", type=Path, default=Path("world_bank"))
    parser.add_argument("--audit-seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("logs/promotion"))
    parser.add_argument("--strict-fidelity", action="store_true")
    parser.add_argument("--use-uncached-cost", action="store_true")
    parser.add_argument("--min-eval-samples", type=int, default=0)
    parser.add_argument("--max-ee-rmse", type=float, default=0.95)
    parser.add_argument("--require-human-audit", action="store_true")
    parser.add_argument("--human-audit-approved", action="store_true")
    args = parser.parse_args()

    base_data = json.loads(args.baseline.read_text(encoding="utf-8"))
    cand_data = json.loads(args.candidate.read_text(encoding="utf-8"))
    decision = evaluate_promotion(
        base_data,
        cand_data,
        approved_validator_change=args.approved_validator_change,
        expected_validator_hash=compute_validator_hash(),
        world_bank_dir=args.world_bank_dir,
        audit_seed=args.audit_seed,
        output_dir=args.output_dir,
        strict_fidelity=args.strict_fidelity,
        use_uncached_cost=args.use_uncached_cost,
        min_eval_samples=args.min_eval_samples,
        max_ee_pos_rmse=args.max_ee_rmse,
        require_human_audit=args.require_human_audit,
        human_audit_approved=True if args.human_audit_approved else None,
    )
    print(decision.model_dump_json(indent=2))
    return 0 if decision.decision == "PROMOTE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
