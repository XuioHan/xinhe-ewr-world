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
    audit_sample_count: int = 0
    audit_samples: list[dict[str, Any]] = Field(default_factory=list)
    checklist_markdown_path: str | None = None
    decision_json_path: str | None = None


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
        f"- **Hidden Valid Rate Delta**: `{decision.hidden_valid_rate_delta:+.2%}`",
        f"- **Cost Reduction Ratio**: `{decision.cost_reduction_ratio:+.2%}`",
        f"- **Regression Rate Delta**: `{decision.regression_rate_delta:+.2%}`",
        f"- **Sampled Worlds (>= 20%)**: `{decision.audit_sample_count}`",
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

    base_cost = float(
        baseline_summary.get(
            "cost_per_valid_world", baseline_summary.get("total_cost_usd", 0.0)
        )
    )
    cand_cost = float(
        candidate_summary.get(
            "cost_per_valid_world", candidate_summary.get("total_cost_usd", 0.0)
        )
    )
    cost_reduction = ((base_cost - cand_cost) / base_cost) if base_cost > 0.0 else 0.0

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

    improved_rate = hidden_delta >= 0.05 - 1e-12
    improved_cost = cost_reduction >= 0.15 - 1e-12
    if not (improved_rate or improved_cost):
        reasons.append(
            f"insufficient improvement: hidden_valid_rate_delta={hidden_delta:+.2%} (< +5.00%) and cost_reduction={cost_reduction:+.2%} (< +15.00%)"
        )

    decision_str: Literal["PROMOTE", "REJECT"] = "REJECT" if reasons else "PROMOTE"
    audit_samples: list[dict[str, Any]] = []
    if decision_str == "PROMOTE":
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
        if decision_str == "PROMOTE":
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
    )
    print(decision.model_dump_json(indent=2))
    return 0 if decision.decision == "PROMOTE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
