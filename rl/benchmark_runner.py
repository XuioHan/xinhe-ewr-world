"""Stage 2 multi-seed held-out benchmark runner with bootstrap CI & preregistered verdict."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.preregistration import (
    DEFAULT_PREREG_PATH,
    PreregistrationConfig,
    Stage2PrimaryMetric,
    load_preregistration,
)
from rl.heldout_env import HeldoutReferenceEnv
from rl.interfaces import Stage2TrainingProtocol, assert_protocols_compatible
from rl.robomimic_bridge import (
    OfflineHeuristicPlaceholderPolicy,
    collect_world_trajectories,
    export_trajectories_robomimic,
)
from sim.templates import build_drawer_ewr, build_pick_place_ewr, build_push_ewr


class PolicyEvalReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_id: str
    training_group: str
    task_name: str
    eval_seeds: list[int]
    demo_budget: int
    train_env_steps: int
    per_seed_success: list[int]
    per_seed_steps: list[int]
    success_rate: float
    ci_low_95: float
    ci_high_95: float
    mean_steps: float
    unseen_condition_success_rate: float
    data_efficiency_score: float


class Stage2ComparisonVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    primary_metric: Stage2PrimaryMetric
    improved: bool
    reason: str
    success_gain_a_minus_b: float
    data_reduction_ratio: float | None = None
    group_a: PolicyEvalReport
    group_b: PolicyEvalReport


def bootstrap_confidence_interval(
    values: list[float] | list[int],
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute (mean, ci_low, ci_high) via deterministic bootstrap resampling."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    if arr.size == 1 or float(np.std(arr)) == 0.0:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mean_val, lo, hi


def evaluate_policy_on_heldout(
    env: HeldoutReferenceEnv,
    policy: Any,
    *,
    eval_seeds: list[int],
    demo_budget: int,
    train_env_steps: int,
    bootstrap_resamples: int = 1000,
) -> PolicyEvalReport:
    """Evaluate a policy across disjoint unseen reference seeds."""
    per_success: list[int] = []
    per_steps: list[int] = []
    for seed in eval_seeds:
        obs, _ = env.reset(int(seed))
        if hasattr(policy, "reset"):
            policy.reset()
        done_success = 0
        steps_used = 0
        for step_idx in range(env.contract.max_steps):
            act = policy.act(obs)
            obs, _rew, term, trunc, info = env.step(act)
            steps_used = step_idx + 1
            if info.get("is_success"):
                done_success = 1
                break
            if term or trunc:
                break
        per_success.append(done_success)
        per_steps.append(steps_used)

    mean_sr, ci_lo, ci_hi = bootstrap_confidence_interval(
        per_success, n_resamples=bootstrap_resamples, seed=42
    )
    efficiency = mean_sr / max(1.0, float(demo_budget))
    return PolicyEvalReport(
        policy_id=str(getattr(policy, "policy_id", "policy")),
        training_group=str(getattr(policy, "training_group", "group_a_generated_world")),
        task_name=env.contract.task_name,
        eval_seeds=[int(s) for s in eval_seeds],
        demo_budget=int(demo_budget),
        train_env_steps=int(train_env_steps),
        per_seed_success=per_success,
        per_seed_steps=per_steps,
        success_rate=mean_sr,
        ci_low_95=ci_lo,
        ci_high_95=ci_hi,
        mean_steps=float(np.mean(per_steps)) if per_steps else 0.0,
        unseen_condition_success_rate=mean_sr,
        data_efficiency_score=efficiency,
    )


def compare_stage2_groups(
    group_a: PolicyEvalReport,
    group_b: PolicyEvalReport,
    *,
    prereg: PreregistrationConfig,
    protocol_a: Stage2TrainingProtocol,
    protocol_b: Stage2TrainingProtocol,
    group_a_demos_for_target: int | None = None,
    group_b_demos_for_target: int | None = None,
) -> Stage2ComparisonVerdict:
    """Apply preregistered Stage 2 primary metric verdict after strict protocol check."""
    assert_protocols_compatible(protocol_a, protocol_b)
    metric = prereg.stage2_primary_metric
    gain = float(group_a.success_rate - group_b.success_rate)
    data_reduction: float | None = None

    if metric == "success_gain_at_fixed_budget":
        improved = gain >= prereg.stage2_min_success_gain - 1e-12
        reason = (
            f"success_gain={gain:+.2%} vs threshold={prereg.stage2_min_success_gain:+.2%} "
            f"at fixed demo_budget={protocol_a.demo_budget}"
        )
    else:
        target = prereg.stage2_target_success_rate
        if group_a_demos_for_target is not None and group_b_demos_for_target is not None and group_b_demos_for_target > 0:
            data_reduction = (group_b_demos_for_target - group_a_demos_for_target) / float(group_b_demos_for_target)
            improved = (
                group_a.success_rate >= target - 1e-12
                and data_reduction >= prereg.stage2_min_data_reduction_ratio - 1e-12
            )
            reason = (
                f"data_reduction={data_reduction:+.2%} vs threshold={prereg.stage2_min_data_reduction_ratio:+.2%} "
                f"(target_success={target:.2%}, A={group_a.success_rate:.2%})"
            )
        else:
            improved = False
            reason = (
                f"data_reduction_at_target_success requires group_a_demos_for_target and "
                f"group_b_demos_for_target (target_success={target:.2%})"
            )

    return Stage2ComparisonVerdict(
        primary_metric=metric,
        improved=improved,
        reason=reason,
        success_gain_a_minus_b=gain,
        data_reduction_ratio=data_reduction,
        group_a=group_a,
        group_b=group_b,
    )


def render_stage2_markdown(verdict: Stage2ComparisonVerdict) -> str:
    a = verdict.group_a
    b = verdict.group_b
    lines = [
        f"# Stage 2 Held-Out Reference Evaluation: `{a.task_name}`",
        "",
        f"- **Primary metric (`preregistration.yaml`)**: `{verdict.primary_metric}`",
        f"- **Improved**: `{verdict.improved}` ({verdict.reason})",
        f"- **Eval seeds (unseen)**: `{a.eval_seeds}`",
        "",
        "| Group | Policy | Success Rate | 95% Bootstrap CI | Mean Steps | Demo Budget | Data Efficiency |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: |",
        f"| Group A (generated world) | `{a.policy_id}` | {a.success_rate:.1%} | [{a.ci_low_95:.1%}, {a.ci_high_95:.1%}] | {a.mean_steps:.1f} | {a.demo_budget} | {a.data_efficiency_score:.4f} |",
        f"| Group B (reference world) | `{b.policy_id}` | {b.success_rate:.1%} | [{b.ci_low_95:.1%}, {b.ci_high_95:.1%}] | {b.mean_steps:.1f} | {b.demo_budget} | {b.data_efficiency_score:.4f} |",
    ]
    return "\n".join(lines) + "\n"


def _build_template_ewr(env: HeldoutReferenceEnv):
    tmpl = env.contract.mapped_ewr_template
    if tmpl == "push":
        return build_push_ewr(task_id=f"ref_{env.contract.task_name}", max_steps=env.contract.max_steps)
    if tmpl == "pick_place":
        return build_pick_place_ewr(task_id=f"ref_{env.contract.task_name}", max_steps=env.contract.max_steps)
    return build_drawer_ewr(task_id=f"ref_{env.contract.task_name}", max_steps=env.contract.max_steps)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 2 offline held-out RL skeleton benchmark.")
    parser.add_argument("--task-yaml", type=Path, default=Path("benchmarks/stage2_tasks/push.yaml"))
    parser.add_argument("--preregistration", type=Path, default=DEFAULT_PREREG_PATH)
    parser.add_argument("--export-demos", type=Path, default=Path("harness_runs/stage2_smoke/demos.hdf5"))
    parser.add_argument("--json-out", type=Path, default=Path("harness_runs/stage2_smoke/report.json"))
    parser.add_argument("--md-out", type=Path, default=Path("harness_runs/stage2_smoke/report.md"))
    args = parser.parse_args()

    prereg = load_preregistration(args.preregistration)
    env = HeldoutReferenceEnv.from_yaml(args.task_yaml)
    ref_ewr = _build_template_ewr(env)

    # Export a tiny offline demo batch via robomimic_bridge (lazy h5py -> NPZ/JSONL fallback).
    expert_for_export = OfflineHeuristicPlaceholderPolicy(ref_ewr, policy_id="demo_collector", noise_std=0.0)
    demos = collect_world_trajectories(ref_ewr, expert_for_export, seeds=env.contract.train_seeds[:2], max_steps=40)
    export_info = export_trajectories_robomimic(demos, args.export_demos, env_meta={"task": env.contract.task_name})

    proto_a = Stage2TrainingProtocol(
        group="group_a_generated_world",
        task_name=env.contract.task_name,
        robot_type=env.contract.robot_type,
        obs_fields=list(env.contract.obs_whitelist),
        action_dim=env.contract.action_dim,
        demo_budget=env.contract.demo_budget,
        train_env_steps=env.contract.train_env_steps,
        train_seeds=list(env.contract.train_seeds),
        eval_seeds=list(env.contract.eval_seeds),
    )
    proto_b = proto_a.model_copy(update={"group": "group_b_reference_world"})

    pol_a = OfflineHeuristicPlaceholderPolicy(
        ref_ewr, policy_id="group_a_placeholder", training_group="group_a_generated_world", noise_std=0.05, seed=1
    )
    pol_b = OfflineHeuristicPlaceholderPolicy(
        ref_ewr, policy_id="group_b_placeholder", training_group="group_b_reference_world", noise_std=0.35, seed=2
    )
    rep_a = evaluate_policy_on_heldout(
        env, pol_a, eval_seeds=env.contract.eval_seeds, demo_budget=env.contract.demo_budget, train_env_steps=env.contract.train_env_steps
    )
    rep_b = evaluate_policy_on_heldout(
        env, pol_b, eval_seeds=env.contract.eval_seeds, demo_budget=env.contract.demo_budget, train_env_steps=env.contract.train_env_steps
    )
    verdict = compare_stage2_groups(rep_a, rep_b, prereg=prereg, protocol_a=proto_a, protocol_b=proto_b)

    md = render_stage2_markdown(verdict)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps({"verdict": verdict.model_dump(mode="json"), "export": export_info}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    args.md_out.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
