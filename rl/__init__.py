"""Stage 2 RL policy training, robomimic bridge, and held-out reference evaluation skeleton."""

from __future__ import annotations

from typing import Any

from rl.heldout_env import HeldoutReferenceEnv
from rl.interfaces import (
    PolicyProtocol,
    Stage2TrainingProtocol,
    assert_protocols_compatible,
    flatten_obs,
)
from rl.robomimic_bridge import (
    OfflineHeuristicPlaceholderPolicy,
    OfflineLinearBCPolicy,
    collect_world_trajectories,
    export_trajectories_robomimic,
    load_exported_trajectories,
)
from rl.trainers import (
    DemoBudgetSweepResult,
    OfflineMLPBehaviorCloningPolicy,
    load_robomimic_hdf5_demos,
    run_demo_budget_sweep,
)

__all__ = [
    "DemoBudgetSweepResult",
    "HeldoutReferenceEnv",
    "OfflineHeuristicPlaceholderPolicy",
    "OfflineLinearBCPolicy",
    "OfflineMLPBehaviorCloningPolicy",
    "PolicyEvalReport",
    "PolicyProtocol",
    "Stage2ComparisonVerdict",
    "Stage2TrainingProtocol",
    "assert_protocols_compatible",
    "bootstrap_confidence_interval",
    "collect_world_trajectories",
    "compare_stage2_groups",
    "evaluate_policy_on_heldout",
    "export_trajectories_robomimic",
    "flatten_obs",
    "load_exported_trajectories",
    "load_robomimic_hdf5_demos",
    "render_stage2_markdown",
    "run_demo_budget_sweep",
]

_LAZY_RUNNER_EXPORTS = {
    "PolicyEvalReport",
    "Stage2ComparisonVerdict",
    "bootstrap_confidence_interval",
    "compare_stage2_groups",
    "evaluate_policy_on_heldout",
    "render_stage2_markdown",
}


def __getattr__(name: str) -> Any:
    """Lazy-load benchmark_runner symbols so `python -m rl.benchmark_runner` emits zero runpy warning."""
    if name in _LAZY_RUNNER_EXPORTS:
        from rl import benchmark_runner as _br

        return getattr(_br, name)
    raise AttributeError(f"module 'rl' has no attribute {name!r}")
