"""Harness v0 orchestration: subprocess sandbox, playbook, world bank, and CLI."""

from __future__ import annotations

from typing import Any

from harness.free_code_baseline import check_free_code_ast, validate_free_code_in_sandbox
from harness.frozen_ab import (
    FrozenHarnessSpec,
    IsoBudgetAdapterWrapper,
    compute_frozen_spec_sha256,
    run_frozen_harness_ab,
    seal_frozen_spec,
    verify_frozen_spec,
)
from harness.meta_proposer import (
    ArchivedRunRanking,
    MetaProposalBrief,
    aggregate_harness_runs,
    render_meta_brief_markdown,
)
from harness.playbook import (
    HarnessRunArchive,
    PlaybookEntry,
    PlaybookStore,
    TaskSkillDocument,
    extract_repair_rule,
    list_run_archives,
    load_run_archive,
)
from harness.promote import PromotionDecision, compute_validator_hash, evaluate_promotion
from harness.sandbox import run_validation_sandbox
from harness.world_bank import WorldBank

__all__ = [
    "ArchivedRunRanking",
    "FrozenHarnessSpec",
    "HarnessResult",
    "HarnessRunArchive",
    "IsoBudgetAdapterWrapper",
    "MetaProposalBrief",
    "PlaybookEntry",
    "PlaybookStore",
    "PromotionDecision",
    "TaskRunResult",
    "TaskSkillDocument",
    "WorldBank",
    "aggregate_harness_runs",
    "check_free_code_ast",
    "compute_frozen_spec_sha256",
    "compute_validator_hash",
    "evaluate_promotion",
    "extract_repair_rule",
    "list_run_archives",
    "load_run_archive",
    "render_meta_brief_markdown",
    "run_frozen_harness_ab",
    "run_harness",
    "run_validation_sandbox",
    "run_video_harness",
    "seal_frozen_spec",
    "validate_free_code_in_sandbox",
    "verify_frozen_spec",
]


def __getattr__(name: str) -> Any:
    if name in {"HarnessResult", "TaskRunResult", "run_harness"}:
        from harness import run as _run

        return getattr(_run, name)
    if name == "run_video_harness":
        from harness import video_pipeline as _vp

        return getattr(_vp, name)
    raise AttributeError(f"module 'harness' has no attribute {name!r}")
