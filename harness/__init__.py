"""Harness v0 orchestration: subprocess sandbox, playbook, world bank, and CLI."""

from __future__ import annotations

from typing import Any

from harness.free_code_baseline import check_free_code_ast, validate_free_code_in_sandbox
from harness.playbook import PlaybookEntry, PlaybookStore, extract_repair_rule
from harness.promote import PromotionDecision, compute_validator_hash, evaluate_promotion
from harness.sandbox import run_validation_sandbox
from harness.world_bank import WorldBank

__all__ = [
    "HarnessResult",
    "PlaybookEntry",
    "PlaybookStore",
    "PromotionDecision",
    "TaskRunResult",
    "WorldBank",
    "check_free_code_ast",
    "compute_validator_hash",
    "evaluate_promotion",
    "extract_repair_rule",
    "run_harness",
    "run_validation_sandbox",
    "run_video_harness",
    "validate_free_code_in_sandbox",
]


def __getattr__(name: str) -> Any:
    if name in {"HarnessResult", "TaskRunResult", "run_harness"}:
        from harness import run as _run

        return getattr(_run, name)
    if name == "run_video_harness":
        from harness import video_pipeline as _vp

        return getattr(_vp, name)
    raise AttributeError(f"module 'harness' has no attribute {name!r}")
