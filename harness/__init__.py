"""Harness v0 orchestration: subprocess sandbox, playbook, world bank, and CLI."""

from __future__ import annotations

from typing import Any

from harness.playbook import PlaybookEntry, PlaybookStore
from harness.sandbox import run_validation_sandbox
from harness.world_bank import WorldBank

__all__ = [
    "HarnessResult",
    "PlaybookEntry",
    "PlaybookStore",
    "TaskRunResult",
    "WorldBank",
    "run_harness",
    "run_validation_sandbox",
]


def __getattr__(name: str) -> Any:
    if name in {"HarnessResult", "TaskRunResult", "run_harness"}:
        from harness import run as _run

        return getattr(_run, name)
    raise AttributeError(f"module 'harness' has no attribute {name!r}")
