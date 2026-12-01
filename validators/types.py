"""Structured types for 7-layer validation reports and 7 error categories."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ErrorCategory = Literal[
    "schema",
    "compile",
    "numerical",
    "geometry",
    "dynamics",
    "reward",
    "unsolvable",
]

LAYER_NAMES: tuple[str, ...] = (
    "program",
    "state",
    "geometry",
    "dynamics",
    "replay",
    "reward",
    "solvability",
)


class LayerResult(BaseModel):
    layer: str
    passed: bool
    category: ErrorCategory | None = None
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ValidationReport(BaseModel):
    passed: bool
    failed_layer: str | None = None
    error_category: ErrorCategory | None = None
    layers: list[LayerResult] = Field(default_factory=list)
    repair_hints: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)

    def summary_text(self) -> str:
        if self.passed:
            return "PASSED all 7 validation layers."
        failed = next((l for l in self.layers if not l.passed), None)
        msg = failed.message if failed else "Validation failed"
        hints = "; ".join(self.repair_hints)
        return (
            f"FAILED at layer='{self.failed_layer}' category='{self.error_category}': "
            f"{msg}. Repair hints: {hints}"
        )
