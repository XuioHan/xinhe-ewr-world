"""Subprocess-isolated sandbox for compiling and validating EWR worlds with timeout."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from validators.diagnoser import build_repair_hints
from validators.types import LayerResult, ValidationReport

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_validation_sandbox(
    ewr_json_text: str,
    *,
    project_root: Path | None = None,
    timeout_sec: float = 45.0,
    replay_seeds: int = 5,
    replay_steps: int = 50,
) -> ValidationReport:
    """Validate an EWR JSON string inside an isolated subprocess with hard timeout."""
    root = Path(project_root) if project_root is not None else DEFAULT_PROJECT_ROOT

    with tempfile.TemporaryDirectory(prefix="ewr_sandbox_") as tmp_dir:
        ewr_path = Path(tmp_dir) / "candidate_ewr.json"
        ewr_path.write_text(ewr_json_text, encoding="utf-8")

        cmd = [
            sys.executable,
            "-m",
            "validators.cli",
            "--ewr-path",
            str(ewr_path),
            "--replay-seeds",
            str(replay_seeds),
            "--replay-steps",
            str(replay_steps),
        ]

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            msg = f"Validation sandbox timed out after {timeout_sec:.1f}s."
            return ValidationReport(
                passed=False,
                failed_layer="program",
                error_category="compile",
                layers=[
                    LayerResult(
                        layer="program",
                        passed=False,
                        category="compile",
                        message=msg,
                    )
                ],
                repair_hints=build_repair_hints("compile", msg),
            )

        stdout = proc.stdout.strip()
        if stdout:
            try:
                return ValidationReport.model_validate_json(stdout.splitlines()[-1])
            except Exception as exc:
                msg = f"Failed to parse validator output (rc={proc.returncode}): {exc}; stderr={proc.stderr.strip()}"
                return ValidationReport(
                    passed=False,
                    failed_layer="program",
                    error_category="compile",
                    layers=[
                        LayerResult(
                            layer="program",
                            passed=False,
                            category="compile",
                            message=msg,
                        )
                    ],
                    repair_hints=build_repair_hints("compile", msg),
                )

        msg = f"Validator subprocess produced no output (rc={proc.returncode}): {proc.stderr.strip()}"
        return ValidationReport(
            passed=False,
            failed_layer="program",
            error_category="compile",
            layers=[
                LayerResult(
                    layer="program",
                    passed=False,
                    category="compile",
                    message=msg,
                )
            ],
            repair_hints=build_repair_hints("compile", msg),
        )
