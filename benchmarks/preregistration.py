"""Preregistration configuration and SHA-256 integrity verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_PREREG_PATH = Path(__file__).resolve().parent / "preregistration.yaml"
Stage2PrimaryMetric = Literal["success_gain_at_fixed_budget", "data_reduction_at_target_success"]


class CameraAlignmentRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["metric_calibrated_preferred", "normalized_2d_fallback"] = (
        "metric_calibrated_preferred"
    )
    require_explicit_calibrated_flag: bool = True
    default_fovy_deg: float = Field(default=45.0, gt=0.0, lt=180.0)
    default_image_size: tuple[int, int] = (320, 240)


class ContactEvalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    normal_force_threshold: float = Field(default=0.05, ge=0.0)
    penetration_limit_m: float = Field(default=0.005, gt=0.0)
    event_time_tolerance_ms: float = Field(default=150.0, gt=0.0)
    min_event_gap_s: float = Field(default=0.10, ge=0.0)


class SplitHashEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    manifest_path: str = Field(min_length=1)
    sha256: str = Field(min_length=64, max_length=64)
    sample_count: int = Field(ge=0)
    group_count: int = Field(ge=0)


class PreregistrationConfig(BaseModel):
    """Frozen experimental preregistration contract locked by SHA-256."""

    model_config = ConfigDict(extra="forbid")

    version: int = 1
    fps: float = Field(default=10.0, gt=0.0)
    t0_frame: int = Field(default=0, ge=0)
    prefix_frames: int = Field(default=6, ge=2, le=18000)
    horizon_frames: int = Field(default=10, ge=1, le=18000)
    camera_alignment: CameraAlignmentRule = Field(default_factory=CameraAlignmentRule)
    contact_eval: ContactEvalConfig = Field(default_factory=ContactEvalConfig)
    stage2_primary_metric: Stage2PrimaryMetric = "success_gain_at_fixed_budget"
    stage2_min_success_gain: float = Field(default=0.05, ge=0.0, le=1.0)
    stage2_target_success_rate: float = Field(default=0.75, gt=0.0, le=1.0)
    stage2_min_data_reduction_ratio: float = Field(default=0.20, ge=0.0, le=1.0)
    locked_splits: dict[str, SplitHashEntry] = Field(default_factory=dict)
    config_sha256: str | None = None


def compute_file_sha256(path: Path | str) -> str:
    """Compute hex SHA-256 digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compute_preregistration_digest(config: PreregistrationConfig) -> str:
    """Compute canonical SHA-256 digest of a PreregistrationConfig excluding config_sha256."""
    payload: dict[str, Any] = config.model_dump(mode="json")
    payload.pop("config_sha256", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def with_updated_digest(config: PreregistrationConfig) -> PreregistrationConfig:
    """Return a copy of config with config_sha256 recomputed."""
    return config.model_copy(update={"config_sha256": compute_preregistration_digest(config)})


def load_preregistration(path: Path | str = DEFAULT_PREREG_PATH) -> PreregistrationConfig:
    """Load and validate a preregistration YAML file."""
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return PreregistrationConfig.model_validate(raw)


def save_preregistration(
    config: PreregistrationConfig,
    path: Path | str = DEFAULT_PREREG_PATH,
    *,
    recompute_digest: bool = True,
) -> PreregistrationConfig:
    """Persist preregistration YAML with canonical SHA-256 digest."""
    final = with_updated_digest(config) if recompute_digest else config
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        yaml.safe_dump(final.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return final


def verify_preregistration(
    path: Path | str = DEFAULT_PREREG_PATH,
    *,
    base_dir: Path | None = None,
) -> tuple[bool, list[str]]:
    """Verify preregistration config_sha256 and every locked split manifest SHA-256."""
    errors: list[str] = []
    p = Path(path)
    if not p.is_file():
        return False, [f"preregistration file not found: {p}"]
    try:
        cfg = load_preregistration(p)
    except Exception as exc:
        return False, [f"failed to parse preregistration YAML: {exc}"]

    expected_digest = compute_preregistration_digest(cfg)
    if not cfg.config_sha256:
        errors.append("missing config_sha256 in preregistration.yaml")
    elif cfg.config_sha256 != expected_digest:
        errors.append(
            f"preregistration config_sha256 mismatch: recorded={cfg.config_sha256[:12]} "
            f"vs computed={expected_digest[:12]}"
        )

    root = Path(base_dir) if base_dir is not None else p.resolve().parent.parent
    for name, entry in cfg.locked_splits.items():
        mpath = Path(entry.manifest_path)
        if not mpath.is_absolute():
            mpath = root / mpath
        if not mpath.is_file():
            errors.append(f"locked split '{name}' manifest missing: {mpath}")
            continue
        actual_sha = compute_file_sha256(mpath)
        if actual_sha != entry.sha256:
            errors.append(
                f"locked split '{name}' SHA-256 mismatch: recorded={entry.sha256[:12]} "
                f"vs actual={actual_sha[:12]} ({entry.manifest_path})"
            )

    return len(errors) == 0, errors


def build_default_preregistration() -> PreregistrationConfig:
    return with_updated_digest(PreregistrationConfig())
