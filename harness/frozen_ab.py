"""Frozen iso-budget Harness A/B evaluator with SHA-256 anti-tamper enforcement."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from adapters.base import AdapterResponse, BudgetExceededError, ModelProviderAdapter
from benchmarks.dataset_schema import (
    DatasetSplitManifest,
    VideoBenchmarkSample,
    resolve_sample_path,
)
from benchmarks.preregistration import PreregistrationConfig
from benchmarks.video_tasks import video_task_from_benchmark_sample
from evaluation.stage1_eval import (
    ComparisonReport,
    build_comparison_report,
    evaluate_batch,
    render_comparison_markdown,
)
from ewr.serialization import ewr_from_json
from harness.playbook import PlaybookRetrievalMode
from harness.promote import compute_validator_hash
from harness.video_pipeline import run_video_harness
from sim.execution_modes import DualEngineExecutor, ExecutionCondition, UnifiedRolloutRecord


class IsoBudgetAdapterWrapper(ModelProviderAdapter):
    """Wraps any ModelProviderAdapter to enforce identical call, token, and USD caps."""

    def __init__(
        self,
        inner: ModelProviderAdapter,
        *,
        max_calls: int = 20,
        max_total_tokens: int = 50_000,
        max_cost_usd: float = 1.0,
    ) -> None:
        super().__init__(max_cost_usd=max_cost_usd)
        self.inner = inner
        self.max_calls = int(max_calls)
        self.max_total_tokens = int(max_total_tokens)
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def usage_summary(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "max_calls": self.max_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "max_total_tokens": self.max_total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "max_cost_usd": self.max_cost_usd,
        }

    def generate(
        self,
        role: str,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any] | None,
        max_tokens: int,
        budget_cap: float,
        *,
        seed: int = 0,
    ) -> AdapterResponse:
        if self.calls >= self.max_calls:
            raise BudgetExceededError(
                f"Call budget reached: calls={self.calls} >= max_calls={self.max_calls}"
            )
        if self.total_tokens >= self.max_total_tokens:
            raise BudgetExceededError(
                f"Token budget reached: tokens={self.total_tokens} >= max_total_tokens={self.max_total_tokens}"
            )
        cap = self.check_budget(budget_cap)
        resp = self.inner.generate(
            role=role,
            messages=messages,
            json_schema=json_schema,
            max_tokens=max_tokens,
            budget_cap=cap,
            seed=seed,
        )
        self.calls += 1
        self.prompt_tokens += int(resp.prompt_tokens)
        self.completion_tokens += int(resp.completion_tokens)
        self.record_cost(resp.cost_usd, budget_cap=cap)
        if self.total_tokens > self.max_total_tokens:
            raise BudgetExceededError(
                f"Token budget exceeded after call: tokens={self.total_tokens} > max_total_tokens={self.max_total_tokens}"
            )
        return resp


class FrozenHarnessSpec(BaseModel):
    """Frozen configuration contract locked by canonical SHA-256."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    adapter_name: str = Field(min_length=1)
    playbook_mode: PlaybookRetrievalMode = "none"
    playbook_path: str | None = None
    video_pipeline: str = "direct-ewr"
    strategy: str = "iterative-repair"
    max_rounds: int = Field(default=3, ge=1, le=5)
    max_calls: int = Field(default=20, ge=1)
    max_total_tokens: int = Field(default=50_000, ge=1)
    max_cost_usd: float = Field(default=1.0, gt=0.0)
    validator_sha256: str = Field(min_length=64, max_length=64)
    spec_sha256: str | None = None


def compute_frozen_spec_sha256(spec: FrozenHarnessSpec) -> str:
    payload = spec.model_dump(mode="json")
    payload.pop("spec_sha256", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def seal_frozen_spec(spec: FrozenHarnessSpec) -> FrozenHarnessSpec:
    return spec.model_copy(update={"spec_sha256": compute_frozen_spec_sha256(spec)})


def verify_frozen_spec(spec: FrozenHarnessSpec) -> None:
    expected = compute_frozen_spec_sha256(spec)
    if not spec.spec_sha256 or spec.spec_sha256 != expected:
        raise ValueError(
            f"FrozenHarnessSpec '{spec.name}' SHA-256 mismatch: "
            f"recorded={spec.spec_sha256} vs computed={expected}"
        )


def _evaluate_world_bank(
    samples: list[VideoBenchmarkSample],
    world_bank_dir: Path,
    prereg: PreregistrationConfig,
    base_dir: Path | None,
) -> dict[str, UnifiedRolloutRecord]:
    rollouts: dict[str, UnifiedRolloutRecord] = {}
    for s in samples:
        ewr_file = world_bank_dir / s.sample_id / "ewr.json"
        if not ewr_file.is_file():
            continue
        ewr = ewr_from_json(ewr_file.read_text(encoding="utf-8"))
        ac_path = resolve_sample_path(s.action_condition_path, base_dir)
        cond = ExecutionCondition(
            mode="physics_engine",
            seed=0,
            fps=prereg.fps,
            action_condition_path=str(ac_path) if ac_path and ac_path.is_file() else None,
            camera_calibration=s.camera_calibration,
            horizon_steps=(s.prefix_frames + s.horizon_frames) if ac_path and ac_path.is_file() else s.horizon_frames,
            contact_force_threshold=prereg.contact_eval.normal_force_threshold,
            penetration_limit_m=prereg.contact_eval.penetration_limit_m,
        )
        rollouts[s.sample_id] = DualEngineExecutor(ewr).run(cond)
    return rollouts


def run_frozen_harness_ab(
    *,
    test_manifest: DatasetSplitManifest,
    prereg: PreregistrationConfig,
    fixed_spec: FrozenHarnessSpec,
    evolved_spec: FrozenHarnessSpec,
    adapter_factory: Any,
    runs_root: Path | str = "harness_runs",
    run_id: str = "frozen_ab",
    expected_validator_sha256: str | None = None,
    base_dir: Path | None = None,
    replay_seeds: int = 2,
) -> dict[str, Any]:
    """Run strictly matched iso-budget A/B evaluation between fixed and evolved harnesses."""
    actual_vhash = compute_validator_hash()
    exp_vhash = expected_validator_sha256 or actual_vhash
    if actual_vhash != exp_vhash:
        raise ValueError(
            f"Validator SHA-256 tamper detected: actual={actual_vhash[:12]} != expected={exp_vhash[:12]}"
        )
    if fixed_spec.validator_sha256 != actual_vhash or evolved_spec.validator_sha256 != actual_vhash:
        raise ValueError("FrozenHarnessSpec validator_sha256 does not match current validators/pipeline.py")

    verify_frozen_spec(fixed_spec)
    verify_frozen_spec(evolved_spec)

    for attr in ("adapter_name", "max_calls", "max_total_tokens", "max_cost_usd"):
        if getattr(fixed_spec, attr) != getattr(evolved_spec, attr):
            raise ValueError(
                f"Iso-budget mismatch on '{attr}': fixed={getattr(fixed_spec, attr)} "
                f"vs evolved={getattr(evolved_spec, attr)}"
            )

    samples = test_manifest.samples
    vtasks = [video_task_from_benchmark_sample(s, base_dir=base_dir) for s in samples]
    root = Path(runs_root)

    group_outputs: dict[str, Any] = {}
    batch_summaries = {}
    for key, spec in (("fixed", fixed_spec), ("evolved", evolved_spec)):
        archive_dir = root / f"{run_id}_{key}"
        wb_dir = archive_dir / "world_bank"
        pb_path = (
            Path(spec.playbook_path)
            if spec.playbook_path
            else (archive_dir / "playbook.json")
        )
        raw_adapter = adapter_factory(vtasks, spec.max_cost_usd)
        iso_adapter = IsoBudgetAdapterWrapper(
            raw_adapter,
            max_calls=spec.max_calls,
            max_total_tokens=spec.max_total_tokens,
            max_cost_usd=spec.max_cost_usd,
        )
        hres = run_video_harness(
            video_tasks=vtasks,
            adapter_name=spec.adapter_name,
            adapter=iso_adapter,
            video_pipeline=spec.video_pipeline,  # type: ignore[arg-type]
            playbook_mode=spec.playbook_mode,
            strategy=spec.strategy,  # type: ignore[arg-type]
            world_bank_dir=wb_dir,
            playbook_path=pb_path,
            max_rounds=spec.max_rounds,
            max_cost_usd=spec.max_cost_usd,
            replay_seeds=replay_seeds,
            verbose=False,
            run_archive_dir=archive_dir,
            candidate_config=spec.model_dump(mode="json"),
        )
        rollouts = _evaluate_world_bank(samples, wb_dir, prereg, base_dir)
        label = "fixed_harness" if key == "fixed" else "evolved_harness"
        batch_summaries[key] = evaluate_batch(samples, rollouts, prereg, label=label, base_dir=base_dir)
        group_outputs[key] = {
            "archive_dir": str(archive_dir),
            "valid_world_rate": hres.valid_world_rate,
            "passed_tasks": hres.passed_tasks,
            "total_tasks": hres.total_tasks,
            "budget_usage": iso_adapter.usage_summary(),
        }

    comp: ComparisonReport = build_comparison_report(
        batch_summaries["fixed"],
        batch_summaries["evolved"],
        comparison_type="harness_ab",
    )
    md = render_comparison_markdown(comp)
    md += (
        "\n## Iso-Budget & Valid-World Summary\n\n"
        "| Group | Valid World Rate | Calls | Tokens | Cost (USD) |\n"
        "| --- | ---: | ---: | ---: | ---: |\n"
        f"| `fixed_harness` | {group_outputs['fixed']['valid_world_rate']:.1%} | "
        f"{group_outputs['fixed']['budget_usage']['calls']}/{fixed_spec.max_calls} | "
        f"{group_outputs['fixed']['budget_usage']['total_tokens']}/{fixed_spec.max_total_tokens} | "
        f"${group_outputs['fixed']['budget_usage']['total_cost_usd']:.4f} |\n"
        f"| `evolved_harness` | {group_outputs['evolved']['valid_world_rate']:.1%} | "
        f"{group_outputs['evolved']['budget_usage']['calls']}/{evolved_spec.max_calls} | "
        f"{group_outputs['evolved']['budget_usage']['total_tokens']}/{evolved_spec.max_total_tokens} | "
        f"${group_outputs['evolved']['budget_usage']['total_cost_usd']:.4f} |\n"
    )
    return {
        "validator_sha256": actual_vhash,
        "fixed": group_outputs["fixed"],
        "evolved": group_outputs["evolved"],
        "comparison": comp.model_dump(mode="json"),
        "markdown": md,
    }
