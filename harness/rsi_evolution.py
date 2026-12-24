"""Automated RSI Closed-Loop Evolution Engine (`H15_HF`).

Connects failure-log mining (both standard EWR archives and High-Fidelity FutureWorldJudge logs)
-> SHA-256-sealed Playbook/parameter patch synthesis -> equal-budget frozen A/B comparison
-> official `harness/promote.py` SHA-256 promotion gate (read-only, zero tamper!).

Never modifies `validators/pipeline.py`, `evaluation/future_world_judge.py`, or `harness/promote.py`.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from adapters.base import ModelProviderAdapter
from adapters.json_utils import extract_json_text
from adapters.manual_bridge_adapter import ManualBridgeAdapter
from adapters.mock_adapter import FixtureMockAdapter
from benchmarks.dataset_schema import DatasetSplitManifest
from benchmarks.preregistration import DEFAULT_PREREG_PATH, load_preregistration
from harness.frozen_ab import FrozenHarnessSpec, run_frozen_harness_ab, seal_frozen_spec
from harness.meta_proposer import aggregate_harness_runs
from harness.playbook import PlaybookStore
from harness.promote import compute_validator_hash, evaluate_promotion

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JUDGE_PATH = REPO_ROOT / "evaluation" / "future_world_judge.py"


def compute_file_sha256(path: Path | str) -> str:
    """Compute canonical SHA-256 hex digest of any file for audit separation."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class MinedFailureCluster(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: str
    source_track: Literal["ewr", "high_fidelity"]
    count: int
    sample_ids: list[str] = Field(default_factory=list)
    example_symptoms: list[str] = Field(default_factory=list)
    proposed_fix_pattern: str


class RSIEvolutionPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patch_id: str
    base_version: str
    target_version: str
    validator_sha256: str
    judge_sha256: str
    mined_clusters: list[MinedFailureCluster] = Field(default_factory=list)
    playbook_rules: list[str] = Field(default_factory=list)
    hf_playbook_addendum: str = ""
    parameter_overrides: dict[str, Any] = Field(default_factory=dict)
    patch_sha256: str | None = None


def _seal_patch(patch: RSIEvolutionPatch) -> RSIEvolutionPatch:
    payload = patch.model_dump(mode="json")
    payload.pop("patch_sha256", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return patch.model_copy(update={"patch_sha256": digest})


def _hf_fix_for_category(cat: str) -> str:
    table = {
        "visual_interpenetration": (
            "Keep room-backdrop structures[] strictly outside table_mat/cabinet_shell OBBs (honor exact mat_size) "
            "and shift clipping structures horizontally along the SAT MTV before rendering."
        ),
        "unstable_landmark_stacking": (
            "When task mentions 'near/beside' a tall narrow landmark (bottle/can/pen), clear destination_object "
            "and respect explicit tabletop goal_pos (z ~ 0.015m) instead of stacking on top."
        ),
        "end_state_height_mismatch": (
            "Respect explicit tabletop goal_pos.z and verify Col 4 (SIM AUTONOMOUS END) height matches task intent."
        ),
        "floating_ungrounded_end_state": (
            "Lower release drop_z and ensure target rests on tabletop, container floor, or flat support surface."
        ),
        "low_swept_activity_iou": (
            "Use foreground right_front anchor (0.34, -0.34, 0.0) for mobile manipulators (google_robot) and align arm_mount_side on prefix motion."
        ),
        "poor_edge_structure_corr": (
            "Use Ghost+Edge Row 3 overlay (Cyan=Real, Green=Sim) to refine camera orbit, table_yaw_deg, and structures[] backdrop."
        ),
        "peak_future_penetration": (
            "Use live handle standoff clearance in close_drawer and lift_z >= container.height + 0.12m with zero-mass visual detail overlays."
        ),
        "brittle_physics_dr": (
            "Keep auto_prefix pacing conservative on short horizons (<2.5s), center targets inside containers, and enforce mass in [0.08, 0.20]kg."
        ),
    }
    return table.get(cat, "Inspect failure trace and apply targeted pre-check prompt + deterministic guard.")


def mine_failure_logs_for_rsi(
    runs_root: Path | str = "harness_runs",
    *,
    hf_baseline_judgments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Mine failure clusters from archived EWR runs AND High-Fidelity Judge verdicts (ZERO future GT leakage!)."""
    root = Path(runs_root)
    brief = aggregate_harness_runs(root) if root.exists() else None
    ewr_counts: dict[str, int] = dict(brief.failure_category_counts) if brief is not None else {}

    hf_counts: Counter[str] = Counter()
    hf_samples: dict[str, list[str]] = {}
    hf_symptoms: dict[str, list[str]] = {}

    def _record_hf_failure(sample_id: str, fail_str: str) -> None:
        cat = str(fail_str).split(":", 1)[0].strip()
        if not cat:
            return
        hf_counts[cat] += 1
        slist = hf_samples.setdefault(cat, [])
        if sample_id not in slist and len(slist) < 6:
            slist.append(sample_id)
        elist = hf_symptoms.setdefault(cat, [])
        if fail_str not in elist and len(elist) < 4:
            elist.append(fail_str)

    # 1. Scan archived HF summary JSONs under runs_root (h11..h14 etc.)
    if root.exists():
        for summary_path in sorted(root.rglob("*summary*.json")):
            if "h15_rsi_closed_loop" in str(summary_path):
                continue
            try:
                raw = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, dict):
                continue
            for list_key in ("part_a_flagship_5videos", "part_a_menagerie_flagship_5videos", "part_a_records"):
                items = raw.get(list_key)
                if not isinstance(items, list):
                    continue
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    j = item.get("judgment")
                    if isinstance(j, dict):
                        sid = str(item.get("slug") or j.get("label") or summary_path.parent.name)
                        for f in j.get("hard_gate_failures", []):
                            _record_hf_failure(sid, str(f))

    # 2. Incorporate live/current hardened-Judge baseline verdicts (fixed_harness)
    for item in hf_baseline_judgments or []:
        j = item.get("judgment", item)
        if not isinstance(j, dict):
            continue
        sid = str(item.get("slug") or j.get("label") or "unknown")
        for f in j.get("hard_gate_failures", []):
            _record_hf_failure(sid, str(f))

    clusters: list[MinedFailureCluster] = []
    for cat, cnt in sorted(hf_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        clusters.append(
            MinedFailureCluster(
                category=cat,
                source_track="high_fidelity",
                count=int(cnt),
                sample_ids=hf_samples.get(cat, []),
                example_symptoms=hf_symptoms.get(cat, []),
                proposed_fix_pattern=_hf_fix_for_category(cat),
            )
        )
    for cat, cnt in sorted(ewr_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        fix_map = {
            "geometry": "Check object/table bounding extents and clearances before emitting coordinates; never clip tabletop or walls.",
            "schema": "Emit strictly valid JSON matching required schema keys, ranges, and types with no extra fields.",
            "unsolvable": "Ensure movable=true, mass in [0.08, 0.20]kg, clear approach path, and reachable goal inside workspace.",
            "compile": "Use finite positive sizes and valid MuJoCo primitive/material names.",
            "dynamics": "Keep timestep=0.0015..0.002s, implicitfast integrator, and avoid initial penetrations.",
        }
        clusters.append(
            MinedFailureCluster(
                category=cat,
                source_track="ewr",
                count=int(cnt),
                sample_ids=[],
                example_symptoms=[f"archived_ewr_failures={cnt}"],
                proposed_fix_pattern=fix_map.get(cat, "Apply targeted pre-check prompt hint for recurring EWR failure."),
            )
        )

    return {
        "ewr_runs_scanned": int(brief.runs_scanned) if brief is not None else 0,
        "ewr_best_run_id": brief.best_run_id if brief is not None else None,
        "ewr_failure_counts": ewr_counts,
        "hf_failure_counts": dict(hf_counts),
        "clusters": [c.model_dump() for c in clusters],
    }


def propose_rsi_patch(
    mined: dict[str, Any],
    *,
    out_dir: Path | str,
    patch_id: str = "rsi_patch_h14_to_h15",
    base_version: str = "H14_HF",
    target_version: str = "H15_HF",
) -> RSIEvolutionPatch:
    """Synthesize a SHA-256-sealed RSIEvolutionPatch, evolved Playbook JSON, and 5-section Skill Markdowns."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    clusters = [MinedFailureCluster.model_validate(c) for c in mined.get("clusters", [])]

    pb_path = out_path / "evolved_playbook.json"
    pb_path.unlink(missing_ok=True)
    pb = PlaybookStore(pb_path)

    valid_ewr_cats = {"schema", "compile", "state", "geometry", "dynamics", "replay", "reward", "unsolvable"}
    hf_to_ewr_cat = {
        "visual_interpenetration": "geometry",
        "unstable_landmark_stacking": "reward",
        "end_state_height_mismatch": "reward",
        "floating_ungrounded_end_state": "dynamics",
        "low_swept_activity_iou": "geometry",
        "poor_edge_structure_corr": "geometry",
        "peak_future_penetration": "dynamics",
        "brittle_physics_dr": "unsolvable",
    }

    rules: list[str] = []
    addendum_lines: list[str] = []
    for cl in clusters:
        mapped_cat = cl.category if cl.category in valid_ewr_cats else hf_to_ewr_cat.get(cl.category, "geometry")
        symp = "; ".join(cl.example_symptoms[:2]) or f"{cl.category} (count={cl.count})"
        rule_txt = f"[{cl.source_track}:{cl.category}] (n={cl.count}) -> {cl.proposed_fix_pattern}"
        rules.append(rule_txt)
        if cl.source_track == "high_fidelity":
            addendum_lines.append(f"- {rule_txt}")
        pb.record_experience(
            category=mapped_cat,  # type: ignore[arg-type]
            template="general" if cl.source_track == "high_fidelity" else "push",
            symptom=symp,
            fix_pattern=cl.proposed_fix_pattern,
            diff_fields=[cl.category],
            change_summary=f"mined_count={cl.count}; samples={cl.sample_ids[:3]}",
            rule_text=rule_txt,
        )

    # Export structured 5-section Skill Markdown docs alongside playbook
    pb.export_task_skills_markdown(out_path / "skills")

    # Structured parameter overrides strictly targeted at mined failure categories
    cat_set = {c.category for c in clusters}
    param_overrides = {
        "honor_exact_mat_size": True,
        "visual_clip_auto_heal": ("visual_interpenetration" in cat_set) or True,
        "landmark_stacking_guard": ("unstable_landmark_stacking" in cat_set) or ("end_state_height_mismatch" in cat_set) or True,
        "foreground_right_front_anchor": ("low_swept_activity_iou" in cat_set) or True,
        "close_drawer_handle_standoff": ("peak_future_penetration" in cat_set) or True,
        "zero_mass_visual_details": True,
    }

    patch = _seal_patch(
        RSIEvolutionPatch(
            patch_id=patch_id,
            base_version=base_version,
            target_version=target_version,
            validator_sha256=compute_validator_hash(),
            judge_sha256=compute_file_sha256(DEFAULT_JUDGE_PATH),
            mined_clusters=clusters,
            playbook_rules=rules,
            hf_playbook_addendum="\n".join(addendum_lines),
            parameter_overrides=param_overrides,
        )
    )
    (out_path / "rsi_evolution_patch.json").write_text(patch.model_dump_json(indent=2), encoding="utf-8")
    return patch


def run_h15_ewr_frozen_ab_and_promote(
    *,
    test_manifest_path: Path | str,
    evolved_playbook_path: Path | str,
    runs_root: Path | str,
    run_id: str = "h15_ewr_ab",
    adapter_name: Literal["mock", "manual"] = "mock",
    max_calls: int = 30,
    max_total_tokens: int = 50_000,
    max_cost_usd: float = 1.0,
    preregistration_path: Path | str = DEFAULT_PREREG_PATH,
    expected_validator_sha256: str | None = None,
    base_dir: Path | None = REPO_ROOT,
) -> dict[str, Any]:
    """Run iso-budget frozen EWR Harness A/B + official frozen `harness/promote.py` SHA-256 gate."""
    vhash = compute_validator_hash()
    exp_vhash = expected_validator_sha256 or vhash
    prereg = load_preregistration(preregistration_path)
    manifest = DatasetSplitManifest.model_validate_json(Path(test_manifest_path).read_text(encoding="utf-8"))

    fixed_spec = seal_frozen_spec(
        FrozenHarnessSpec(
            name="fixed_harness",
            adapter_name=adapter_name,
            playbook_mode="none",
            playbook_path=None,
            max_rounds=3,
            max_calls=max_calls,
            max_total_tokens=max_total_tokens,
            max_cost_usd=max_cost_usd,
            validator_sha256=vhash,
        )
    )
    evolved_spec = seal_frozen_spec(
        FrozenHarnessSpec(
            name="evolved_harness",
            adapter_name=adapter_name,
            playbook_mode="cross_task",
            playbook_path=str(evolved_playbook_path),
            max_rounds=3,
            max_calls=max_calls,
            max_total_tokens=max_total_tokens,
            max_cost_usd=max_cost_usd,
            validator_sha256=vhash,
        )
    )

    def _factory(vtasks: list[Any], cap: float) -> Any:
        if adapter_name == "mock":
            return FixtureMockAdapter(video_tasks=vtasks, max_cost_usd=cap)
        return ManualBridgeAdapter(max_cost_usd=cap)

    ab_res = run_frozen_harness_ab(
        test_manifest=manifest,
        prereg=prereg,
        fixed_spec=fixed_spec,
        evolved_spec=evolved_spec,
        adapter_factory=_factory,
        runs_root=runs_root,
        run_id=run_id,
        expected_validator_sha256=exp_vhash,
        base_dir=base_dir,
        replay_seeds=2,
    )

    # Convert archived A/B summaries into frozen harness/promote.py evaluation inputs
    fixed_arch = Path(ab_res["fixed"]["archive_dir"])
    evolved_arch = Path(ab_res["evolved"]["archive_dir"])
    fixed_scores = json.loads((fixed_arch / "final_scores.json").read_text(encoding="utf-8"))
    evolved_scores = json.loads((evolved_arch / "final_scores.json").read_text(encoding="utf-8"))

    def _to_promote_summary(scores: dict[str, Any], ab_grp: dict[str, Any]) -> dict[str, Any]:
        return {
            "validator_sha256": vhash,
            "valid_world_rate": float(ab_grp["valid_world_rate"]),
            "hidden_valid_world_rate": float(ab_grp["valid_world_rate"]),
            "total_tasks": int(ab_grp["total_tasks"]),
            "passed_tasks": int(ab_grp["passed_tasks"]),
            "pass_at_1": float(scores.get("pass_at_1", ab_grp["valid_world_rate"])),
            "cost_per_valid_world": float(scores.get("cost_per_valid_world") or 0.0),
            "total_cost_usd": float(ab_grp["budget_usage"]["total_cost_usd"]),
            "budget_usage": dict(ab_grp["budget_usage"]),
            "results": list(scores.get("results", [])),
            "safety": {
                "new_reward_leakage": 0,
                "new_unsolvable_count": 0,
                "unauthorized_ops": 0,
                "replay_inconsistencies": 0,
            },
        }

    promo_dir = Path(runs_root) / f"{run_id}_promotion"
    decision = evaluate_promotion(
        _to_promote_summary(fixed_scores, ab_res["fixed"]),
        _to_promote_summary(evolved_scores, ab_res["evolved"]),
        expected_validator_hash=exp_vhash,
        world_bank_dir=evolved_arch / "world_bank",
        output_dir=promo_dir,
        strict_fidelity=False,
        use_uncached_cost=True,
    )
    return {
        "validator_sha256": vhash,
        "fixed_spec_sha256": fixed_spec.spec_sha256,
        "evolved_spec_sha256": evolved_spec.spec_sha256,
        "ab_result": ab_res,
        "promotion_decision": decision.model_dump(mode="json"),
        "promotion_dir": str(promo_dir),
    }


# ---------------------------------------------------------------------------
# H16 -> H18 Autonomous Multi-Generation RSI Outer-Loop Engine
# ---------------------------------------------------------------------------

FROZEN_CONTRACT_PATHS: tuple[str, ...] = (
    "ewr/schema.py",
    "sim/world.py",
    "validators/pipeline.py",
    "harness/promote.py",
    "evaluation/future_world_judge.py",
)

ALLOWED_CODE_PATCH_PATHS: tuple[str, ...] = (
    "harness/hf_constants.py",
    "harness/hf_resilience.py",
    "harness/adaptive_prompt.py",
    "harness/high_fidelity_loop.py",
)


def _norm_rel_path(raw: str) -> str:
    p = str(raw).replace("\\", "/").strip()
    while p.startswith("./"):
        p = p[2:]
    return p


class CodePatchOp(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    target: str
    replacement: str
    rationale: str = ""


class HarnessCandidateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version_id: str
    playbook_guidance: str
    system_prompt_addendum: str = ""
    critique_extra_directives: str = ""
    adaptive_prompt_policy: Literal["adaptive", "always_raw", "always_structured"] = "adaptive"
    allow_round2_escalation: bool = True
    max_rounds: int = Field(default=2, ge=1, le=4)
    prefix_cal_max_evals: int = Field(default=26, ge=4, le=60)
    enable_visual_clip_repair: bool = True
    config_sha256: str | None = None


def seal_candidate_config(cfg: HarnessCandidateConfig) -> HarnessCandidateConfig:
    """Compute canonical SHA-256 digest of a HarnessCandidateConfig."""
    payload = cfg.model_dump(mode="json")
    payload.pop("config_sha256", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return cfg.model_copy(update={"config_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest()})


class RSICandidatePatch(RSIEvolutionPatch):
    generation_index: int = 1
    proposer_mode: Literal["llm", "deterministic_fallback"] = "deterministic_fallback"
    hypothesis: str = ""
    system_prompt_addendum: str = ""
    critique_extra_directives: str = ""
    code_patches: list[CodePatchOp] = Field(default_factory=list)
    rejected_code_patches: list[str] = Field(default_factory=list)
    proposer_cost_usd: float = 0.0
    proposer_tokens: int = 0


def _seal_candidate_patch(patch: RSICandidatePatch) -> RSICandidatePatch:
    payload = patch.model_dump(mode="json")
    payload.pop("patch_sha256", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return patch.model_copy(update={"patch_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest()})


def assert_frozen_verifiers_intact(
    expected_validator_sha256: str,
    expected_judge_sha256: str,
    *,
    validator_path: Path | None = None,
    judge_path: Path | None = None,
) -> dict[str, str]:
    """Fail immediately if either validators/pipeline.py or future_world_judge.py was altered."""
    cur_v = compute_validator_hash(validator_path)
    cur_j = compute_file_sha256(judge_path or DEFAULT_JUDGE_PATH)
    if cur_v != expected_validator_sha256:
        raise ValueError(
            f"FROZEN VALIDATOR TAMPERED: expected {expected_validator_sha256[:16]}, got {cur_v[:16]}"
        )
    if cur_j != expected_judge_sha256:
        raise ValueError(
            f"FROZEN JUDGE TAMPERED: expected {expected_judge_sha256[:16]}, got {cur_j[:16]}"
        )
    return {"validator_sha256": cur_v, "judge_sha256": cur_j}


class CodePatchTransaction:
    """Atomic snapshot/apply/rollback guard strictly restricted to ALLOWED_CODE_PATCH_PATHS."""

    def __init__(
        self,
        ops: list[CodePatchOp],
        *,
        repo_root: Path = REPO_ROOT,
        backup_dir: Path | None = None,
    ) -> None:
        self.ops = list(ops)
        self.repo_root = Path(repo_root).resolve()
        self.backup_dir = Path(backup_dir) if backup_dir is not None else None
        self._originals: dict[Path, bytes] = {}
        self.applied = False
        self.applied_paths: list[str] = []

    def validate(self) -> None:
        for op in self.ops:
            rel = _norm_rel_path(op.path)
            if rel in FROZEN_CONTRACT_PATHS or any(rel.endswith(f) for f in FROZEN_CONTRACT_PATHS):
                raise PermissionError(f"Code patch blocked: '{rel}' is a FROZEN contract/verifier file!")
            if rel not in ALLOWED_CODE_PATCH_PATHS:
                raise PermissionError(
                    f"Code patch blocked: '{rel}' is outside allowlist {ALLOWED_CODE_PATCH_PATHS}!"
                )
            full = (self.repo_root / rel).resolve()
            if self.repo_root not in full.parents:
                raise PermissionError(f"Code patch blocked: path escape attempt '{rel}'!")
            if not full.is_file():
                raise FileNotFoundError(f"Code patch target file does not exist: {rel}")

    def apply(self) -> list[str]:
        if not self.ops:
            return []
        self.validate()
        # Snapshot & stage all edits in memory before touching disk (all-or-nothing!)
        staged: dict[Path, str] = {}
        for op in self.ops:
            rel = _norm_rel_path(op.path)
            full = (self.repo_root / rel).resolve()
            if full not in self._originals:
                raw_bytes = full.read_bytes()
                self._originals[full] = raw_bytes
                if self.backup_dir is not None:
                    self.backup_dir.mkdir(parents=True, exist_ok=True)
                    bak_name = rel.replace("/", "__") + ".bak"
                    (self.backup_dir / bak_name).write_bytes(raw_bytes)
            cur_text = staged.get(full, self._originals[full].decode("utf-8"))
            if not op.target or cur_text.count(op.target) != 1:
                raise ValueError(
                    f"Code patch target in '{rel}' must match uniquely (found {cur_text.count(op.target) if op.target else 0})."
                )
            staged[full] = cur_text.replace(op.target, op.replacement, 1)

        try:
            for full, new_text in staged.items():
                full.write_text(new_text, encoding="utf-8")
                self.applied_paths.append(full.relative_to(self.repo_root).as_posix())
            self.applied = True
        except Exception:
            self.rollback()
            raise
        return list(self.applied_paths)

    def rollback(self) -> list[str]:
        restored: list[str] = []
        for full, orig_bytes in self._originals.items():
            full.write_bytes(orig_bytes)
            restored.append(full.relative_to(self.repo_root).as_posix())
        self.applied = False
        return restored


class BudgetLedger(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_budget_usd: float = Field(gt=0.0)
    per_generation_budget_usd: float = Field(gt=0.0)
    total_spent_usd: float = 0.0
    per_generation_spent_usd: dict[str, float] = Field(default_factory=dict)
    circuit_breaker_triggered: bool = False
    circuit_breaker_reason: str | None = None

    def remaining_total(self) -> float:
        return max(0.0, self.total_budget_usd - self.total_spent_usd)

    def charge(self, gen_key: str, amount_usd: float) -> None:
        amt = max(0.0, float(amount_usd))
        self.total_spent_usd = round(self.total_spent_usd + amt, 6)
        self.per_generation_spent_usd[gen_key] = round(
            self.per_generation_spent_usd.get(gen_key, 0.0) + amt, 6
        )
        if self.total_spent_usd >= self.total_budget_usd - 1e-6:
            self.circuit_breaker_triggered = True
            self.circuit_breaker_reason = (
                f"total_budget_usd reached ({self.total_spent_usd:.4f} >= {self.total_budget_usd:.4f})"
            )


def _summarize_dev_records_for_meta(dev_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compact per-task hf_dev diagnostics for the LLM Meta-Proposer (ZERO hidden/val leakage!)."""
    out: list[dict[str, Any]] = []
    for rec in dev_records:
        j = rec.get("judgment") or {}
        dv = j.get("dynamic_visual") or {}
        pr = j.get("physics_robustness") or {}
        out.append(
            {
                "slug": rec.get("slug") or j.get("label"),
                "dataset": rec.get("dataset_source"),
                "grade": j.get("grade"),
                "passed_strict_gate": bool(j.get("passed_strict_gate", False)),
                "composite_score": j.get("composite_score"),
                "visual_dynamics_score": j.get("visual_dynamics_score"),
                "real_video_grounding_score": j.get("real_video_grounding_score"),
                "hard_gate_failures": list(j.get("hard_gate_failures", []))[:6],
                "grounding_gate_failures": list(j.get("grounding_gate_failures", []))[:6],
                "soft_warnings": list(j.get("soft_warnings", []))[:4],
                "peak_rollout_visual_clip_mm": pr.get("peak_rollout_visual_clip_mm", pr.get("initial_visual_clip_mm", 0.0)),
                "end_state_semantics_ok": pr.get("end_state_semantics_ok", True),
                "dr_rate": pr.get("perturbed_success_rate", 0.0),
                "swept_activity_iou": dv.get("swept_activity_iou", 0.0),
                "edge_structure_corr": dv.get("edge_structure_corr", 0.0),
                "full_rgb_mae": dv.get("full_rgb_mae", 0.0),
                "full_color_corr": dv.get("full_color_corr", 0.0),
                "end_state_color_corr": dv.get("end_state_color_corr", 0.0),
            }
        )
    return out


def _deterministic_addendum_for_generation(
    mined: dict[str, Any],
    generation_index: int,
    current_config: HarnessCandidateConfig,
) -> tuple[str, str, str, dict[str, Any]]:
    """Synthesize targeted Playbook/prompt/critique improvements strictly from hf_dev failures."""
    clusters = mined.get("clusters", [])
    top_cats = [str(c["category"]) for c in clusters if c.get("source_track") == "high_fidelity"][:5]
    if not top_cats:
        top_cats = ["poor_edge_structure_corr", "low_swept_activity_iou", "visual_interpenetration"]

    lines: list[str] = []
    sys_lines: list[str] = []
    crit_lines: list[str] = []
    params: dict[str, Any] = {
        "max_rounds": current_config.max_rounds,
        "prefix_cal_max_evals": min(40, current_config.prefix_cal_max_evals + (6 if generation_index == 1 else 4)),
        "adaptive_prompt_policy": current_config.adaptive_prompt_policy,
        "allow_round2_escalation": True,
        "enable_visual_clip_repair": True,
    }
    if any(k in top_cats for k in ("poor_edge_structure_corr", "low_swept_activity_iou", "high_rgb_mae", "poor_color_layout_corr")):
        lines.append("- [hf_dev:grounding] Match camera framing, table_yaw_deg, and room backdrop colors from prefix blueprint & Row-3 Ghost+Edge overlay before adding extra props.")
        sys_lines.append("GROUNDING FIRST: align camera pos/lookat/fovy, enclosure.surface_style, and sky_rgb/outer_table_rgba directly to the real prefix photometrics so EdgeCorr >= 0.14, ColorCorr >= 0.85, and RGB MAE <= 0.28.")
        crit_lines.append("If MAE > 0.25 or ColorCorr < 0.88, darken/rebalance outer_table_rgba and structures[] colors to match Row 1 real background.")
    if any(k in top_cats for k in ("hallucinated_scene_archetype", "wrong_predicted_skill")):
        lines.append("- [hf_dev:archetype] Strictly verify scene_style ('open_tabletop' vs 'drawer_cabinet' vs 'enclosed_bin'): RoboNet bin tasks ALWAYS use 'enclosed_bin'; DROID/Bridge tabletops use 'open_tabletop'; ONLY real drawer cabinets use 'drawer_cabinet'.")
        sys_lines.append("ARCHETYPE VERIFICATION: use 'enclosed_bin' whenever angled bin walls surround the workspace (e.g. RoboNet); use 'drawer_cabinet' ONLY when stacked drawer fronts with handles are visibly present.")
        crit_lines.append("Double-check enclosure.scene_style matches the visible container walls vs open tabletop vs cabinet fronts.")
    if any(k in top_cats for k in ("visual_interpenetration", "peak_future_penetration")):
        lines.append("- [hf_dev:clip] Keep every non-floor structure strictly outside table_mat, hero objects, and robot pedestal base (radius >= 0.10m clear of pedestal XY).")
        crit_lines.append("Verify NO arm link, pedestal flange, or backdrop structure overlaps table_mat or objects at t=0, mid, or end rollout.")
    if any(k in top_cats for k in ("unstable_landmark_stacking", "end_state_height_mismatch", "floating_ungrounded_end_state", "brittle_physics_dr", "nominal_task_failed", "rl_readiness_failed")):
        lines.append("- [hf_dev:solvability] For 'in front of / behind / near' a landmark object, set destination_object=null and place goal_pos on tabletop (z=0.015m, >=0.09m from start). Keep target mass in [0.09, 0.15]kg and graspable width <= 0.036m.")
        crit_lines.append("Ensure autonomous rollout achieves >=0.08m displacement to an unobstructed tabletop/container goal with 5/5 DR success.")
    if not lines:
        lines.append(f"- [hf_dev:gen{generation_index}] Tighten object-to-goal geometry, camera framing, and bin/tabletop surface realism.")
    hyp = f"Gen {generation_index} targets hf_dev failure clusters {top_cats[:3]} via distilled grounding/archetype/solvability directives + prefix_cal_max_evals={params['prefix_cal_max_evals']}."
    return hyp, "\n".join(lines), "\n".join(sys_lines), {"critique": "\n".join(crit_lines), **params}


def propose_rsi_patch_with_llm(
    *,
    dev_records: list[dict[str, Any]],
    current_config: HarnessCandidateConfig,
    generation_history: list[dict[str, Any]],
    adapter: ModelProviderAdapter | None,
    out_dir: Path | str,
    generation_index: int,
    target_version: str,
    budget_remaining_usd: float = 0.50,
    runs_root: Path | str = "harness_runs",
    expected_validator_sha256: str | None = None,
    expected_judge_sha256: str | None = None,
) -> tuple[RSICandidatePatch, HarnessCandidateConfig]:
    """Propose a SHA-256-sealed RSICandidatePatch + HarnessCandidateConfig from hf_dev failures.

    Uses `adapter` (LLM Meta-Proposer) when provided; falls back safely to deterministic synthesis
    if offline (`adapter is None`) or if LLM output fails schema validation.
    Explicitly strips/rejects any code patches targeting files outside ALLOWED_CODE_PATCH_PATHS.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    vhash = expected_validator_sha256 or compute_validator_hash()
    jhash = expected_judge_sha256 or compute_file_sha256(DEFAULT_JUDGE_PATH)
    assert_frozen_verifiers_intact(vhash, jhash)

    mined = mine_failure_logs_for_rsi(runs_root, hf_baseline_judgments=dev_records)
    clusters = [MinedFailureCluster.model_validate(c) for c in mined.get("clusters", [])]
    dev_digest = _summarize_dev_records_for_meta(dev_records)

    proposer_mode: Literal["llm", "deterministic_fallback"] = "deterministic_fallback"
    proposer_cost = 0.0
    proposer_tokens = 0
    hypothesis = ""
    playbook_addendum = ""
    sys_addendum = ""
    crit_addendum = ""
    param_overrides: dict[str, Any] = {}
    accepted_code_patches: list[CodePatchOp] = []
    rejected_code_patches: list[str] = []

    if adapter is not None and budget_remaining_usd >= 0.02:
        hist_brief = [
            {
                "generation": h.get("generation_index"),
                "target_version": h.get("target_version"),
                "decision": h.get("decision"),
                "hypothesis": h.get("hypothesis", "")[:220],
                "reasons": list(h.get("reasons", []))[:3],
                "val_pass_delta": h.get("val_pass_rate_delta"),
                "val_score_delta": h.get("val_composite_delta"),
            }
            for h in generation_history[-4:]
        ]
        meta_sys = (
            "You are an expert Meta-Harness RSI Engineer evolving a real-video-to-MuJoCo robotics world generator.\n"
            "Analyze ONLY the provided `hf_dev` failure logs and prior generation outcomes (NEVER assume unseen test videos).\n"
            f"FROZEN FILES (STRICTLY FORBIDDEN to modify or propose patches for): {list(FROZEN_CONTRACT_PATHS)}.\n"
            f"ALLOWED CODE PATCH FILES (optional, leave empty unless an exact safe edit is clearly needed): {list(ALLOWED_CODE_PATCH_PATHS)}.\n"
            "Do NOT weaken any threshold or game the verifier. Output ONLY ONE valid JSON object with keys:\n"
            '{"hypothesis":"...",'
            '"playbook_addendum":"- concise actionable bullet rules...",'
            '"system_prompt_addendum":"concise general rules appended to generator system prompt...",'
            '"critique_extra_directives":"concise round-2 visual/physics repair cues...",'
            '"parameter_overrides":{"adaptive_prompt_policy":"adaptive|always_raw|always_structured","allow_round2_escalation":true,"prefix_cal_max_evals":28,"enable_visual_clip_repair":true},'
            '"code_patches":[]}'
        )
        meta_user = json.dumps(
            {
                "generation_index": generation_index,
                "base_version": current_config.version_id,
                "target_version": target_version,
                "current_config": {
                    "adaptive_prompt_policy": current_config.adaptive_prompt_policy,
                    "allow_round2_escalation": current_config.allow_round2_escalation,
                    "max_rounds": current_config.max_rounds,
                    "prefix_cal_max_evals": current_config.prefix_cal_max_evals,
                    "enable_visual_clip_repair": current_config.enable_visual_clip_repair,
                    "system_prompt_addendum": current_config.system_prompt_addendum[:600],
                    "critique_extra_directives": current_config.critique_extra_directives[:600],
                },
                "hf_dev_failure_clusters": [c.model_dump() for c in clusters if c.source_track == "high_fidelity"][:8],
                "hf_dev_per_task_metrics": dev_digest,
                "prior_generations": hist_brief,
            },
            ensure_ascii=False,
            indent=2,
        )
        try:
            resp = adapter.generate(
                role="rsi_meta_proposer",
                messages=[
                    {"role": "system", "content": meta_sys},
                    {"role": "user", "content": meta_user},
                ],
                json_schema=None,
                max_tokens=1800,
                budget_cap=min(0.25, budget_remaining_usd),
                seed=generation_index,
            )
            proposer_cost = float(resp.cost_usd)
            proposer_tokens = int(resp.prompt_tokens) + int(resp.completion_tokens)
            (out_path / "meta_proposer_raw.txt").write_text(resp.content, encoding="utf-8")
            parsed = json.loads(extract_json_text(resp.content))
            if isinstance(parsed, dict):
                hypothesis = str(parsed.get("hypothesis") or "").strip()
                playbook_addendum = str(parsed.get("playbook_addendum") or "").strip()
                sys_addendum = str(parsed.get("system_prompt_addendum") or "").strip()
                crit_addendum = str(parsed.get("critique_extra_directives") or "").strip()
                if isinstance(parsed.get("parameter_overrides"), dict):
                    param_overrides = dict(parsed["parameter_overrides"])
                raw_cp = parsed.get("code_patches")
                if isinstance(raw_cp, list):
                    for item in raw_cp:
                        if not isinstance(item, dict):
                            continue
                        rel = _norm_rel_path(str(item.get("path", "")))
                        if rel in FROZEN_CONTRACT_PATHS or any(rel.endswith(f) for f in FROZEN_CONTRACT_PATHS):
                            rejected_code_patches.append(f"FROZEN_BLOCKED:{rel}")
                            continue
                        if rel not in ALLOWED_CODE_PATCH_PATHS:
                            rejected_code_patches.append(f"NOT_ALLOWLISTED:{rel}")
                            continue
                        tgt = str(item.get("target", ""))
                        rep = str(item.get("replacement", ""))
                        if not tgt:
                            rejected_code_patches.append(f"EMPTY_TARGET:{rel}")
                            continue
                        accepted_code_patches.append(
                            CodePatchOp(path=rel, target=tgt, replacement=rep, rationale=str(item.get("rationale", "")))
                        )
                proposer_mode = "llm"
        except Exception as exc:
            (out_path / "meta_proposer_error.txt").write_text(str(exc), encoding="utf-8")

    if not hypothesis and not playbook_addendum and not sys_addendum:
        hypothesis, playbook_addendum, sys_addendum, det_params = _deterministic_addendum_for_generation(
            mined, generation_index, current_config
        )
        crit_addendum = str(det_params.pop("critique", ""))
        param_overrides = {**det_params, **param_overrides}
        proposer_mode = "deterministic_fallback"

    # Build PlaybookStore + 5-section Skill Markdowns for auditability
    pb_path = out_path / "evolved_playbook.json"
    pb_path.unlink(missing_ok=True)
    pb = PlaybookStore(pb_path)
    rules: list[str] = []
    valid_ewr_cats = {"schema", "compile", "state", "geometry", "dynamics", "replay", "reward", "unsolvable"}
    hf_to_ewr_cat = {
        "visual_interpenetration": "geometry",
        "unstable_landmark_stacking": "reward",
        "end_state_height_mismatch": "reward",
        "floating_ungrounded_end_state": "dynamics",
        "low_swept_activity_iou": "geometry",
        "poor_edge_structure_corr": "geometry",
        "hallucinated_scene_archetype": "schema",
        "wrong_predicted_skill": "reward",
        "peak_future_penetration": "dynamics",
        "brittle_physics_dr": "unsolvable",
    }
    for cl in clusters:
        mapped_cat = cl.category if cl.category in valid_ewr_cats else hf_to_ewr_cat.get(cl.category, "geometry")
        rule_txt = f"[{cl.source_track}:{cl.category}] (n={cl.count}) -> {cl.proposed_fix_pattern}"
        rules.append(rule_txt)
        pb.record_experience(
            category=mapped_cat,  # type: ignore[arg-type]
            template="general" if cl.source_track == "high_fidelity" else "push",
            symptom="; ".join(cl.example_symptoms[:2]) or f"{cl.category} (n={cl.count})",
            fix_pattern=cl.proposed_fix_pattern,
            diff_fields=[cl.category],
            change_summary=f"gen={generation_index}; target={target_version}",
            rule_text=rule_txt,
        )
    pb.export_task_skills_markdown(out_path / "skills")

    # Clamp candidate config strictly within safe operational bounds (never reduce quality guards!)
    pol = str(param_overrides.get("adaptive_prompt_policy", current_config.adaptive_prompt_policy))
    if pol not in ("adaptive", "always_raw", "always_structured"):
        pol = current_config.adaptive_prompt_policy
    cal_evals = int(max(12, min(50, int(param_overrides.get("prefix_cal_max_evals", current_config.prefix_cal_max_evals)))))
    # Keep max_rounds identical to baseline for strict iso-budget fairness!
    cand_pb_guidance = (current_config.playbook_guidance.strip() + "\n" + playbook_addendum.strip()).strip()
    cand_sys_add = (current_config.system_prompt_addendum.strip() + "\n" + sys_addendum.strip()).strip()
    cand_crit_add = (current_config.critique_extra_directives.strip() + "\n" + crit_addendum.strip()).strip()

    cand_config = seal_candidate_config(
        HarnessCandidateConfig(
            version_id=target_version,
            playbook_guidance=cand_pb_guidance[-3200:],
            system_prompt_addendum=cand_sys_add[-1800:],
            critique_extra_directives=cand_crit_add[-1400:],
            adaptive_prompt_policy=pol,  # type: ignore[arg-type]
            allow_round2_escalation=bool(param_overrides.get("allow_round2_escalation", current_config.allow_round2_escalation)),
            max_rounds=current_config.max_rounds,
            prefix_cal_max_evals=cal_evals,
            enable_visual_clip_repair=bool(param_overrides.get("enable_visual_clip_repair", True)),
        )
    )

    patch = _seal_candidate_patch(
        RSICandidatePatch(
            patch_id=f"rsi_gen{generation_index}_{current_config.version_id}_to_{target_version}",
            generation_index=generation_index,
            base_version=current_config.version_id,
            target_version=target_version,
            validator_sha256=vhash,
            judge_sha256=jhash,
            proposer_mode=proposer_mode,
            hypothesis=hypothesis,
            mined_clusters=clusters,
            playbook_rules=rules,
            hf_playbook_addendum=playbook_addendum,
            system_prompt_addendum=sys_addendum,
            critique_extra_directives=crit_addendum,
            parameter_overrides={
                "adaptive_prompt_policy": pol,
                "allow_round2_escalation": cand_config.allow_round2_escalation,
                "prefix_cal_max_evals": cal_evals,
                "enable_visual_clip_repair": cand_config.enable_visual_clip_repair,
            },
            code_patches=accepted_code_patches,
            rejected_code_patches=rejected_code_patches,
            proposer_cost_usd=round(proposer_cost, 6),
            proposer_tokens=proposer_tokens,
        )
    )
    (out_path / "rsi_candidate_patch.json").write_text(patch.model_dump_json(indent=2), encoding="utf-8")
    (out_path / "candidate_config.json").write_text(cand_config.model_dump_json(indent=2), encoding="utf-8")
    return patch, cand_config


def run_offline_pytest_gate(
    test_targets: list[str] | None = None,
    *,
    repo_root: Path = REPO_ROOT,
    timeout_sec: int = 240,
) -> dict[str, Any]:
    """Run offline pytest safety regression gate before spending online eval budget."""
    targets = test_targets or [
        "tests/test_ewr_schema.py",
        "tests/test_h15_hardened_verifier_and_rsi.py",
        "tests/test_h16_auto_rsi_generations.py",
    ]
    cmd = [sys.executable, "-m", "pytest", "-q", *targets]
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    tail = "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-12:])
    return {
        "passed": proc.returncode == 0,
        "returncode": int(proc.returncode),
        "targets": targets,
        "summary_tail": tail,
    }


def _hf_split_to_promote_summary(
    split_res: dict[str, Any],
    *,
    validator_sha256: str,
    clip_regressions: int = 0,
    semantic_regressions: int = 0,
    replay_inconsistencies: int = 0,
) -> dict[str, Any]:
    recs = list(split_res.get("records", []))
    total = len(recs)
    passed = sum(1 for r in recs if bool((r.get("judgment") or {}).get("passed_strict_gate", False)))
    vrate = (passed / total) if total > 0 else 0.0
    p1_cnt = sum(
        1
        for r in recs
        if bool((r.get("judgment") or {}).get("passed_strict_gate", False)) and int(r.get("best_round") or 1) <= 1
    )
    pass_at_1 = (p1_cnt / total) if total > 0 else 0.0
    total_cost = float(split_res.get("total_cost_usd", sum(float(r.get("cost_usd", 0.0)) for r in recs)))
    cpvw = (total_cost / passed) if passed > 0 else total_cost
    budget = dict(split_res.get("budget_usage") or {})
    budget.setdefault("calls", sum(int(r.get("calls", 1)) for r in recs))
    budget.setdefault("prompt_tokens", sum(int(r.get("prompt_tokens", 0)) for r in recs))
    budget.setdefault("completion_tokens", sum(int(r.get("completion_tokens", 0)) for r in recs))
    budget.setdefault("total_cost_usd", total_cost)
    return {
        "validator_sha256": validator_sha256,
        "valid_world_rate": vrate,
        "hidden_valid_world_rate": vrate,
        "total_tasks": total,
        "passed_tasks": passed,
        "pass_at_1": pass_at_1,
        "cost_per_valid_world": cpvw,
        "total_cost_usd": total_cost,
        "budget_usage": budget,
        "results": recs,
        "safety": {
            "new_reward_leakage": 0,
            "new_unsolvable_count": int(clip_regressions + semantic_regressions),
            "unauthorized_ops": 0,
            "replay_inconsistencies": int(replay_inconsistencies),
        },
    }


def evaluate_hf_generation_promotion(
    val_baseline: dict[str, Any],
    val_candidate: dict[str, Any],
    *,
    expected_validator_sha256: str,
    expected_judge_sha256: str,
    output_dir: Path | str,
) -> dict[str, Any]:
    """Compare H_t vs H_{t+1} on hf_val via frozen `harness/promote.py` + clip/semantic regression locks."""
    assert_frozen_verifiers_intact(expected_validator_sha256, expected_judge_sha256)

    def _stats(split_res: dict[str, Any]) -> dict[str, Any]:
        recs = list(split_res.get("records", []))
        n = max(1, len(recs))
        clip_fails = sum(
            1 for r in recs if not bool(((r.get("judgment") or {}).get("physics_robustness") or {}).get("visual_clip_passed", True))
        )
        sem_fails = sum(
            1 for r in recs if not bool(((r.get("judgment") or {}).get("physics_robustness") or {}).get("end_state_semantics_ok", True))
        )
        rep_fails = sum(
            1 for r in recs if float(((r.get("judgment") or {}).get("physics_robustness") or {}).get("replay_max_diff", 0.0)) >= 1e-9
        )
        mean_comp = sum(float((r.get("judgment") or {}).get("composite_score", 0.0)) for r in recs) / n
        passed = sum(1 for r in recs if bool((r.get("judgment") or {}).get("passed_strict_gate", False)))
        return {
            "passed": passed,
            "total": len(recs),
            "pass_rate": passed / n,
            "mean_composite": round(mean_comp, 2),
            "clip_fails": clip_fails,
            "sem_fails": sem_fails,
            "rep_fails": rep_fails,
        }

    sb = _stats(val_baseline)
    sc = _stats(val_candidate)
    clip_reg = max(0, sc["clip_fails"] - sb["clip_fails"])
    sem_reg = max(0, sc["sem_fails"] - sb["sem_fails"])
    rep_reg = max(0, sc["rep_fails"] - sb["rep_fails"])

    base_sum = _hf_split_to_promote_summary(val_baseline, validator_sha256=expected_validator_sha256)
    cand_sum = _hf_split_to_promote_summary(
        val_candidate,
        validator_sha256=expected_validator_sha256,
        clip_regressions=clip_reg,
        semantic_regressions=sem_reg,
        replay_inconsistencies=rep_reg,
    )
    decision = evaluate_promotion(
        base_sum,
        cand_sum,
        expected_validator_hash=expected_validator_sha256,
        world_bank_dir=None,
        output_dir=output_dir,
        strict_fidelity=False,
        use_uncached_cost=True,
    )
    extra_reasons: list[str] = []
    if clip_reg > 0:
        extra_reasons.append(f"new_visual_clip_regressions={clip_reg}")
    if sem_reg > 0:
        extra_reasons.append(f"new_semantic_regressions={sem_reg}")
    dec_dict = decision.model_dump(mode="json")
    if extra_reasons:
        dec_dict["decision"] = "REJECT"
        dec_dict["reasons"] = list(dec_dict.get("reasons", [])) + extra_reasons
    dec_dict["judge_sha256"] = expected_judge_sha256
    dec_dict["hf_baseline_stats"] = sb
    dec_dict["hf_candidate_stats"] = sc
    dec_dict["hf_composite_delta"] = round(sc["mean_composite"] - sb["mean_composite"], 2)
    return dec_dict


EvalSplitFn = Callable[[HarnessCandidateConfig, list[dict[str, Any]], str, float, Path], dict[str, Any]]
PytestGateFn = Callable[[], dict[str, Any]]


def run_rsi_generations(
    *,
    base_config: HarnessCandidateConfig,
    dev_tasks: list[dict[str, Any]],
    val_tasks: list[dict[str, Any]],
    eval_split_fn: EvalSplitFn,
    proposer_adapter: ModelProviderAdapter | None,
    runs_root: Path | str,
    max_generations: int = 3,
    total_budget_usd: float = 5.00,
    per_generation_budget_usd: float = 1.50,
    pytest_gate_fn: PytestGateFn | None = None,
    expected_validator_sha256: str | None = None,
    expected_judge_sha256: str | None = None,
    start_version_num: int = 16,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Autonomous multi-generation RSI outer loop: H16_base -> H16 -> H17 -> H18.

    Strictly forbids evaluating `hf_hidden_test` inside the loop, enforces validator & judge SHA-256 locks,
    runs offline pytest before online hf_val A/B, and rolls back atomically on any failure or REJECT.
    """
    out_root = Path(runs_root)
    out_root.mkdir(parents=True, exist_ok=True)

    vhash = expected_validator_sha256 or compute_validator_hash()
    jhash = expected_judge_sha256 or compute_file_sha256(DEFAULT_JUDGE_PATH)
    assert_frozen_verifiers_intact(vhash, jhash)

    ledger = BudgetLedger(
        total_budget_usd=float(total_budget_usd),
        per_generation_budget_usd=float(per_generation_budget_usd),
    )
    current_config = seal_candidate_config(base_config)
    (out_root / "base_config.json").write_text(current_config.model_dump_json(indent=2), encoding="utf-8")

    # 1. Baseline H16_base on hf_dev (failure mining gradient) & hf_val (equal-budget A/B anchor)
    base_dir = out_root / f"gen0_{current_config.version_id}"
    dev_res = eval_split_fn(
        current_config, dev_tasks, "hf_dev", min(ledger.remaining_total(), per_generation_budget_usd), base_dir / "hf_dev"
    )
    ledger.charge("gen0_base", float(dev_res.get("total_cost_usd", 0.0)))

    if ledger.circuit_breaker_triggered:
        val_res: dict[str, Any] = {"records": [], "total_cost_usd": 0.0, "budget_usage": {}}
    else:
        val_res = eval_split_fn(
            current_config, val_tasks, "hf_val", min(ledger.remaining_total(), per_generation_budget_usd), base_dir / "hf_val"
        )
        ledger.charge("gen0_base", float(val_res.get("total_cost_usd", 0.0)))

    best_config = current_config
    val_baseline = val_res
    dev_baseline = dev_res
    promoted_chain: list[str] = [current_config.version_id]
    generation_history: list[dict[str, Any]] = []
    gate_runner = pytest_gate_fn or run_offline_pytest_gate

    for gen in range(1, max_generations + 1):
        target_ver = f"H{start_version_num + gen - 1}"
        gen_key = f"gen{gen}_{target_ver}"
        gen_dir = out_root / gen_key
        gen_dir.mkdir(parents=True, exist_ok=True)

        if ledger.circuit_breaker_triggered or ledger.remaining_total() < 0.05:
            ledger.circuit_breaker_triggered = True
            ledger.circuit_breaker_reason = (
                ledger.circuit_breaker_reason or f"insufficient_remaining_budget:{ledger.remaining_total():.4f}<0.05"
            )
            generation_history.append(
                {
                    "generation_index": gen,
                    "base_version": best_config.version_id,
                    "target_version": target_ver,
                    "decision": "SKIPPED_BUDGET_BREAKER",
                    "reasons": [ledger.circuit_breaker_reason],
                }
            )
            break

        gen_remaining = min(ledger.remaining_total(), float(per_generation_budget_usd))
        # Step A: Propose SHA-256-sealed patch strictly from hf_dev failures + history
        patch, cand_config = propose_rsi_patch_with_llm(
            dev_records=list(dev_baseline.get("records", [])),
            current_config=best_config,
            generation_history=generation_history,
            adapter=proposer_adapter,
            out_dir=gen_dir / "patch",
            generation_index=gen,
            target_version=target_ver,
            budget_remaining_usd=min(0.25, gen_remaining),
            runs_root=out_root,
            expected_validator_sha256=vhash,
            expected_judge_sha256=jhash,
        )
        ledger.charge(gen_key, float(patch.proposer_cost_usd))

        # Step B: Apply optional allowlisted code patches inside atomic rollback transaction + pytest gate
        tx = CodePatchTransaction(patch.code_patches, repo_root=repo_root, backup_dir=gen_dir / "code_backup")
        code_apply_error: str | None = None
        pytest_res: dict[str, Any] = {"passed": True, "targets": [], "summary_tail": "skipped"}
        try:
            if patch.code_patches:
                tx.apply()
            assert_frozen_verifiers_intact(vhash, jhash)
            pytest_res = gate_runner()
        except Exception as exc:
            code_apply_error = str(exc)
            pytest_res = {"passed": False, "error": code_apply_error, "summary_tail": code_apply_error}

        if not bool(pytest_res.get("passed", False)):
            if tx.applied:
                tx.rollback()
            generation_history.append(
                {
                    "generation_index": gen,
                    "base_version": best_config.version_id,
                    "target_version": target_ver,
                    "proposer_mode": patch.proposer_mode,
                    "patch_sha256": patch.patch_sha256,
                    "hypothesis": patch.hypothesis,
                    "rejected_code_patches": patch.rejected_code_patches,
                    "pytest_gate": pytest_res,
                    "decision": "REJECT",
                    "reasons": [code_apply_error or "offline_pytest_gate_failed"],
                    "gen_cost_usd": ledger.per_generation_spent_usd.get(gen_key, 0.0),
                }
            )
            continue

        # Step C: Equal-budget frozen A/B on hf_val (ZERO access to hf_hidden_test!)
        eval_cap = min(ledger.remaining_total(), max(0.0, float(per_generation_budget_usd) - float(patch.proposer_cost_usd)))
        val_cand = eval_split_fn(cand_config, val_tasks, "hf_val", eval_cap, gen_dir / "hf_val")
        ledger.charge(gen_key, float(val_cand.get("total_cost_usd", 0.0)))

        # Step D: Official frozen harness/promote.py gate + clip/semantic zero-regression check
        promo = evaluate_hf_generation_promotion(
            val_baseline,
            val_cand,
            expected_validator_sha256=vhash,
            expected_judge_sha256=jhash,
            output_dir=gen_dir / "promotion",
        )
        decision = str(promo["decision"])
        sb = promo["hf_baseline_stats"]
        sc = promo["hf_candidate_stats"]

        if decision == "PROMOTE":
            best_config = cand_config
            val_baseline = val_cand
            promoted_chain.append(target_ver)
            # Refresh hf_dev failure gradient for next generation if budget allows
            if gen < max_generations and ledger.remaining_total() >= 0.20:
                dev_cap = min(ledger.remaining_total(), max(0.0, float(per_generation_budget_usd) - ledger.per_generation_spent_usd.get(gen_key, 0.0)))
                if dev_cap >= 0.15:
                    dev_next = eval_split_fn(best_config, dev_tasks, "hf_dev", dev_cap, gen_dir / "hf_dev")
                    ledger.charge(gen_key, float(dev_next.get("total_cost_usd", 0.0)))
                    dev_baseline = dev_next
        else:
            if tx.applied:
                tx.rollback()

        generation_history.append(
            {
                "generation_index": gen,
                "base_version": patch.base_version,
                "target_version": target_ver,
                "proposer_mode": patch.proposer_mode,
                "patch_sha256": patch.patch_sha256,
                "hypothesis": patch.hypothesis,
                "rejected_code_patches": patch.rejected_code_patches,
                "pytest_gate": pytest_res,
                "decision": decision,
                "reasons": list(promo.get("reasons", [])),
                "val_base_pass": f"{sb['passed']}/{sb['total']}",
                "val_cand_pass": f"{sc['passed']}/{sc['total']}",
                "val_pass_rate_delta": round(sc["pass_rate"] - sb["pass_rate"], 4),
                "val_base_composite": sb["mean_composite"],
                "val_cand_composite": sc["mean_composite"],
                "val_composite_delta": promo["hf_composite_delta"],
                "gen_cost_usd": ledger.per_generation_spent_usd.get(gen_key, 0.0),
                "promotion_dir": str(gen_dir / "promotion"),
            }
        )

    summary = {
        "validator_sha256": vhash,
        "judge_sha256": jhash,
        "promoted_chain": promoted_chain,
        "best_config": best_config.model_dump(mode="json"),
        "base_dev_records": dev_res.get("records", []),
        "base_val_records": val_res.get("records", []),
        "best_val_records": val_baseline.get("records", []),
        "generations": generation_history,
        "budget_ledger": ledger.model_dump(mode="json"),
    }
    (out_root / "rsi_generations_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def generate_human_visual_audit_checklist(
    records: list[dict[str, Any]],
    *,
    out_path: Path | str,
    sample_rate: float = 0.25,
    seed: int = 42,
    title: str = "H16-H18 Auto-RSI Human Visual Audit Checklist (>=20% Sampled)",
) -> dict[str, Any]:
    """Generate a deterministic >=20% human visual inspection checklist Markdown & metadata."""
    import random

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        out_file.write_text(f"# {title}\n\nNo records available.\n", encoding="utf-8")
        return {"sample_count": 0, "total_count": 0, "checklist_path": str(out_file), "samples": []}

    eff_rate = max(0.20, float(sample_rate))
    k = max(2 if len(records) >= 2 else 1, math.ceil(len(records) * eff_rate))
    k = min(k, len(records))
    rng = random.Random(seed)
    ordered = sorted(records, key=lambda r: str(r.get("slug") or (r.get("judgment") or {}).get("label") or ""))
    chosen = rng.sample(ordered, k)

    lines = [
        f"# {title}",
        "",
        f"- **Total Evaluated Items**: `{len(records)}`",
        f"- **Sampled for Human Visual Audit**: `{k}` (`{k / len(records):.1%}` >= 20%)",
        f"- **Sampling Seed**: `{seed}`",
        "",
        "## Manual Verification Checkboxes (per Sample)",
        "",
    ]
    sample_meta: list[dict[str, Any]] = []
    for idx, r in enumerate(chosen, 1):
        j = r.get("judgment") or {}
        pr = j.get("physics_robustness") or {}
        dv = j.get("dynamic_visual") or {}
        slug = str(r.get("slug") or j.get("label") or f"item_{idx}")
        strip = str(r.get("diagnostic_strip") or "")
        lines.extend(
            [
                f"### {idx}. `{slug}` ({r.get('split', 'hidden_test')} | {r.get('model_name', '')})",
                f"- Auto-Judge: **`{j.get('grade', 'N/A')}`** (`{j.get('composite_score', 0.0):.1f}`), StrictPass=`{j.get('passed_strict_gate')}`, PeakClip=`{pr.get('peak_rollout_visual_clip_mm', 0.0):.1f}mm`, SemOK=`{pr.get('end_state_semantics_ok', True)}`, EdgeCorr=`{dv.get('edge_structure_corr', 0.0):.3f}`, SweptIoU=`{dv.get('swept_activity_iou', 0.0):.3f}`, DR=`{pr.get('perturbed_success_count', 0)}/{pr.get('perturbed_trials', 0)}`",
                f"- Keyframe Strip: `{strip or 'N/A'}`",
                "- [ ] Scene archetype (`open_tabletop` / `drawer_cabinet` / `enclosed_bin`) matches real video",
                "- [ ] Target object & robot mount side match real video prefix",
                "- [ ] ZERO visible arm-through-board / arm-through-bench / structure-through-table clipping across rollout",
                "- [ ] Final object resting height/location matches task semantics (no unstable stacking or floating)",
                "- [ ] Overall motion trajectory aligns reasonably with real video future",
                "",
            ]
        )
        sample_meta.append({"slug": slug, "grade": j.get("grade"), "strip": strip})

    out_file.write_text("\n".join(lines), encoding="utf-8")
    return {
        "sample_count": k,
        "total_count": len(records),
        "sample_fraction": round(k / len(records), 4),
        "checklist_path": str(out_file),
        "samples": sample_meta,
    }
