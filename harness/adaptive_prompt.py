"""Selective / Adaptive Language Prompting Router (H11_HF).

Eliminates one-size-fits-all prompting by dynamically choosing prompt granularity
(`zero_language` -> `raw_minimal` -> `structured_goal_cue`) based strictly on:
  1. Model capability tier (`frontier` / `mid_tier` / `lightweight`);
  2. Deterministic prefix-only visual & kinematic ambiguity score (clutter, motion clarity,
     multi-affordance ambiguity, viewpoint complexity — ZERO future frames or GT access!);
  3. Closed-loop Round-2 escalation ONLY when Round 1 shows low grounding or fails solvability.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from evaluation.future_world_judge import compute_sobel_edge_map

ModelTier = Literal["frontier", "mid_tier", "lightweight"]
PromptTier = Literal["zero_language", "raw_minimal", "structured_goal_cue"]
DifficultyLevel = Literal["easy", "moderate", "hard"]

_TIER_ORDER: tuple[PromptTier, ...] = ("zero_language", "raw_minimal", "structured_goal_cue")


class PrefixAmbiguityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ambiguity_score: float  # 0..1 (higher = harder / more ambiguous from prefix alone)
    difficulty_level: DifficultyLevel
    visual_clutter_score: float
    motion_ambiguity_score: float
    viewpoint_difficulty_score: float
    multi_affordance_score: float
    salient_blob_count: int
    prefix_edge_density: float
    prefix_motion_norm: float
    reasons: list[str]


class PromptRoutingDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str
    model_tier: ModelTier
    initial_prompt_tier: PromptTier
    initial_prompt_text: str
    initial_word_count: int
    ambiguity: PrefixAmbiguityReport
    escalated_round2: bool = False
    escalated_prompt_tier: PromptTier | None = None
    escalated_prompt_text: str | None = None
    escalation_reasons: list[str] = []
    rationale: str = ""


def classify_model_tier(model_name: str) -> ModelTier:
    """Classify a model string into frontier / mid_tier / lightweight for selective prompting."""
    m = (model_name or "").lower().strip()
    if any(tok in m for tok in ("degraded", "5.6", "5.5", "5.0", "mini", "nano", "small", "lite")):
        return "lightweight"
    if any(tok in m for tok in ("6.3-astra", "6.2-astra", "6.4", "opus", "pro-exp")):
        return "frontier"
    if any(tok in m for tok in ("6.2-sol", "6.1-sol", "6.1-terra", "6-sol", "6-astra", "6.0", "gpt-6")):
        return "mid_tier"
    return "mid_tier"


def assess_prefix_ambiguity(
    real_prefix: np.ndarray,
    prefix_actions: list[list[float]],
    blueprint: dict[str, Any] | None = None,
) -> PrefixAmbiguityReport:
    """Estimate task & visual ambiguity strictly from prefix pixels and prefix actions (ZERO future GT!)."""
    arr = np.asarray(real_prefix, dtype=np.float32) / 255.0
    f0 = arr[0]
    f_last = arr[-1]

    # 1. Visual clutter via Sobel edge energy density + color entropy
    edge_map = compute_sobel_edge_map(f0)
    edge_density = float(np.mean(edge_map > 0.16))
    salient_blobs = len((blueprint or {}).get("salient_color_blobs", []))
    clutter_score = float(np.clip(0.55 * (edge_density / 0.42) + 0.45 * min(1.0, salient_blobs / 3.0), 0.0, 1.0))

    # 2. Prefix motion clarity: if arm/scene barely moved in the prefix, future goal is ambiguous!
    pixel_diff = float(np.mean(np.abs(f_last - f0)))
    act_arr = np.asarray(prefix_actions, dtype=np.float64) if prefix_actions else np.zeros((1, 3), dtype=np.float64)
    if act_arr.ndim == 2 and act_arr.shape[1] >= 3 and len(act_arr) >= 2:
        net_xyz = float(np.linalg.norm(np.sum(act_arr[:, :3], axis=0)))
        path_xyz = float(np.sum(np.linalg.norm(act_arr[:, :3], axis=1)))
        straightness = (net_xyz / max(path_xyz, 1e-6)) if path_xyz > 1e-4 else 0.0
    else:
        net_xyz = 0.0
        straightness = 0.0
    # Low visual change OR low/meandering action displacement -> high motion ambiguity
    vis_clarity = float(np.clip(pixel_diff / 0.045, 0.0, 1.0))
    act_clarity = float(np.clip((net_xyz / 0.12) * (0.4 + 0.6 * straightness), 0.0, 1.0))
    motion_clarity = max(vis_clarity, act_clarity)
    motion_ambiguity = float(np.clip(1.0 - motion_clarity, 0.0, 1.0))

    # 3. Viewpoint difficulty: dark corners / strong background-foreground contrast / off-center horizon
    h, w, _ = f0.shape
    ch6, cw6 = max(1, h // 6), max(1, w // 6)
    corner_luma = float(
        np.mean(
            [
                float(np.mean(f0[:ch6, :cw6])),
                float(np.mean(f0[:ch6, w - cw6 :])),
                float(np.mean(f0[h - ch6 :, :cw6])),
                float(np.mean(f0[h - ch6 :, w - cw6 :])),
            ]
        )
    )
    center_luma = float(np.mean(f0[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3]))
    # Diagonal / multi-zone background variance across 3x3 cells
    spatial = (blueprint or {}).get("spatial_3x3_rgb", {})
    if spatial:
        cell_vals = np.asarray(list(spatial.values()), dtype=np.float32)
        bg_spread = float(np.std(cell_vals))
    else:
        bg_spread = float(np.std(f0))
    viewpoint_diff = float(np.clip(0.50 * (bg_spread / 0.24) + 0.50 * float(abs(center_luma - corner_luma) > 0.25), 0.0, 1.0))

    # 4. Multi-affordance & short-prefix destination ambiguity:
    # Even when prefix arm motion clearly heads toward Object A, if >=3 salient objects exist in a short (<=7 frame)
    # prefix, the intended DESTINATION (which object to place/push near!) cannot be uniquely read from pixels alone!
    n_pref_frames = len(arr)
    short_prefix_amb = 0.24 if (n_pref_frames <= 7 and salient_blobs >= 3) else (0.12 if n_pref_frames <= 6 else 0.0)
    multi_aff = float(np.clip((salient_blobs / 3.0) * 0.7 + (0.3 if edge_density > 0.28 else 0.0), 0.0, 1.0))

    score = float(
        np.clip(
            0.28 * clutter_score
            + 0.30 * motion_ambiguity
            + 0.18 * viewpoint_diff
            + 0.14 * multi_aff
            + short_prefix_amb,
            0.0,
            1.0,
        )
    )
    if salient_blobs >= 3 and n_pref_frames <= 7:
        score = max(score, 0.46)
    reasons: list[str] = []
    if clutter_score >= 0.60:
        reasons.append(f"high_visual_clutter({clutter_score:.2f},blobs={salient_blobs},edges={edge_density:.2f})")
    if motion_ambiguity >= 0.55:
        reasons.append(f"ambiguous_prefix_motion({motion_ambiguity:.2f},px_diff={pixel_diff:.3f})")
    if viewpoint_diff >= 0.55:
        reasons.append(f"complex_viewpoint_layout({viewpoint_diff:.2f},spread={bg_spread:.2f})")
    if short_prefix_amb >= 0.20:
        reasons.append(f"short_multi_object_destination_ambiguity(frames={n_pref_frames},blobs={salient_blobs})")
    if not reasons:
        reasons.append("clear_prefix_motion_and_clean_scene")

    if score < 0.40:
        diff_lvl: DifficultyLevel = "easy"
    elif score < 0.62:
        diff_lvl = "moderate"
    else:
        diff_lvl = "hard"

    return PrefixAmbiguityReport(
        ambiguity_score=round(score, 4),
        difficulty_level=diff_lvl,
        visual_clutter_score=round(clutter_score, 4),
        motion_ambiguity_score=round(motion_ambiguity, 4),
        viewpoint_difficulty_score=round(viewpoint_diff, 4),
        multi_affordance_score=round(multi_aff, 4),
        salient_blob_count=salient_blobs,
        prefix_edge_density=round(edge_density, 4),
        prefix_motion_norm=round(pixel_diff, 4),
        reasons=reasons,
    )


class AdaptivePromptRouter:
    """Selectively chooses language prompt granularity by (model_tier, prefix_ambiguity) + Round-2 escalation."""

    def __init__(
        self,
        *,
        policy: Literal["adaptive", "fixed_zero", "fixed_minimal", "fixed_cue"] = "adaptive",
        allow_round2_escalation: bool = True,
    ) -> None:
        self.policy = policy
        self.allow_round2_escalation = allow_round2_escalation

    def _pick_text(self, tier: PromptTier, prompt_tiers: dict[str, str], fallback_intent: str) -> str:
        if tier == "zero_language":
            return ""
        if tier in prompt_tiers and prompt_tiers[tier].strip():
            return prompt_tiers[tier].strip()
        if tier == "structured_goal_cue":
            return (prompt_tiers.get("raw_minimal") or fallback_intent).strip()
        return fallback_intent.strip()

    def route_initial(
        self,
        *,
        model_name: str,
        real_prefix: np.ndarray,
        prefix_actions: list[list[float]],
        prompt_tiers: dict[str, str],
        fallback_intent: str = "",
        blueprint: dict[str, Any] | None = None,
    ) -> PromptRoutingDecision:
        m_tier = classify_model_tier(model_name)
        amb = assess_prefix_ambiguity(real_prefix, prefix_actions, blueprint=blueprint)

        if self.policy == "fixed_zero":
            chosen: PromptTier = "zero_language"
            rationale = "Fixed zero-language ablation policy."
        elif self.policy == "fixed_minimal":
            chosen = "raw_minimal"
            rationale = "Fixed raw-minimal ablation policy."
        elif self.policy == "fixed_cue":
            chosen = "structured_goal_cue"
            rationale = "Fixed structured goal cue ablation policy."
        else:
            # Selective non-one-size-fits-all policy:
            # - Frontier models (6.3-astra, 6.2-astra) run zero-language on easy clear prefixes,
            #   raw_minimal on moderate prefixes, and structured_goal_cue ONLY on hard/cluttered prefixes.
            # - Mid-tier 6-series models (6.2-sol, 6-sol, 6-astra) start at raw_minimal on easy scenes
            #   and structured_goal_cue on moderate/hard scenes so intent stays crystal clear.
            # - Lightweight/downgraded models always get structured_goal_cue upfront.
            if m_tier == "frontier":
                if amb.difficulty_level == "easy":
                    chosen = "zero_language"
                elif amb.difficulty_level == "moderate":
                    chosen = "raw_minimal"
                else:
                    chosen = "structured_goal_cue"
            elif m_tier == "mid_tier":
                chosen = "raw_minimal" if amb.difficulty_level == "easy" else "structured_goal_cue"
            else:
                chosen = "structured_goal_cue"
            rationale = (
                f"Selective routing: model_tier={m_tier} + prefix_difficulty={amb.difficulty_level} "
                f"(ambiguity={amb.ambiguity_score:.2f}) -> {chosen}."
            )

        text = self._pick_text(chosen, prompt_tiers, fallback_intent)
        wc = len(text.split()) if text else 0
        return PromptRoutingDecision(
            model_name=model_name,
            model_tier=m_tier,
            initial_prompt_tier=chosen,
            initial_prompt_text=text,
            initial_word_count=wc,
            ambiguity=amb,
            rationale=rationale,
        )

    def maybe_escalate_round2(
        self,
        decision: PromptRoutingDecision,
        *,
        round1_rec: dict[str, Any],
        prompt_tiers: dict[str, str],
        fallback_intent: str = "",
    ) -> tuple[PromptRoutingDecision, str | None]:
        """Escalate prompt granularity by 1 step on Round 2 ONLY if Round 1 failed solvability/DR or grounding."""
        if not self.allow_round2_escalation or self.policy == "fixed_zero":
            return decision, None
        cur_idx = _TIER_ORDER.index(decision.initial_prompt_tier)
        if cur_idx >= len(_TIER_ORDER) - 1:
            return decision, None

        reasons: list[str] = []
        if not bool(round1_rec.get("autonomous_task_success", False)):
            reasons.append("round1_autonomous_task_failed")
        if not bool(round1_rec.get("rl_ready", False)):
            reasons.append("round1_rl_readiness_failed")
        dr = round1_rec.get("dr_robustness_rate")
        if dr is not None and float(dr) < 0.67:
            reasons.append(f"round1_low_dr({float(dr):.2f})")
        edge_c = round1_rec.get("prefix_edge_corr")
        if edge_c is not None and float(edge_c) < 0.14:
            reasons.append(f"round1_low_prefix_edge_corr({float(edge_c):.3f})")
        if float(round1_rec.get("prefix_color_corr", 1.0)) < 0.87:
            reasons.append(f"round1_low_color_corr({float(round1_rec.get('prefix_color_corr', 0.0)):.3f})")

        if not reasons:
            return decision, None

        next_tier = _TIER_ORDER[cur_idx + 1]
        next_text = self._pick_text(next_tier, prompt_tiers, fallback_intent)
        if not next_text:
            return decision, None

        updated = decision.model_copy(
            update={
                "escalated_round2": True,
                "escalated_prompt_tier": next_tier,
                "escalated_prompt_text": next_text,
                "escalation_reasons": reasons,
            }
        )
        escalation_msg = (
            f"ADAPTIVE GOAL CLARIFICATION (Round-2 selective escalation from '{decision.initial_prompt_tier}' -> '{next_tier}' "
            f"triggered by {reasons}):\n"
            f"CLARIFIED_TASK_GOAL: {next_text}\n"
            "Align your task_program, target object, and scene layout cleanly to satisfy this clarified goal."
        )
        return updated, escalation_msg
