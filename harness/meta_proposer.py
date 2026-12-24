"""Meta-Harness experience aggregator and structured H_t -> H_{t+1} proposal brief generator."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from harness.playbook import PlaybookStore, list_run_archives


class ArchivedRunRanking(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    run_dir: str
    adapter: str
    playbook_mode: str
    strategy: str
    valid_world_rate: float
    pass_at_1: float
    avg_rounds: float
    total_calls: int
    total_tokens: int
    total_cost_usd: float
    composite_score: float


class MetaProposalBrief(BaseModel):
    """Structured prompt-ready summary consumed by a Meta-Harness proposer LLM."""

    model_config = ConfigDict(extra="forbid")

    runs_scanned: int
    ranked_runs: list[ArchivedRunRanking] = Field(default_factory=list)
    best_run_id: str | None = None
    failure_category_counts: dict[str, int] = Field(default_factory=dict)
    recommended_hypotheses: list[str] = Field(default_factory=list)
    consolidated_skill_files: list[str] = Field(default_factory=list)


def aggregate_harness_runs(
    runs_root: Path | str = "harness_runs",
    *,
    output_dir: Path | str | None = None,
) -> MetaProposalBrief:
    """Scan all archived runs under runs_root, rank candidates, and synthesize Meta-Harness brief."""
    archives = list_run_archives(runs_root)
    rankings: list[ArchivedRunRanking] = []
    failure_counts: Counter[str] = Counter()
    merged_playbook_entries: list[dict[str, Any]] = []

    for arch in archives:
        scores = arch.get("final_scores") or {}
        cfg = arch.get("candidate_config") or {}
        budget = arch.get("budget_usage") or {}
        if not scores:
            continue

        vrate = float(scores.get("valid_world_rate", 0.0))
        p1 = float(scores.get("pass_at_1", 0.0))
        avg_r = float(scores.get("avg_rounds", 1.0))
        calls = int(budget.get("calls", 0))
        tokens = int(budget.get("total_tokens", 0))
        cost = float(budget.get("total_cost_usd", scores.get("total_cost_usd", 0.0)))

        # Composite score rewards valid rate & pass@1 while penalizing rounds and USD cost.
        composite = 0.60 * vrate + 0.30 * p1 - 0.05 * max(0.0, avg_r - 1.0) - 0.05 * min(cost, 1.0)
        rankings.append(
            ArchivedRunRanking(
                run_id=str(arch["run_id"]),
                run_dir=str(arch["run_dir"]),
                adapter=str(scores.get("adapter", cfg.get("adapter", "unknown"))),
                playbook_mode=str(scores.get("playbook_mode", cfg.get("playbook_mode", "unknown"))),
                strategy=str(scores.get("strategy", cfg.get("strategy", "unknown"))),
                valid_world_rate=vrate,
                pass_at_1=p1,
                avg_rounds=avg_r,
                total_calls=calls,
                total_tokens=tokens,
                total_cost_usd=cost,
                composite_score=round(composite, 6),
            )
        )

        for r in scores.get("results", []):
            for cat in r.get("error_categories", []):
                failure_counts[str(cat)] += 1

        pb_file = Path(arch["run_dir"]) / "playbook.json"
        if pb_file.is_file():
            try:
                pb_raw = json.loads(pb_file.read_text(encoding="utf-8"))
                merged_playbook_entries.extend(pb_raw.get("entries", []))
            except Exception:
                pass

    rankings.sort(key=lambda r: (r.composite_score, r.valid_world_rate, -r.total_cost_usd), reverse=True)

    hypotheses: list[str] = []
    if failure_counts:
        top_cat, top_n = failure_counts.most_common(1)[0]
        hypotheses.append(
            f"Prioritize pre-check prompt hints for top failure category '{top_cat}' ({top_n} occurrences)."
        )
    if rankings:
        best = rankings[0]
        hypotheses.append(
            f"Anchor H_{{t+1}} candidate on top-ranked run '{best.run_id}' "
            f"(playbook_mode={best.playbook_mode}, strategy={best.strategy}, valid_rate={best.valid_world_rate:.1%})."
        )
    hypotheses.append(
        "Keep validator SHA-256 frozen and evaluate H_{t+1} via scripts/eval_frozen_harness_ab.py under identical call/token/USD budgets."
    )

    skill_files: list[str] = []
    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        merged_pb = PlaybookStore(out_path / "merged_playbook.json")
        for ent in merged_playbook_entries:
            merged_pb.record_experience(
                category=ent["category"],
                template=ent["template"],
                symptom=ent["symptom"],
                fix_pattern=ent["fix_pattern"],
                diff_fields=ent.get("diff_fields", []),
                change_summary=ent.get("change_summary", ""),
                rule_text=ent.get("rule_text", ""),
            )
        exported = merged_pb.export_task_skills_markdown(out_path / "skills")
        skill_files = [str(p) for p in exported]

    brief = MetaProposalBrief(
        runs_scanned=len(archives),
        ranked_runs=rankings,
        best_run_id=rankings[0].run_id if rankings else None,
        failure_category_counts=dict(failure_counts),
        recommended_hypotheses=hypotheses,
        consolidated_skill_files=skill_files,
    )

    if output_dir is not None:
        out_path = Path(output_dir)
        (out_path / "meta_proposal_brief.json").write_text(
            brief.model_dump_json(indent=2), encoding="utf-8"
        )
        (out_path / "meta_proposal_brief.md").write_text(
            render_meta_brief_markdown(brief), encoding="utf-8"
        )

    return brief


def render_meta_brief_markdown(brief: MetaProposalBrief) -> str:
    lines = [
        "# Meta-Harness Experience Aggregation & Proposal Brief",
        "",
        f"- **Archived runs scanned**: `{brief.runs_scanned}`",
        f"- **Top-ranked run**: `{brief.best_run_id or 'none'}`",
        f"- **Failure category counts**: `{brief.failure_category_counts or {}}`",
        "",
        "## Candidate Run Leaderboard",
        "",
        "| Run ID | Adapter | Playbook | Strategy | Valid Rate | Pass@1 | Avg Rounds | Calls | Cost (USD) | Score |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in brief.ranked_runs:
        lines.append(
            f"| `{r.run_id}` | `{r.adapter}` | `{r.playbook_mode}` | `{r.strategy}` | "
            f"{r.valid_world_rate:.1%} | {r.pass_at_1:.1%} | {r.avg_rounds:.2f} | "
            f"{r.total_calls} | ${r.total_cost_usd:.4f} | {r.composite_score:.4f} |"
        )
    lines.extend(["", "## Recommended $H_{t+1}$ Hypotheses", ""])
    for h in brief.recommended_hypotheses:
        lines.append(f"- {h}")
    return "\n".join(lines) + "\n"
