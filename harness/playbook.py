"""Playbook skill & error-experience persistence (playbook.json) with JSON Diff rule extraction."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from validators.types import ErrorCategory

PlaybookRetrievalMode = Literal["none", "task_local", "cross_task"]


class PlaybookEntry(BaseModel):
    id: str
    category: ErrorCategory
    template: str
    symptom: str
    fix_pattern: str
    diff_fields: list[str] = Field(default_factory=list)
    change_summary: str = ""
    rule_text: str = ""
    hits: int = 1
    created_at: str
    updated_at: str


class PlaybookDocument(BaseModel):
    version: int = 1
    entries: list[PlaybookEntry] = Field(default_factory=list)


def _parse_json_obj(raw: dict[str, Any] | str) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    try:
        loaded = json.loads(raw)
        return loaded if isinstance(loaded, dict) else None
    except Exception:
        return None


def _diff_recursive(
    before: Any, after: Any, prefix: str, out: list[dict[str, Any]]
) -> None:
    if isinstance(before, dict) and isinstance(after, dict):
        all_keys = sorted(set(before.keys()) | set(after.keys()))
        for k in all_keys:
            path = f"{prefix}.{k}" if prefix else str(k)
            if k not in before:
                out.append({"path": path, "before": None, "after": after[k], "direction": "added"})
            elif k not in after:
                out.append({"path": path, "before": before[k], "after": None, "direction": "removed"})
            else:
                _diff_recursive(before[k], after[k], path, out)
        return

    if isinstance(before, (list, tuple)) and isinstance(after, (list, tuple)):
        if len(before) != len(after):
            removed = [x for x in before if x not in after]
            added = [x for x in after if x not in before]
            out.append(
                {
                    "path": prefix or "root",
                    "before": before,
                    "after": after,
                    "direction": "list_changed",
                    "added": added,
                    "removed": removed,
                }
            )
            return
        for idx, (b_item, a_item) in enumerate(zip(before, after)):
            _diff_recursive(b_item, a_item, f"{prefix}[{idx}]", out)
        return

    if before != after:
        if isinstance(before, (int, float)) and isinstance(after, (int, float)) and not isinstance(before, bool) and not isinstance(after, bool):
            direction = "increased" if after > before else "decreased"
        else:
            direction = "replaced"
        out.append(
            {
                "path": prefix or "root",
                "before": before,
                "after": after,
                "direction": direction,
            }
        )


def extract_repair_rule(
    failed_ewr: dict[str, Any] | str,
    fixed_ewr: dict[str, Any] | str,
    error_category: ErrorCategory,
    task_type: str,
) -> dict[str, Any]:
    """Extract structured JSON diff fields and a transferable repair rule."""
    before_obj = _parse_json_obj(failed_ewr)
    after_obj = _parse_json_obj(fixed_ewr)
    if before_obj is None or after_obj is None:
        return {
            "diff_fields": [],
            "changes": [],
            "change_summary": "unparseable_or_non_dict_input",
            "rule_text": f"[{error_category}|{task_type}] Repair invalid JSON/EWR output to satisfy schema.",
        }

    changes: list[dict[str, Any]] = []
    _diff_recursive(before_obj, after_obj, "", changes)
    diff_fields = sorted({c["path"] for c in changes})

    parts: list[str] = []
    for c in changes[:4]:
        if c["direction"] == "list_changed":
            parts.append(
                f"{c['path']} (removed={c.get('removed', [])}, added={c.get('added', [])})"
            )
        else:
            parts.append(f"{c['path']}: {c['before']} -> {c['after']} ({c['direction']})")

    change_summary = "; ".join(parts) if parts else "no_structural_diff"
    rule_text = (
        f"[{error_category} | {task_type}] When '{error_category}' occurs, adjust "
        f"{', '.join(diff_fields[:4]) or 'target fields'}: {change_summary}."
    )
    return {
        "diff_fields": diff_fields,
        "changes": changes,
        "change_summary": change_summary,
        "rule_text": rule_text,
    }


class PlaybookStore:
    """Persistent JSON playbook storing diagnosed failure -> repair lessons."""

    def __init__(self, path: Path | str = "playbook.json") -> None:
        self.path = Path(path)
        self.doc = self._load()

    def _load(self) -> PlaybookDocument:
        if not self.path.exists():
            return PlaybookDocument()
        text = self.path.read_text(encoding="utf-8").strip()
        if not text:
            return PlaybookDocument()
        return PlaybookDocument.model_validate_json(text)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(self.doc.model_dump_json(indent=2), encoding="utf-8")

    def retrieve(
        self,
        template: str,
        category: ErrorCategory | None = None,
        *,
        retrieval_mode: PlaybookRetrievalMode = "task_local",
        limit: int = 5,
    ) -> list[PlaybookEntry]:
        if retrieval_mode == "none":
            return []
        if retrieval_mode == "task_local":
            matches = [
                e
                for e in self.doc.entries
                if e.template == template and (category is None or e.category == category)
            ]
            matches.sort(key=lambda e: e.hits, reverse=True)
            return matches[:limit]
        if retrieval_mode == "cross_task":
            matches = [
                e
                for e in self.doc.entries
                if category is None or e.category == category
            ]
            matches.sort(
                key=lambda e: (1 if e.rule_text else 0, e.hits),
                reverse=True,
            )
            return matches[:limit]
        raise ValueError(
            f"Unsupported retrieval_mode '{retrieval_mode}'; expected 'none', 'task_local', or 'cross_task'"
        )

    def record_experience(
        self,
        category: ErrorCategory,
        template: str,
        symptom: str,
        fix_pattern: str,
        *,
        diff_fields: list[str] | None = None,
        change_summary: str = "",
        rule_text: str = "",
    ) -> PlaybookEntry:
        now = datetime.now(timezone.utc).isoformat()
        for entry in self.doc.entries:
            if (
                entry.category == category
                and entry.template == template
                and entry.symptom == symptom
            ):
                entry.hits += 1
                entry.fix_pattern = fix_pattern
                if diff_fields:
                    entry.diff_fields = list(diff_fields)
                if change_summary:
                    entry.change_summary = change_summary
                if rule_text:
                    entry.rule_text = rule_text
                entry.updated_at = now
                self.save()
                return entry

        new_entry = PlaybookEntry(
            id=f"pb_{len(self.doc.entries) + 1:04d}",
            category=category,
            template=template,
            symptom=symptom,
            fix_pattern=fix_pattern,
            diff_fields=list(diff_fields or []),
            change_summary=change_summary,
            rule_text=rule_text,
            hits=1,
            created_at=now,
            updated_at=now,
        )
        self.doc.entries.append(new_entry)
        self.save()
        return new_entry

    @staticmethod
    def format_prompt_context(entries: list[PlaybookEntry]) -> str:
        if not entries:
            return "None yet."
        lines = []
        for e in entries:
            extra = f" | Rule: {e.rule_text}" if e.rule_text else ""
            lines.append(
                f"- [{e.category} | {e.template}] Symptom: {e.symptom} -> Fix: {e.fix_pattern}{extra}"
            )
        return "\n".join(lines)

    def compile_task_skills(
        self,
        *,
        templates: list[str] | None = None,
        verified_params_by_template: dict[str, list[str]] | None = None,
        step_costs_by_template: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, TaskSkillDocument]:
        """Compile Playbook entries into structured 5-section TaskSkillDocuments."""
        all_templates = templates or sorted(
            {e.template for e in self.doc.entries}
            | set((verified_params_by_template or {}).keys())
            | set((step_costs_by_template or {}).keys())
            | {"push"}
        )
        docs: dict[str, TaskSkillDocument] = {}
        for tmpl in all_templates:
            entries = [e for e in self.doc.entries if e.template == tmpl]
            entries.sort(key=lambda e: e.hits, reverse=True)
            vparams = list((verified_params_by_template or {}).get(tmpl, []))
            if not vparams:
                vparams = [
                    "goal_tolerance: 0.035..0.045m (non-trivial displacement >= 0.08m)",
                    "dynamics.timestep: 0.002s, frame_skip: 10, integrator: implicitfast",
                    "tabletop penetration ceiling: <= 0.002m",
                ]
            cost_info = (step_costs_by_template or {}).get(tmpl, {})
            typical_costs = [
                f"mean_rounds: {cost_info.get('mean_rounds', '1.0-2.0')}",
                f"mean_calls_per_task: {cost_info.get('mean_calls_per_task', '1-2')}",
                f"mean_tokens_per_task: {cost_info.get('mean_tokens_per_task', 'n/a (offline mock)')}",
                f"mean_cost_usd_per_task: {cost_info.get('mean_cost_usd_per_task', 0.0)}",
            ]
            failure_lines = [
                (
                    f"[{e.category}] (hits={e.hits}) Symptom: {e.symptom} | "
                    f"Fix: {e.fix_pattern}"
                    + (f" | Rule: {e.rule_text}" if e.rule_text else "")
                )
                for e in entries
            ]
            if not failure_lines:
                failure_lines = ["No recorded failures yet for this task family."]

            docs[tmpl] = TaskSkillDocument(
                template=tmpl,
                judging=[
                    "All 7 validation layers pass (program, state, geometry, dynamics, replay, reward, solvability).",
                    "Deterministic replay error < 1e-12 across seeds.",
                    "Zero forbidden observation fields (object_id, world_template_id, is_success, source_video, video_id, intent_prompt).",
                ],
                flow=[
                    "1. Ground scene geometry and initial pose strictly from prefix frames (no future frames).",
                    "2. Infer target task family and goal direction from concise intent prompt.",
                    "3. Emit valid 6-field EWR JSON and compile to MuJoCo MJCF.",
                    "4. Run 7-layer sandbox validator; apply targeted local JSON diff repair on failure.",
                ],
                verified_parameters=vparams,
                common_failures_and_fixes=failure_lines,
                typical_step_costs=typical_costs,
            )
        return docs

    def export_task_skills_markdown(
        self,
        output_dir: Path | str,
        *,
        templates: list[str] | None = None,
        verified_params_by_template: dict[str, list[str]] | None = None,
        step_costs_by_template: dict[str, dict[str, Any]] | None = None,
    ) -> list[Path]:
        """Export 5-section Task Skills as readable Markdown files."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        docs = self.compile_task_skills(
            templates=templates,
            verified_params_by_template=verified_params_by_template,
            step_costs_by_template=step_costs_by_template,
        )
        paths: list[Path] = []
        for tmpl, doc in sorted(docs.items()):
            md_path = out_dir / f"{tmpl}.md"
            md_path.write_text(doc.to_markdown(), encoding="utf-8")
            paths.append(md_path)
        return paths


class TaskSkillDocument(BaseModel):
    """Structured 5-section Task Skill compiled from verified RSI experience."""

    template: str
    judging: list[str] = Field(default_factory=list)
    flow: list[str] = Field(default_factory=list)
    verified_parameters: list[str] = Field(default_factory=list)
    common_failures_and_fixes: list[str] = Field(default_factory=list)
    typical_step_costs: list[str] = Field(default_factory=list)

    def to_markdown(self) -> str:
        def _bullets(items: list[str]) -> str:
            return "\n".join(f"- {x}" for x in items) if items else "- (none)"

        return (
            f"# Task Skill: `{self.template}`\n\n"
            f"## Judging\n{_bullets(self.judging)}\n\n"
            f"## Flow\n{_bullets(self.flow)}\n\n"
            f"## Verified parameters\n{_bullets(self.verified_parameters)}\n\n"
            f"## Common failures and fixes\n{_bullets(self.common_failures_and_fixes)}\n\n"
            f"## Typical step costs\n{_bullets(self.typical_step_costs)}\n"
        )


class HarnessRunArchive:
    """Unified run archive under harness_runs/<run_id>/ for Meta-Harness consumption."""

    def __init__(self, run_dir: Path | str) -> None:
        self.run_dir = Path(run_dir)
        self.tasks_dir = self.run_dir / "tasks"
        self.skills_dir = self.run_dir / "skills"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.tasks_dir.mkdir(parents=True, exist_ok=True)
        self.skills_dir.mkdir(parents=True, exist_ok=True)

    def write_candidate_config(self, config: dict[str, Any]) -> Path:
        p = self.run_dir / "candidate_config.json"
        p.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    def record_round(
        self,
        task_id: str,
        round_idx: int,
        *,
        candidate_content: str,
        diagnostic: dict[str, Any],
        diff_info: dict[str, Any] | None = None,
    ) -> None:
        tdir = self.tasks_dir / task_id
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / f"round_{round_idx}_candidate.json").write_text(
            json.dumps({"task_id": task_id, "round": round_idx, "content": candidate_content}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (tdir / f"round_{round_idx}_diagnostic.json").write_text(
            json.dumps(diagnostic, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if diff_info is not None:
            (tdir / f"round_{round_idx}_diff.json").write_text(
                json.dumps(diff_info, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    def write_budget_usage(self, budget: dict[str, Any]) -> Path:
        p = self.run_dir / "budget_usage.json"
        p.write_text(json.dumps(budget, indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    def write_final_scores(self, scores: dict[str, Any]) -> Path:
        p = self.run_dir / "final_scores.json"
        p.write_text(json.dumps(scores, indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    def export_skills(
        self,
        playbook: PlaybookStore,
        *,
        templates: list[str] | None = None,
        verified_params_by_template: dict[str, list[str]] | None = None,
        step_costs_by_template: dict[str, dict[str, Any]] | None = None,
    ) -> list[Path]:
        return playbook.export_task_skills_markdown(
            self.skills_dir,
            templates=templates,
            verified_params_by_template=verified_params_by_template,
            step_costs_by_template=step_costs_by_template,
        )


def load_run_archive(run_dir: Path | str) -> dict[str, Any]:
    """Unified reader interface returning all archived artifacts for a single run."""
    root = Path(run_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Harness run archive directory not found: {root}")

    def _read_json(name: str) -> dict[str, Any] | None:
        p = root / name
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    task_rounds: dict[str, list[str]] = {}
    tdir = root / "tasks"
    if tdir.is_dir():
        for sub in sorted(p for p in tdir.iterdir() if p.is_dir()):
            task_rounds[sub.name] = sorted(f.name for f in sub.glob("*.json"))

    skills_dir = root / "skills"
    skill_files = sorted(str(p) for p in skills_dir.glob("*.md")) if skills_dir.is_dir() else []

    return {
        "run_id": root.name,
        "run_dir": str(root),
        "candidate_config": _read_json("candidate_config.json"),
        "budget_usage": _read_json("budget_usage.json"),
        "final_scores": _read_json("final_scores.json"),
        "task_artifacts": task_rounds,
        "skill_files": skill_files,
    }


def list_run_archives(runs_root: Path | str = "harness_runs") -> list[dict[str, Any]]:
    """List all archived harness runs under runs_root."""
    root = Path(runs_root)
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        if (sub / "final_scores.json").is_file() or (sub / "candidate_config.json").is_file():
            out.append(load_run_archive(sub))
    return out
