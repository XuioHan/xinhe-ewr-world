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
