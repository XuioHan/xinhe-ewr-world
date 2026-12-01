"""Playbook skill & error-experience persistence (playbook.json)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from validators.types import ErrorCategory


class PlaybookEntry(BaseModel):
    id: str
    category: ErrorCategory
    template: str
    symptom: str
    fix_pattern: str
    hits: int = 1
    created_at: str
    updated_at: str


class PlaybookDocument(BaseModel):
    version: int = 1
    entries: list[PlaybookEntry] = Field(default_factory=list)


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
        limit: int = 5,
    ) -> list[PlaybookEntry]:
        matches = [
            e
            for e in self.doc.entries
            if e.template == template and (category is None or e.category == category)
        ]
        matches.sort(key=lambda e: e.hits, reverse=True)
        return matches[:limit]

    def record_experience(
        self,
        category: ErrorCategory,
        template: str,
        symptom: str,
        fix_pattern: str,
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
                entry.updated_at = now
                self.save()
                return entry

        new_entry = PlaybookEntry(
            id=f"pb_{len(self.doc.entries) + 1:04d}",
            category=category,
            template=template,
            symptom=symptom,
            fix_pattern=fix_pattern,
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
            lines.append(
                f"- [{e.category} | {e.template}] Symptom: {e.symptom} -> Fix: {e.fix_pattern}"
            )
        return "\n".join(lines)
