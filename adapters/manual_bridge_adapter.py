"""Zero-cost manual bridge adapter for exporting prompts and importing web LLM responses."""

from __future__ import annotations

import base64
import json
import re
import time
from pathlib import Path
from typing import Any

from adapters.base import AdapterResponse, ModelProviderAdapter, extract_message_text
from adapters.json_utils import extract_json_text


class ManualBridgeAdapter(ModelProviderAdapter):
    """Exports structured prompts to disk and ingests manual or pre-staged JSON replies."""

    def __init__(
        self,
        *,
        prompt_dir: Path | str = ".cache/manual_bridge",
        responses_dir: Path | str | None = None,
        responses_map: dict[str, str | Path] | None = None,
        max_cost_usd: float = 1.0,
    ) -> None:
        super().__init__(max_cost_usd=max_cost_usd)
        self.prompt_dir = Path(prompt_dir)
        self.prompt_dir.mkdir(parents=True, exist_ok=True)
        self.responses_dir = Path(responses_dir) if responses_dir is not None else None
        self.responses_map = dict(responses_map) if responses_map is not None else {}

    @staticmethod
    def _extract_task_id(messages: list[dict[str, Any]]) -> str:
        for msg in messages:
            text = extract_message_text(msg.get("content", ""))
            match = re.search(r"TASK_ID:\s*([A-Za-z0-9_\-]+)", text)
            if match:
                return match.group(1)
        return "unknown_task"

    @staticmethod
    def _infer_round(messages: list[dict[str, Any]]) -> int:
        diag_count = sum(
            1
            for m in messages
            if "VALIDATION_DIAGNOSTIC:" in extract_message_text(m.get("content", ""))
        )
        return diag_count + 1

    def _format_content_for_markdown(
        self, task_id: str, round_num: int, content: Any
    ) -> str:
        if isinstance(content, str):
            return content
        if not isinstance(content, list):
            return str(content)
        parts: list[str] = []
        img_idx = 0
        for item in content:
            if not isinstance(item, dict):
                parts.append(str(item))
                continue
            item_type = item.get("type")
            if item_type == "text":
                parts.append(str(item.get("text", "")))
            elif item_type == "image_url":
                url = str((item.get("image_url") or {}).get("url", ""))
                img_idx += 1
                if url.startswith("data:image/") and ";base64," in url:
                    header, b64 = url.split(";base64,", 1)
                    ext = "png" if "png" in header.lower() else "jpg"
                    img_name = f"{task_id}_round{round_num}_frame_{img_idx:02d}.{ext}"
                    img_path = self.prompt_dir / img_name
                    img_path.write_bytes(base64.b64decode(b64))
                    parts.append(f"![frame {img_idx}]({img_name})")
                else:
                    parts.append(f"[Image URL: {url}]")
        return "\n\n".join(parts)

    def _export_prompt_markdown(
        self,
        task_id: str,
        round_num: int,
        role: str,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any] | None,
    ) -> Path:
        out_path = self.prompt_dir / f"{task_id}_round{round_num}_prompt.md"
        sections = [f"# Manual Bridge Prompt ({task_id} | round={round_num} | role={role})\n"]
        for i, msg in enumerate(messages, start=1):
            rendered = self._format_content_for_markdown(task_id, round_num, msg.get("content", ""))
            sections.append(f"## Message {i} ({msg.get('role', 'user')})\n\n{rendered}\n")
        if json_schema is not None:
            sections.append(
                "## JSON Schema\n\n```json\n"
                + json.dumps(json_schema, indent=2, ensure_ascii=False)
                + "\n```\n"
            )
        out_path.write_text("\n".join(sections), encoding="utf-8")
        return out_path

    def _resolve_non_interactive(self, task_id: str, round_num: int) -> str | None:
        round_key = f"{task_id}_round{round_num}"
        for key in (round_key, task_id):
            if key in self.responses_map:
                val = self.responses_map[key]
                if isinstance(val, Path):
                    return val.read_text(encoding="utf-8")
                candidate_path = Path(val)
                if not val.lstrip().startswith(("{", "```")) and candidate_path.exists():
                    return candidate_path.read_text(encoding="utf-8")
                return val

        if self.responses_dir is not None:
            for name in (
                f"{round_key}.json",
                f"{round_key}.txt",
                f"{round_key}.md",
                f"{task_id}.json",
                f"{task_id}.txt",
            ):
                p = self.responses_dir / name
                if p.exists():
                    return p.read_text(encoding="utf-8")
        return None

    @staticmethod
    def _read_interactive_response(prompt_path: Path) -> str:
        print(f"\n[ManualBridge] Prompt exported to: {prompt_path}")
        print(
            "[ManualBridge] Enter a reply file path, OR paste JSON/Markdown and finish with a line containing only 'EOF':"
        )
        first_line = input().rstrip("\r\n")
        stripped = first_line.strip()
        if stripped and not stripped.startswith(("{", "```")) and Path(stripped).exists():
            return Path(stripped).read_text(encoding="utf-8")

        lines = [] if stripped == "EOF" else [first_line]
        if stripped != "EOF":
            while True:
                line = input().rstrip("\r\n")
                if line.strip() == "EOF":
                    break
                lines.append(line)
        return "\n".join(lines)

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
        start = time.perf_counter()
        self.check_budget(budget_cap)

        task_id = self._extract_task_id(messages)
        round_num = self._infer_round(messages)
        prompt_path = self._export_prompt_markdown(task_id, round_num, role, messages, json_schema)

        raw_reply = self._resolve_non_interactive(task_id, round_num)
        if raw_reply is None:
            raw_reply = self._read_interactive_response(prompt_path)

        cleaned = extract_json_text(raw_reply)
        parsed: dict[str, Any] | None = None
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                parsed = obj
        except json.JSONDecodeError:
            parsed = None

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return AdapterResponse(
            content=cleaned,
            parsed_json=parsed,
            model="manual-bridge-v0",
            prompt_tokens=0,
            completion_tokens=0,
            cost_usd=0.0,
            cached=False,
            latency_ms=elapsed_ms,
            metadata={
                "role": role,
                "task_id": task_id,
                "round": round_num,
                "prompt_path": str(prompt_path),
            },
        )
