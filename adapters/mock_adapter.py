"""Zero-cost fixture mock adapter simulating Round-1 faults and Round-2 repairs."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from adapters.base import AdapterResponse, ModelProviderAdapter, extract_message_text
from benchmarks.loader import TaskSpec, load_all_tasks, load_selection_tasks
from benchmarks.video_tasks import VideoTaskSpec, load_intent20_video_tasks
from ewr.serialization import ewr_to_json
from ewr.video_bridge import build_ewr_from_video_task_spec
from sim.templates import build_ewr_from_task_spec


class FixtureMockAdapter(ModelProviderAdapter):
    """Deterministic local mock adapter for both text and real-video-prefix Harness loops."""

    def __init__(
        self,
        tasks: list[TaskSpec] | None = None,
        *,
        video_tasks: list[VideoTaskSpec] | None = None,
        max_cost_usd: float = 1.0,
    ) -> None:
        super().__init__(max_cost_usd=max_cost_usd)
        if tasks is not None:
            loaded = tasks
        else:
            loaded = load_all_tasks() + load_selection_tasks(include_hidden=True)
        self._tasks_by_id: dict[str, TaskSpec] = {t.task_id: t for t in loaded}
        loaded_video = video_tasks if video_tasks is not None else load_intent20_video_tasks()
        self._video_tasks_by_id: dict[str, VideoTaskSpec] = {t.task_id: t for t in loaded_video}

    @staticmethod
    def _extract_task_id(messages: list[dict[str, Any]]) -> str:
        for msg in messages:
            text = extract_message_text(msg.get("content", ""))
            match = re.search(r"TASK_ID:\s*([A-Za-z0-9_\-]+)", text)
            if match:
                return match.group(1)
        raise ValueError("Could not locate TASK_ID in adapter messages")

    @staticmethod
    def _has_diagnostic_feedback(messages: list[dict[str, Any]]) -> bool:
        return any(
            "VALIDATION_DIAGNOSTIC:" in extract_message_text(m.get("content", ""))
            for m in messages
        )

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
        has_feedback = self._has_diagnostic_feedback(messages)

        if task_id in self._video_tasks_by_id:
            vspec = self._video_tasks_by_id[task_id]
            video_faults = {"video_fix_clipping", "video_fix_unreachable"}
            repaired = has_feedback or (vspec.category not in video_faults)
            ewr = build_ewr_from_video_task_spec(vspec, repaired=repaired)
            raw_json = ewr_to_json(ewr)
            parsed = json.loads(raw_json)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return AdapterResponse(
                content=raw_json,
                parsed_json=parsed,
                model="fixture-mock-video-v1",
                prompt_tokens=0,
                completion_tokens=0,
                cost_usd=0.0,
                cached=False,
                latency_ms=elapsed_ms,
                metadata={"role": role, "task_id": task_id, "repaired": repaired, "mode": "video-intent"},
            )

        if task_id not in self._tasks_by_id:
            raise KeyError(f"Unknown task_id '{task_id}' in FixtureMockAdapter")

        spec = self._tasks_by_id[task_id]

        # Round 1 on fault categories returns faulty EWR/JSON; Round 2+ returns repaired EWR.
        fault_categories = {
            "fix_clipping",
            "fix_unreachable",
            "fix_invalid_physics",
            "fix_handle_out",
            "fix_obs_leakage",
            "fix_trivial_goal",
        }
        repaired = has_feedback or (spec.category not in fault_categories)
        ewr = build_ewr_from_task_spec(spec, repaired=repaired)
        raw_json = ewr_to_json(ewr)
        parsed = json.loads(raw_json)

        if not repaired:
            if spec.category == "fix_invalid_physics":
                overrides = spec.physics_overrides or {}
                parsed["entities"]["objects"][0]["mass"] = overrides.get("faulty_mass", -0.2)
                parsed["entities"]["objects"][0]["friction"] = overrides.get(
                    "faulty_friction", [3.5, 0.01, 0.001]
                )
                raw_json = json.dumps(parsed, indent=2)
            elif spec.category == "fix_obs_leakage":
                if "is_success" not in parsed["observation"]["fields"]:
                    parsed["observation"]["fields"].append("is_success")
                raw_json = json.dumps(parsed, indent=2)

        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return AdapterResponse(
            content=raw_json,
            parsed_json=parsed,
            model="fixture-mock-v0",
            prompt_tokens=0,
            completion_tokens=0,
            cost_usd=0.0,
            cached=False,
            latency_ms=elapsed_ms,
            metadata={"role": role, "task_id": task_id, "repaired": repaired},
        )
