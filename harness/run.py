"""Harness v0 main loop and CLI: task -> playbook -> generate -> 7-layer sandbox -> repair -> world_bank."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from adapters.base import BudgetExceededError, ModelProviderAdapter
from adapters.mock_adapter import FixtureMockAdapter
from adapters.openai_adapter import OpenAICompatibleAdapter
from benchmarks.loader import TaskSpec, load_all_tasks
from ewr.serialization import ewr_from_json, ewr_json_schema
from harness.playbook import PlaybookStore
from harness.sandbox import run_validation_sandbox
from harness.world_bank import WorldBank
from sim.compiler import compile_ewr_to_mjcf
from validators.types import ValidationReport


class TaskRunResult(BaseModel):
    task_id: str
    template: str
    passed: bool
    rounds_used: int
    repaired: bool
    error_categories: list[str] = Field(default_factory=list)
    cost_usd: float = 0.0
    world_dir: str | None = None
    playbook_entry_id: str | None = None


class HarnessResult(BaseModel):
    adapter: str
    prompt_mode: Literal["structured", "natural"] = "structured"
    total_tasks: int
    passed_tasks: int
    pass_at_1: float
    repair_success_rate: float
    total_cost_usd: float
    results: list[TaskRunResult] = Field(default_factory=list)


def _build_initial_messages(
    spec: TaskSpec,
    playbook_context: str,
    prompt_mode: Literal["structured", "natural"] = "structured",
) -> list[dict[str, str]]:
    system_prompt = (
        "You are an expert MuJoCo EWR (Executable World Representation) world generator. "
        "Output ONLY valid JSON conforming strictly to the 6-field EWR schema "
        "(entities, relations, dynamics, task, observation, randomization). "
        "Never include forbidden observation leakage fields (object_id, world_template_id, is_success)."
    )
    if prompt_mode == "natural":
        user_prompt = (
            f"TASK_ID: {spec.task_id}\n"
            f"TEMPLATE: {spec.template}\n"
            f"CATEGORY: {spec.category}\n"
            f"DESCRIPTION: {spec.description}\n"
            f"WORKSPACE_MIN: {spec.workspace_min}\n"
            f"WORKSPACE_MAX: {spec.workspace_max}\n"
            f"MAX_STEPS: {spec.max_steps}\n"
            f"PLAYBOOK_LESSONS:\n{playbook_context}"
        )
    elif prompt_mode == "structured":
        user_prompt = (
            f"TASK_ID: {spec.task_id}\n"
            f"TEMPLATE: {spec.template}\n"
            f"CATEGORY: {spec.category}\n"
            f"DESCRIPTION: {spec.description}\n"
            f"TARGET_ENTITY: {spec.target_entity}\n"
            f"INIT_POS: {spec.init_pos}\n"
            f"GOAL_POS: {spec.goal_pos}\n"
            f"GOAL_JOINT_POS: {spec.goal_joint_pos}\n"
            f"GOAL_TOLERANCE: {spec.goal_tolerance}\n"
            f"MAX_STEPS: {spec.max_steps}\n"
            f"WORKSPACE_MIN: {spec.workspace_min}\n"
            f"WORKSPACE_MAX: {spec.workspace_max}\n"
            f"PLAYBOOK_LESSONS:\n{playbook_context}"
        )
    else:
        raise ValueError(f"Unsupported prompt_mode '{prompt_mode}'; expected 'structured' or 'natural'")
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _build_diagnostic_message(report: ValidationReport, round_idx: int) -> dict[str, str]:
    hints = "\n".join(f"- {h}" for h in report.repair_hints)
    return {
        "role": "user",
        "content": (
            f"VALIDATION_DIAGNOSTIC: Round {round_idx} failed.\n"
            f"FAILED_LAYER: {report.failed_layer}\n"
            f"ERROR_CATEGORY: {report.error_category}\n"
            f"SUMMARY: {report.summary_text()}\n"
            f"REPAIR_HINTS:\n{hints}\n"
            "Fix the EWR JSON locally to resolve the diagnosed issue and return the full valid JSON."
        ),
    }


def _create_adapter(
    adapter_name: str, tasks: list[TaskSpec], max_cost_usd: float
) -> ModelProviderAdapter:
    if adapter_name == "mock":
        return FixtureMockAdapter(tasks=tasks, max_cost_usd=max_cost_usd)
    if adapter_name == "openai":
        return OpenAICompatibleAdapter(max_cost_usd=max_cost_usd)
    raise ValueError(f"Unsupported adapter '{adapter_name}'; expected 'mock' or 'openai'")


def run_harness(
    *,
    adapter_name: str = "mock",
    adapter: ModelProviderAdapter | None = None,
    prompt_mode: Literal["structured", "natural"] = "structured",
    tasks_dir: Path | None = None,
    world_bank_dir: Path | str = "world_bank",
    playbook_path: Path | str = "playbook.json",
    max_rounds: int = 3,
    max_cost_usd: float = 1.0,
    timeout_sec: float = 45.0,
    replay_seeds: int = 5,
    project_root: Path | None = None,
    verbose: bool = True,
) -> HarnessResult:
    """Execute the Harness v0 loop across benchmark tasks."""
    tasks = load_all_tasks(tasks_dir)
    active_adapter = adapter or _create_adapter(adapter_name, tasks, max_cost_usd)
    playbook = PlaybookStore(playbook_path)
    world_bank = WorldBank(world_bank_dir)
    schema = ewr_json_schema()

    results: list[TaskRunResult] = []
    pass_at_1_count = 0

    for spec in tasks:
        lessons = playbook.retrieve(spec.template)
        messages = _build_initial_messages(
            spec,
            playbook.format_prompt_context(lessons),
            prompt_mode=prompt_mode,
        )

        passed = False
        repaired = False
        rounds_used = 0
        task_cost = 0.0
        error_categories: list[str] = []
        last_failed_report: ValidationReport | None = None
        world_dir_str: str | None = None
        pb_entry_id: str | None = None

        for round_idx in range(1, max_rounds + 1):
            rounds_used = round_idx
            remaining_budget = max(0.0, max_cost_usd - active_adapter.total_cost_usd)
            try:
                resp = active_adapter.generate(
                    role="ewr_repair" if round_idx > 1 else "ewr_generator",
                    messages=messages,
                    json_schema=schema,
                    max_tokens=2048,
                    budget_cap=remaining_budget,
                    seed=round_idx - 1,
                )
            except BudgetExceededError as exc:
                if verbose:
                    print(f"[{spec.task_id}] Round {round_idx}/{max_rounds} ABORTED: {exc}")
                error_categories.append("budget")
                break

            task_cost += resp.cost_usd
            report = run_validation_sandbox(
                resp.content,
                project_root=project_root,
                timeout_sec=timeout_sec,
                replay_seeds=replay_seeds,
            )

            if report.passed:
                passed = True
                if round_idx == 1:
                    pass_at_1_count += 1
                else:
                    repaired = True

                ewr = ewr_from_json(resp.content)
                mjcf_xml = compile_ewr_to_mjcf(ewr)
                saved_dir = world_bank.save_world(
                    spec.task_id,
                    ewr,
                    mjcf_xml,
                    report,
                    rounds_used=rounds_used,
                    repaired=repaired,
                )
                world_dir_str = str(saved_dir)

                if repaired and last_failed_report is not None and last_failed_report.error_category:
                    failed_layer = next(
                        (l for l in last_failed_report.layers if not l.passed), None
                    )
                    symptom = failed_layer.message if failed_layer else last_failed_report.summary_text()
                    fix_pattern = " | ".join(last_failed_report.repair_hints)
                    pb_entry = playbook.record_experience(
                        category=last_failed_report.error_category,
                        template=spec.template,
                        symptom=symptom,
                        fix_pattern=fix_pattern,
                    )
                    pb_entry_id = pb_entry.id

                if verbose:
                    status_tag = "REPAIRED & PASSED" if repaired else "PASSED"
                    print(
                        f"[{spec.task_id}] Round {round_idx}/{max_rounds}: {status_tag} "
                        f"-> saved to {world_dir_str}"
                        + (f" | playbook={pb_entry_id}" if pb_entry_id else "")
                    )
                break

            last_failed_report = report
            if report.error_category:
                error_categories.append(report.error_category)
            if verbose:
                print(
                    f"[{spec.task_id}] Round {round_idx}/{max_rounds}: FAILED "
                    f"({report.summary_text()})"
                )

            messages.append({"role": "assistant", "content": resp.content})
            messages.append(_build_diagnostic_message(report, round_idx))

        results.append(
            TaskRunResult(
                task_id=spec.task_id,
                template=spec.template,
                passed=passed,
                rounds_used=rounds_used,
                repaired=repaired,
                error_categories=error_categories,
                cost_usd=task_cost,
                world_dir=world_dir_str,
                playbook_entry_id=pb_entry_id,
            )
        )

    total = len(tasks)
    passed_count = sum(1 for r in results if r.passed)
    summary = HarnessResult(
        adapter=adapter_name,
        prompt_mode=prompt_mode,
        total_tasks=total,
        passed_tasks=passed_count,
        pass_at_1=(pass_at_1_count / total) if total else 0.0,
        repair_success_rate=(passed_count / total) if total else 0.0,
        total_cost_usd=active_adapter.total_cost_usd,
        results=results,
    )

    if verbose:
        print(
            f"\n=== Harness v0 Summary ===\n"
            f"Adapter: {summary.adapter} ({summary.prompt_mode}) | Passed: {summary.passed_tasks}/{summary.total_tasks} | "
            f"Pass@1: {summary.pass_at_1:.1%} | Repair@{max_rounds}: {summary.repair_success_rate:.1%} | "
            f"Total Cost: ${summary.total_cost_usd:.6f}"
        )

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Xinhe Harness v0 closed loop.")
    parser.add_argument("--adapter", choices=["mock", "openai"], default="mock")
    parser.add_argument("--prompt-mode", choices=["structured", "natural"], default="structured")
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--max-cost-usd", type=float, default=1.0)
    parser.add_argument("--tasks-dir", type=Path, default=None)
    parser.add_argument("--world-bank-dir", type=Path, default=Path("world_bank"))
    parser.add_argument("--playbook-path", type=Path, default=Path("playbook.json"))
    parser.add_argument("--timeout-sec", type=float, default=45.0)
    parser.add_argument("--replay-seeds", type=int, default=5)
    args = parser.parse_args()

    res = run_harness(
        adapter_name=args.adapter,
        prompt_mode=args.prompt_mode,
        tasks_dir=args.tasks_dir,
        world_bank_dir=args.world_bank_dir,
        playbook_path=args.playbook_path,
        max_rounds=args.max_rounds,
        max_cost_usd=args.max_cost_usd,
        timeout_sec=args.timeout_sec,
        replay_seeds=args.replay_seeds,
        verbose=True,
    )
    return 0 if res.passed_tasks == res.total_tasks else 1


if __name__ == "__main__":
    raise SystemExit(main())
