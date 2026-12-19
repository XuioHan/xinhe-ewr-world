"""Harness v0 main loop and CLI: task -> playbook -> generate -> 7-layer sandbox -> repair -> world_bank."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from adapters.base import BudgetExceededError, ModelProviderAdapter
from adapters.manual_bridge_adapter import ManualBridgeAdapter
from adapters.mock_adapter import FixtureMockAdapter
from adapters.openai_adapter import OpenAICompatibleAdapter
from benchmarks.loader import TaskSpec, load_all_tasks
from benchmarks.video_tasks import (
    load_intent20_video_tasks,
    load_video_task_file,
    make_custom_video_task,
)
from ewr.serialization import ewr_from_json, ewr_json_schema
from harness.free_code_baseline import validate_free_code_in_sandbox
from harness.playbook import PlaybookRetrievalMode, PlaybookStore, extract_repair_rule
from harness.promote import compute_validator_hash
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


StrategyMode = Literal["one-shot", "best-of-3", "iterative-repair"]
RepresentationMode = Literal["ewr", "free-code"]
InputMode = Literal["text", "video-intent"]
VideoPipelineMode = Literal["direct-ewr", "sol-bridge"]


class HarnessResult(BaseModel):
    adapter: str
    input_mode: InputMode = "text"
    video_pipeline: VideoPipelineMode | None = None
    prompt_mode: Literal["structured", "natural"] = "structured"
    playbook_mode: PlaybookRetrievalMode = "task_local"
    strategy: StrategyMode = "iterative-repair"
    representation: RepresentationMode = "ewr"
    total_tasks: int
    passed_tasks: int
    pass_at_1: float
    repair_success_rate: float
    valid_world_rate: float = 0.0
    avg_rounds: float = 0.0
    total_elapsed_sec: float = 0.0
    total_cost_usd: float
    cost_per_valid_world: float | None = None
    validator_sha256: str = ""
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
    if adapter_name == "manual":
        return ManualBridgeAdapter(max_cost_usd=max_cost_usd)
    if adapter_name == "openai":
        return OpenAICompatibleAdapter(max_cost_usd=max_cost_usd)
    raise ValueError(f"Unsupported adapter '{adapter_name}'; expected 'mock', 'manual', or 'openai'")


def run_harness(
    *,
    adapter_name: str = "mock",
    adapter: ModelProviderAdapter | None = None,
    prompt_mode: Literal["structured", "natural"] = "structured",
    playbook_mode: PlaybookRetrievalMode = "task_local",
    strategy: StrategyMode = "iterative-repair",
    representation: RepresentationMode = "ewr",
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
    """Execute the Harness v0/v1 loop across benchmark tasks."""
    run_t0 = time.perf_counter()
    tasks = load_all_tasks(tasks_dir)
    active_adapter = adapter or _create_adapter(adapter_name, tasks, max_cost_usd)
    playbook = PlaybookStore(playbook_path)
    world_bank = WorldBank(world_bank_dir)
    schema = ewr_json_schema() if representation == "ewr" else None
    effective_rounds = 1 if strategy == "one-shot" else max(1, max_rounds)

    results: list[TaskRunResult] = []
    pass_at_1_count = 0

    for spec in tasks:
        lessons = playbook.retrieve(spec.template, retrieval_mode=playbook_mode)
        base_messages = _build_initial_messages(
            spec,
            playbook.format_prompt_context(lessons),
            prompt_mode=prompt_mode,
        )
        messages = list(base_messages)

        passed = False
        repaired = False
        rounds_used = 0
        task_cost = 0.0
        error_categories: list[str] = []
        last_failed_report: ValidationReport | None = None
        last_failed_content: str | None = None
        best_layers_passed = -1
        world_dir_str: str | None = None
        pb_entry_id: str | None = None

        for round_idx in range(1, effective_rounds + 1):
            rounds_used = round_idx
            remaining_budget = max(0.0, max_cost_usd - active_adapter.total_cost_usd)
            call_messages = list(base_messages) if strategy == "best-of-3" else messages
            role = (
                "ewr_repair"
                if (strategy == "iterative-repair" and round_idx > 1)
                else "ewr_generator"
            )
            try:
                resp = active_adapter.generate(
                    role=role,
                    messages=call_messages,
                    json_schema=schema,
                    max_tokens=2048,
                    budget_cap=remaining_budget,
                    seed=round_idx - 1,
                )
            except BudgetExceededError as exc:
                if verbose:
                    print(f"[{spec.task_id}] Round {round_idx}/{effective_rounds} ABORTED: {exc}")
                error_categories.append("budget")
                break

            task_cost += resp.cost_usd
            if representation == "free-code":
                report = validate_free_code_in_sandbox(
                    resp.content,
                    project_root=project_root,
                    timeout_sec=timeout_sec,
                    replay_seeds=replay_seeds,
                )
            else:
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
                elif strategy == "iterative-repair":
                    repaired = True

                if representation == "free-code":
                    tdir = Path(world_bank_dir) / spec.task_id
                    tdir.mkdir(parents=True, exist_ok=True)
                    (tdir / "candidate_world.py").write_text(resp.content, encoding="utf-8")
                    (tdir / "validation_report.json").write_text(
                        report.model_dump_json(indent=2), encoding="utf-8"
                    )
                    (tdir / "metadata.json").write_text(
                        json.dumps(
                            {
                                "task_id": spec.task_id,
                                "representation": "free-code",
                                "strategy": strategy,
                                "rounds_used": rounds_used,
                                "metrics": report.metrics,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    world_dir_str = str(tdir)
                else:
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

                if (
                    representation == "ewr"
                    and repaired
                    and last_failed_report is not None
                    and last_failed_report.error_category
                ):
                    failed_layer = next(
                        (l for l in last_failed_report.layers if not l.passed), None
                    )
                    symptom = failed_layer.message if failed_layer else last_failed_report.summary_text()
                    fix_pattern = " | ".join(last_failed_report.repair_hints)
                    diff_rule: dict[str, Any] = {}
                    if last_failed_content is not None:
                        diff_rule = extract_repair_rule(
                            last_failed_content,
                            resp.content,
                            last_failed_report.error_category,
                            spec.template,
                        )
                    pb_entry = playbook.record_experience(
                        category=last_failed_report.error_category,
                        template=spec.template,
                        symptom=symptom,
                        fix_pattern=fix_pattern,
                        diff_fields=diff_rule.get("diff_fields", []),
                        change_summary=diff_rule.get("change_summary", ""),
                        rule_text=diff_rule.get("rule_text", ""),
                    )
                    pb_entry_id = pb_entry.id

                if verbose:
                    status_tag = "REPAIRED & PASSED" if repaired else "PASSED"
                    print(
                        f"[{spec.task_id}] Round {round_idx}/{effective_rounds}: {status_tag} "
                        f"-> saved to {world_dir_str}"
                        + (f" | playbook={pb_entry_id}" if pb_entry_id else "")
                    )
                break

            layers_ok = sum(1 for l in report.layers if l.passed)
            if layers_ok >= best_layers_passed:
                best_layers_passed = layers_ok
                last_failed_report = report
                last_failed_content = resp.content
            if report.error_category:
                error_categories.append(report.error_category)
            if verbose:
                print(
                    f"[{spec.task_id}] Round {round_idx}/{effective_rounds}: FAILED "
                    f"({report.summary_text()})"
                )

            if strategy == "iterative-repair":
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

    elapsed_sec = time.perf_counter() - run_t0
    total = len(tasks)
    passed_count = sum(1 for r in results if r.passed)
    valid_rate = (passed_count / total) if total else 0.0
    avg_rounds = (sum(r.rounds_used for r in results) / total) if total else 0.0
    cost_per_valid = (
        (active_adapter.total_cost_usd / passed_count) if passed_count > 0 else None
    )

    summary = HarnessResult(
        adapter=adapter_name,
        prompt_mode=prompt_mode,
        playbook_mode=playbook_mode,
        strategy=strategy,
        representation=representation,
        total_tasks=total,
        passed_tasks=passed_count,
        pass_at_1=(pass_at_1_count / total) if total else 0.0,
        repair_success_rate=valid_rate,
        valid_world_rate=valid_rate,
        avg_rounds=avg_rounds,
        total_elapsed_sec=elapsed_sec,
        total_cost_usd=active_adapter.total_cost_usd,
        cost_per_valid_world=cost_per_valid,
        validator_sha256=compute_validator_hash(),
        results=results,
    )

    if verbose:
        rate_label = "Best@3" if strategy == "best-of-3" else f"Repair@{effective_rounds}"
        cpvw = f"${cost_per_valid:.6f}" if cost_per_valid is not None else "N/A"
        print(
            f"\n=== Harness v0 Summary ===\n"
            f"Adapter: {summary.adapter} ({summary.prompt_mode} | playbook={summary.playbook_mode} | "
            f"strategy={summary.strategy} | repr={summary.representation})\n"
            f"Passed: {summary.passed_tasks}/{summary.total_tasks} (Valid Rate: {summary.valid_world_rate:.1%}) | "
            f"Pass@1: {summary.pass_at_1:.1%} | {rate_label}: {summary.repair_success_rate:.1%} | "
            f"Avg Rounds: {summary.avg_rounds:.2f} | Elapsed: {summary.total_elapsed_sec:.2f}s | "
            f"Total Cost: ${summary.total_cost_usd:.6f} | Cost/Valid: {cpvw}"
        )

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Xinhe Harness closed loop (real video-prefix + intent or text baseline)."
    )
    parser.add_argument(
        "--input-mode",
        choices=["video-intent", "text"],
        default=None,
        help="Input modality: 'video-intent' (real video prefix + short intent) or 'text' (legacy text tasks).",
    )
    parser.add_argument(
        "--video-pipeline",
        choices=["direct-ewr", "sol-bridge"],
        default="direct-ewr",
        help="For video-intent mode: direct multimodal EWR or 2-stage Sol 3D proxy -> EWR bridge.",
    )
    parser.add_argument(
        "--video-root",
        type=Path,
        default=None,
        help="Directory holding real video episodes (e.g. robonet_sampler_split).",
    )
    parser.add_argument(
        "--video-file",
        type=Path,
        default=None,
        help="Single real .mp4 video prefix file to run.",
    )
    parser.add_argument(
        "--intent",
        type=str,
        default="",
        help="Short Chinese/English intent cue paired with --video-file.",
    )
    parser.add_argument(
        "--prefix-frames",
        type=int,
        default=6,
        help="Prefix frame count when using --video-file.",
    )
    parser.add_argument(
        "--video-tasks-file",
        type=Path,
        default=None,
        help="Custom YAML/JSON list of VideoTaskSpec definitions.",
    )
    parser.add_argument(
        "--sol-runs-dir",
        type=Path,
        default=None,
        help="Optional existing Sol runs directory (for sol-bridge reuse).",
    )
    parser.add_argument("--blind", action="store_true", help="Omit intent prompts for blind video-only control.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of video tasks to execute.")
    parser.add_argument(
        "--require-video-file",
        action="store_true",
        help="Fail fast if real .mp4 video prefix files are missing on disk.",
    )
    parser.add_argument("--adapter", choices=["mock", "manual", "openai"], default="mock")
    parser.add_argument("--prompt-mode", choices=["structured", "natural"], default="structured")
    parser.add_argument(
        "--playbook-mode",
        choices=["none", "task_local", "cross_task"],
        default="task_local",
    )
    parser.add_argument(
        "--strategy",
        choices=["one-shot", "best-of-3", "iterative-repair"],
        default="iterative-repair",
    )
    parser.add_argument(
        "--representation",
        choices=["ewr", "free-code"],
        default="ewr",
    )
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--max-cost-usd", type=float, default=1.0)
    parser.add_argument("--tasks-dir", type=Path, default=None)
    parser.add_argument("--world-bank-dir", type=Path, default=None)
    parser.add_argument("--playbook-path", type=Path, default=Path("playbook.json"))
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--timeout-sec", type=float, default=45.0)
    parser.add_argument("--replay-seeds", type=int, default=5)
    args = parser.parse_args()

    inferred_video = any(
        x is not None for x in (args.video_root, args.video_file, args.video_tasks_file, args.sol_runs_dir)
    )
    mode: InputMode = args.input_mode or ("video-intent" if inferred_video else "text")

    if mode == "video-intent":
        from harness.video_pipeline import run_video_harness

        if args.video_file is not None:
            vtasks = [
                make_custom_video_task(
                    args.video_file,
                    "" if args.blind else args.intent,
                    prefix_frames=args.prefix_frames,
                    sol_run_dir=args.sol_runs_dir,
                )
            ]
        elif args.video_tasks_file is not None:
            vtasks = load_video_task_file(args.video_tasks_file)
            if args.limit is not None:
                vtasks = vtasks[: args.limit]
        else:
            vtasks = load_intent20_video_tasks(
                video_root=args.video_root,
                sol_runs_dir=args.sol_runs_dir,
                blind=args.blind,
                limit=args.limit,
            )

        res = run_video_harness(
            video_tasks=vtasks,
            adapter_name=args.adapter,
            video_pipeline=args.video_pipeline,
            playbook_mode=args.playbook_mode,
            strategy=args.strategy,
            representation=args.representation,
            world_bank_dir=args.world_bank_dir or Path("world_bank_video"),
            playbook_path=args.playbook_path,
            max_rounds=args.max_rounds,
            max_cost_usd=args.max_cost_usd,
            timeout_sec=args.timeout_sec,
            replay_seeds=args.replay_seeds,
            require_video_file=args.require_video_file,
            verbose=True,
        )
    else:
        res = run_harness(
            adapter_name=args.adapter,
            prompt_mode=args.prompt_mode,
            playbook_mode=args.playbook_mode,
            strategy=args.strategy,
            representation=args.representation,
            tasks_dir=args.tasks_dir,
            world_bank_dir=args.world_bank_dir or Path("world_bank"),
            playbook_path=args.playbook_path,
            max_rounds=args.max_rounds,
            max_cost_usd=args.max_cost_usd,
            timeout_sec=args.timeout_sec,
            replay_seeds=args.replay_seeds,
            verbose=True,
        )

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(res.model_dump_json(indent=2), encoding="utf-8")
    return 0 if res.passed_tasks == res.total_tasks else 1


if __name__ == "__main__":
    raise SystemExit(main())
