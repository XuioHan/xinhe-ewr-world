"""Real video-prefix + short intent prompt -> interactive 6-field EWR -> 7-layer validation -> RSI loop."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

from adapters.base import BudgetExceededError, ModelProviderAdapter
from adapters.manual_bridge_adapter import ManualBridgeAdapter
from adapters.mock_adapter import FixtureMockAdapter
from adapters.openai_adapter import OpenAICompatibleAdapter
from benchmarks.video_tasks import VideoTaskSpec
from ewr.serialization import ewr_from_json, ewr_json_schema, ewr_to_json
from ewr.video_bridge import encode_real_video_prefix, sol_episode_to_ewr
from harness.free_code_baseline import validate_free_code_in_sandbox
from harness.playbook import PlaybookRetrievalMode, PlaybookStore, extract_repair_rule
from harness.promote import compute_validator_hash
from harness.sandbox import run_validation_sandbox
from harness.world_bank import WorldBank
from sim.compiler import compile_ewr_to_mjcf
from trajectory_harness.loop import predict as sol_predict
from trajectory_harness.tracking import observe_frames, read_clip
from validators.types import ValidationReport

VideoPipelineMode = Literal["direct-ewr", "sol-bridge"]


def build_video_initial_messages(
    spec: VideoTaskSpec,
    playbook_context: str,
    *,
    require_video_file: bool = False,
    sol_prior_ewr_json: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construct multimodal OpenAI messages from a real video prefix + short language intent prompt."""
    system_prompt = (
        "You are an expert multimodal MuJoCo EWR (Executable World Representation) world generator. "
        "Observe the REAL robot video prefix frames (strictly up to the cut point; never hallucinate unseen suffix frames) "
        "together with the short language intent cue. "
        "Output ONLY valid JSON conforming strictly to the 6-field interactive EWR schema "
        "(entities, relations, dynamics, task, observation, randomization) so the resulting world can be compiled "
        "into a deterministic, solvable MuJoCo RL environment. "
        "Supported rigid shapes: box, sphere, cylinder, capsule. "
        "Never include forbidden observation leakage fields (object_id, world_template_id, is_success, source_video, video_id, intent_prompt)."
    )

    intent_line = spec.intent_prompt.strip() or "[BLIND: no language cue supplied; infer task from prefix motion]"
    header_text = (
        f"TASK_ID: {spec.task_id}\n"
        f"TEMPLATE: {spec.template}\n"
        f"INTENT_PROMPT: {intent_line}\n"
        f"PREFIX_FRAMES: {spec.prefix_frames}\n"
        f"WORKSPACE_MIN: {spec.workspace_min}\n"
        f"WORKSPACE_MAX: {spec.workspace_max}\n"
        f"MAX_STEPS: {spec.max_steps}\n"
        f"PLAYBOOK_LESSONS:\n{playbook_context}"
    )

    content_blocks: list[dict[str, Any]] = [{"type": "text", "text": header_text}]
    video_meta: dict[str, Any] = {"has_real_frames": False, "video_path": spec.video_path}

    has_file = bool(spec.video_path) and Path(spec.video_path).is_file()
    if has_file:
        img_blocks, records, meta = encode_real_video_prefix(spec)
        content_blocks.extend(img_blocks)
        video_meta.update(meta)
        video_meta["has_real_frames"] = True
        video_meta["frame_records"] = records
    elif require_video_file:
        raise FileNotFoundError(
            f"Real video prefix file is required for '{spec.task_id}', got: {spec.video_path}"
        )

    if sol_prior_ewr_json is not None:
        content_blocks.append(
            {
                "type": "text",
                "text": (
                    "INITIAL_SOL_BRIDGED_EWR_DRAFT (verify geometry, contacts, and task solvability):\n"
                    + sol_prior_ewr_json
                ),
            }
        )

    return (
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content_blocks},
        ],
        video_meta,
    )


def build_video_diagnostic_message(report: ValidationReport, round_idx: int) -> dict[str, Any]:
    hints = "\n".join(f"- {h}" for h in report.repair_hints)
    return {
        "role": "user",
        "content": (
            f"VALIDATION_DIAGNOSTIC: Round {round_idx} failed.\n"
            f"FAILED_LAYER: {report.failed_layer}\n"
            f"ERROR_CATEGORY: {report.error_category}\n"
            f"SUMMARY: {report.summary_text()}\n"
            f"REPAIR_HINTS:\n{hints}\n"
            "Fix the interactive 6-field EWR JSON locally while preserving visual grounding from the real video prefix, "
            "and return the full valid JSON."
        ),
    }


def _create_video_adapter(
    adapter_name: str,
    video_tasks: list[VideoTaskSpec],
    max_cost_usd: float,
) -> ModelProviderAdapter:
    if adapter_name == "mock":
        return FixtureMockAdapter(video_tasks=video_tasks, max_cost_usd=max_cost_usd)
    if adapter_name == "manual":
        return ManualBridgeAdapter(max_cost_usd=max_cost_usd)
    if adapter_name == "openai":
        return OpenAICompatibleAdapter(max_cost_usd=max_cost_usd)
    raise ValueError(f"Unsupported adapter '{adapter_name}'; expected 'mock', 'manual', or 'openai'")


def run_sol_stage_for_task(
    spec: VideoTaskSpec,
    adapter: ModelProviderAdapter,
    sol_work_root: Path,
    *,
    horizon: float = 0.5,
) -> Path:
    """Obtain or execute Stage-1 Sol 3D proxy reconstruction on a real video prefix."""
    if spec.sol_run_dir and (Path(spec.sol_run_dir) / "history" / "model.json").is_file():
        return Path(spec.sol_run_dir)

    ep_dir = sol_work_root / spec.task_id
    if (ep_dir / "history" / "model.json").is_file():
        return ep_dir

    if not spec.video_path or not Path(spec.video_path).is_file():
        raise FileNotFoundError(
            f"sol-bridge mode needs either an existing sol_run_dir (with history/model.json) "
            f"or a real video file for '{spec.task_id}' (got video_path={spec.video_path})."
        )

    frames, times = read_clip(Path(spec.video_path), count=spec.prefix_frames)
    # Trim to at most the last 6 prefix frames matching Sol's 4-head + 2-backtest window.
    if len(frames) > 6:
        frames = frames[-6:]
        times = times[-6:]
    obs = observe_frames(frames, times - times[-1])
    ep_dir.mkdir(parents=True, exist_ok=True)
    sol_predict(obs, horizon, ep_dir, adapter, instruction=spec.intent_prompt)
    return ep_dir


def run_video_harness(
    *,
    video_tasks: list[VideoTaskSpec],
    adapter_name: str = "mock",
    adapter: ModelProviderAdapter | None = None,
    video_pipeline: VideoPipelineMode = "direct-ewr",
    playbook_mode: PlaybookRetrievalMode = "task_local",
    strategy: Literal["one-shot", "best-of-3", "iterative-repair"] = "iterative-repair",
    representation: Literal["ewr", "free-code"] = "ewr",
    world_bank_dir: Path | str = "world_bank_video",
    playbook_path: Path | str = "playbook.json",
    sol_work_dir: Path | str = "runs/sol_bridge",
    max_rounds: int = 3,
    max_cost_usd: float = 1.0,
    timeout_sec: float = 45.0,
    replay_seeds: int = 5,
    require_video_file: bool = False,
    project_root: Path | None = None,
    verbose: bool = True,
) -> Any:
    """Execute the real-video-prefix + short-intent -> interactive EWR -> 7-layer validation -> RSI loop."""
    from harness.run import HarnessResult, TaskRunResult

    run_t0 = time.perf_counter()
    active_adapter = adapter or _create_video_adapter(adapter_name, video_tasks, max_cost_usd)
    playbook = PlaybookStore(playbook_path)
    world_bank = WorldBank(world_bank_dir)
    sol_root = Path(sol_work_dir)
    schema = ewr_json_schema() if representation == "ewr" else None
    effective_rounds = 1 if strategy == "one-shot" else max(1, max_rounds)

    results: list[TaskRunResult] = []
    pass_at_1_count = 0

    for spec in video_tasks:
        lessons = playbook.retrieve(spec.template, retrieval_mode=playbook_mode)
        sol_bridged_json: str | None = None
        sol_stage_cost = 0.0
        sol_error: str | None = None

        if video_pipeline == "sol-bridge" and representation == "ewr":
            cost_before_sol = active_adapter.total_cost_usd
            try:
                ep_dir = run_sol_stage_for_task(spec, active_adapter, sol_root)
                bridged_ewr = sol_episode_to_ewr(
                    ep_dir,
                    task_id=spec.task_id,
                    intent_prompt=spec.intent_prompt,
                    video_path=spec.video_path,
                    video_sha256=spec.video_sha256,
                    prefix_frames=spec.prefix_frames,
                    cut_frame=spec.cut_frame,
                )
                sol_bridged_json = ewr_to_json(bridged_ewr)
            except Exception as exc:
                sol_error = str(exc)
                if verbose:
                    print(f"[{spec.task_id}] Sol bridge pre-stage note: {sol_error}")
            sol_stage_cost = max(0.0, active_adapter.total_cost_usd - cost_before_sol)

        base_messages, _video_meta = build_video_initial_messages(
            spec,
            playbook.format_prompt_context(lessons),
            require_video_file=require_video_file,
            sol_prior_ewr_json=sol_bridged_json,
        )
        messages = list(base_messages)

        passed = False
        repaired = False
        rounds_used = 0
        task_cost = sol_stage_cost
        error_categories: list[str] = []
        last_failed_report: ValidationReport | None = None
        last_failed_content: str | None = None
        best_layers_passed = -1
        world_dir_str: str | None = None
        pb_entry_id: str | None = None

        for round_idx in range(1, effective_rounds + 1):
            rounds_used = round_idx
            candidate_content: str

            if round_idx == 1 and sol_bridged_json is not None:
                # Validate the deterministic Sol->EWR lifted world directly on Round 1 (0 extra LLM tokens!).
                candidate_content = sol_bridged_json
            else:
                remaining_budget = max(0.0, max_cost_usd - active_adapter.total_cost_usd)
                call_messages = list(base_messages) if strategy == "best-of-3" else messages
                role = (
                    "ewr_repair"
                    if (strategy == "iterative-repair" and round_idx > 1)
                    else "ewr_video_generator"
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
                candidate_content = resp.content

            if representation == "free-code":
                report = validate_free_code_in_sandbox(
                    candidate_content,
                    project_root=project_root,
                    timeout_sec=timeout_sec,
                    replay_seeds=replay_seeds,
                )
            else:
                report = run_validation_sandbox(
                    candidate_content,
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
                    (tdir / "candidate_world.py").write_text(candidate_content, encoding="utf-8")
                    (tdir / "validation_report.json").write_text(
                        report.model_dump_json(indent=2), encoding="utf-8"
                    )
                    (tdir / "metadata.json").write_text(
                        json.dumps(
                            {
                                "task_id": spec.task_id,
                                "input_mode": "video-intent",
                                "video_pipeline": video_pipeline,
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
                    ewr = ewr_from_json(candidate_content)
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
                    symptom = (
                        failed_layer.message
                        if failed_layer
                        else last_failed_report.summary_text()
                    )
                    fix_pattern = " | ".join(last_failed_report.repair_hints)
                    diff_rule: dict[str, Any] = {}
                    if last_failed_content is not None:
                        diff_rule = extract_repair_rule(
                            last_failed_content,
                            candidate_content,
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
                        f"[{spec.task_id}] ({video_pipeline}) Round {round_idx}/{effective_rounds}: "
                        f"{status_tag} -> saved to {world_dir_str}"
                        + (f" | playbook={pb_entry_id}" if pb_entry_id else "")
                    )
                break

            layers_ok = sum(1 for l in report.layers if l.passed)
            if layers_ok >= best_layers_passed:
                best_layers_passed = layers_ok
                last_failed_report = report
                last_failed_content = candidate_content
            if report.error_category:
                error_categories.append(report.error_category)
            if verbose:
                print(
                    f"[{spec.task_id}] ({video_pipeline}) Round {round_idx}/{effective_rounds}: "
                    f"FAILED ({report.summary_text()})"
                )

            if strategy == "iterative-repair":
                messages.append({"role": "assistant", "content": candidate_content})
                messages.append(build_video_diagnostic_message(report, round_idx))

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
    total = len(video_tasks)
    passed_count = sum(1 for r in results if r.passed)
    valid_rate = (passed_count / total) if total else 0.0
    avg_rounds = (sum(r.rounds_used for r in results) / total) if total else 0.0
    cost_per_valid = (
        (active_adapter.total_cost_usd / passed_count) if passed_count > 0 else None
    )

    summary = HarnessResult(
        adapter=adapter_name,
        input_mode="video-intent",
        video_pipeline=video_pipeline,
        prompt_mode="natural",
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
        cpvw = f"${cost_per_valid:.6f}" if cost_per_valid is not None else "N/A"
        print(
            f"\n=== Video-Intent Harness Summary ===\n"
            f"Adapter: {summary.adapter} (pipeline={video_pipeline} | playbook={summary.playbook_mode} | "
            f"strategy={summary.strategy} | repr={summary.representation})\n"
            f"Passed: {summary.passed_tasks}/{summary.total_tasks} (Valid Rate: {summary.valid_world_rate:.1%}) | "
            f"Pass@1: {summary.pass_at_1:.1%} | Avg Rounds: {summary.avg_rounds:.2f} | "
            f"Elapsed: {summary.total_elapsed_sec:.2f}s | Total Cost: ${summary.total_cost_usd:.6f} | Cost/Valid: {cpvw}"
        )

    return summary
