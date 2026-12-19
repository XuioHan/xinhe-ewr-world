"""Sol executable motion model runner integrated with unified adapters and optional EWR bridging."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from openai import APIError, DefaultHttpxClient

from adapters.base import BudgetExceededError
from adapters.cache import ResponseCache
from adapters.openai_adapter import OpenAICompatibleAdapter
from adapters.reuse import HttpJournal as Journal, PrefixReuseAdapter
from trajectory_harness.compare import compare
from trajectory_harness.cutpoints import prepare_clips
from trajectory_harness.dev20 import FILE, SEED, rows as cutpoint_rows
from trajectory_harness.evaluation import reference
from trajectory_harness.evidence import report, summarize
from trajectory_harness.experiment import inputs, load, score_run
from trajectory_harness.forecast import PredictionFailure, save_json
from trajectory_harness.intent import FILE as INTENTS, instructions
from trajectory_harness.landmarks import evaluate as score_landmarks
from trajectory_harness.loop import predict
from trajectory_harness.mapping import map_queries
from trajectory_harness.palm_review import LABELS, palm_review
from trajectory_harness.posthoc import compare_candidates
from trajectory_harness.recovery import check_source, import_episode
from trajectory_harness.requests import PendingCall

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT.parent / "robonet_sampler_split"
MODEL = "gpt-6.2-sol"
URL = "https://llm-api.net/v1"
PREVIOUS = ROOT.parent / "harness_sol_base_v1_4_dev20" / "runs" / "sol_base_v1_4_dev20"


class PrefixReuse(PrefixReuseAdapter):
    """Read only exact matching old requests for non-forecast stages."""

    def __init__(self, live, source):
        super().__init__(live, source, model=MODEL, base_url=URL)


def restart_failed(folder, result):
    role = result["failed_stage"]
    work = folder / ("mapping" if role == "query_body_map" else "history")
    seed_file = work / "retry_seeds.json"
    seeds = load(seed_file) if seed_file.exists() else {}
    attempts = [int(p.stem.split("_")[-1]) for p in work.glob(f"{role}_[0-9]*.json")]
    accepted = work / f"{role}_accepted.json"
    if accepted.exists():
        accepted.rename(work / f"{role}_rejected_{datetime.now(timezone.utc):%Y%m%d%H%M%S%f}.json")
    seeds[role] = max(attempts, default=-1) + 1
    save_json(seed_file, seeds)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    (folder / "result.json").rename(folder / f"failed_{stamp}.json")


def episode(
    out,
    clips,
    row,
    api,
    journal,
    *,
    source=None,
    retry_invalid=False,
    local_controls=False,
    instruction=None,
    previous_root: Path | None = None,
):
    folder = out / row["id"]
    folder.mkdir(exist_ok=True)
    journal.folder = folder
    if instruction is not None:
        save_json(
            folder / "condition.json",
            dict(
                id=row["id"],
                instruction=instruction,
                cut=row["cut"],
                mode="intent" if instruction else "blind",
            ),
        )
    if isinstance(api, PrefixReuseAdapter):
        prev_base = previous_root or PREVIOUS
        previous_history = prev_base / row["id"] / "history"
        api.use_prior = (previous_history / "build_accepted.json").exists()
        seeds = folder / "history" / "retry_seeds.json"
        old_seeds = previous_history / "retry_seeds.json"
        if api.use_prior and not seeds.exists() and old_seeds.exists():
            seeds.parent.mkdir(exist_ok=True)
            save_json(
                seeds,
                {
                    k: v
                    for k, v in load(old_seeds).items()
                    if k in {"build", "hypotheses", "revise", "update_state", "choose_future"}
                },
            )
    result_path = folder / "result.json"
    if result_path.exists():
        previous = load(result_path)
        if not retry_invalid or previous["status"] not in ("invalid_prediction", "invalid_mapping"):
            return previous
        restart_failed(folder, previous)
    obs, horizon, first, suffix = inputs(clips, row)
    if source and not (folder / "recovery.json").exists():
        import_episode(source, folder, clips / row["id"], obs)
    if not (folder / "forecasts").exists():
        try:
            predict(obs, horizon, folder, api, local_controls=local_controls, instruction=instruction)
        except PredictionFailure as exc:
            value = dict(status="invalid_prediction", failed_stage=exc.role, error=str(exc))
            save_json(result_path, value)
            return value
    value = dict(
        status="ok",
        prediction_status="ok",
        selection=load(folder / "history" / "selection.json"),
    )
    for label in ("initial", "revision"):
        path = folder / "history" / f"history_{label}.json"
        if path.exists():
            audit = load(path)
            value["history_" + label] = dict(
                support=audit["support"],
                ade_256px=audit["group_metrics"]["ade_256px"],
                fde_256px=audit["group_metrics"]["fde_256px"],
                stationary_ade_256px=audit["stationary_ade"],
            )
    for key in ("before", "selected"):
        run = folder / "forecasts" / key
        if not (run / "comparison.mp4").exists():
            compare(run, suffix, False, 1.0, first, run)
    ts, truth, frames = reference(obs, suffix, first, horizon)

    def extra_scores(owners):
        try:
            extra = score_landmarks(folder, obs, ts, frames, owners)
            value["landmark_scores"] = {k: v[extra["palm"]] for k, v in extra["runs"].items()}
            manual = palm_review(folder, row, extra)
            if manual:
                value["manual_palm"] = manual["runs"]
        except (OSError, ValueError, IndexError, KeyError, RuntimeError) as exc:
            value["landmark_error"] = str(exc)[:350]

    try:
        owners = map_queries(folder, obs, api)
    except PredictionFailure as exc:
        extra_scores([])
        value.update(
            status="invalid_mapping",
            evaluation_status="unscored",
            failed_stage=exc.role,
            error=str(exc),
        )
        save_json(result_path, value)
        return value
    extra_scores(owners)
    for key in ("before", "selected"):
        run = folder / "forecasts" / key
        dest = run / "evaluation"
        if not dest.exists():
            with TemporaryDirectory(dir=folder) as temp:
                stage = Path(temp) / "evaluation"
                stage.mkdir()
                score_run(run, owners, obs, ts, truth, frames, stage)
                np.savez_compressed(stage / "reference.npz", time_s=ts, xy=truth)
                stage.rename(dest)
        value[key] = load(dest / "scores.json")
    value["status"] = value["evaluation_status"] = value["selected"]["status"]
    save_json(result_path, value)
    if value["status"] == "ok":
        try:
            compare_candidates(folder, obs, horizon, owners, ts, truth, value["selected"]["ade_256px"])
        except (ValueError, OSError, KeyError, RuntimeError) as exc:
            print("Candidate review unavailable:", exc, flush=True)
    return value


def batch(out, rows, api, journal, *, source=None, retry_invalid=False, cues=None, previous_root=None):
    results = {}
    records = {}

    def log_result(name, value):
        try:
            records[name] = summarize(out / name, value)
            report(out, records, len(rows))
        except (OSError, ValueError) as exc:
            print("Review export warning:", exc, flush=True)

    for i, row in enumerate(rows, 1):
        print(f"[{i}/{len(rows)}] {row['id']}", flush=True)
        try:
            result = episode(
                out,
                out / "clips",
                row,
                api,
                journal,
                source=source,
                retry_invalid=retry_invalid,
                instruction=None if cues is None else cues[row["id"]],
                previous_root=previous_root,
            )
        except PendingCall as exc:
            result = dict(status="pending", next_stage=str(exc))
        except Exception as exc:
            safe = type(exc).__name__ if isinstance(exc, APIError) else str(exc)[:600]
            failure = dict(status="interrupted", error=safe)
            save_json(out / "summary.json", {**results, row["id"]: failure})
            log_result(row["id"], failure)
            if isinstance(exc, APIError):
                raise SystemExit(f"{safe}. See calls/ and rerun to resume.") from None
            raise
        results[row["id"]] = result
        save_json(out / "summary.json", results)
        log_result(row["id"], result)
        selection = result.get("selection", {})
        future = selection.get("future", {})
        print(
            result["status"],
            result.get("next_stage", selection.get("reason", "")),
            future.get("proposal_status", ""),
            future.get("selected", ""),
            future.get("reason", ""),
            flush=True,
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--offline", action="store_true", help="Only execute local checkpoints, never use the API")
    parser.add_argument("--blind", action="store_true", help="Use the same forecast without any action cue")
    parser.add_argument("--retry-invalid", action="store_true", help="Retry failed prediction or map without rerunning valid stages")
    parser.add_argument("--data-dir", type=Path, default=DATA, help="Path to robonet_sampler_split real video directory")
    parser.add_argument("--prior-dir", type=Path, default=PREVIOUS, help="Optional prior v1.4 run directory for prefix cache reuse")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--budget", type=float, default=1.0, help="Cumulative estimated USD, not a provider cap")
    args = parser.parse_args()
    rows = cutpoint_rows(args.data_dir)
    cues = instructions(rows)
    mode = "blind20" if args.blind else "intent20"
    if args.blind:
        cues = {r["id"]: "" for r in rows}
    if args.plan:
        for r in rows:
            print(
                r["id"],
                "fit",
                r["start"],
                "..",
                r["cut"] - 2,
                "backtest",
                r["cut"] - 1,
                "..",
                r["cut"],
                "forecast",
                r["cut"] + 1,
                "..",
                r["end"],
                cues[r["id"]] or "[blind]",
            )
        return
    if not 0 < args.budget < float("inf"):
        parser.error("Use a finite positive estimated budget.")
    key = os.getenv("N1N_SOL_API_KEY") or os.getenv("N1N_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key and not args.offline:
        parser.error("Set N1N_SOL_API_KEY, N1N_API_KEY, or OPENAI_API_KEY in this PowerShell session.")
    import msvcrt

    out = (args.out or ROOT / "runs" / mode).resolve()
    if out == args.prior_dir.resolve() or args.prior_dir.resolve() in out.parents:
        parser.error("Keep v1.4 outputs separate.")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "batch.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        sources = sorted((ROOT / "trajectory_harness").glob("*.py")) + [
            Path(__file__).resolve(),
            LABELS,
            INTENTS,
        ]
        manifest = dict(
            mode=mode,
            model=MODEL,
            base_url=URL,
            rows=rows,
            seed=SEED,
            plan_sha256=hashlib.sha256(FILE.read_bytes()).hexdigest(),
            sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
        )
        path = out / "batch.json"
        prior = load(path) if path.exists() else {}
        if (args.prior_dir / "batch.json").is_file():
            manifest.update(prior_batch=check_source(args.prior_dir, rows, MODEL, URL))
        if path.exists() and prior != manifest:
            parser.error("Different code or data. Choose a new --out.")
        save_json(path, manifest)
        prepare_clips(args.data_dir, out / "clips", rows)
        journal = Journal()
        if args.offline:
            batch(
                out,
                rows,
                PrefixReuse(None, args.prior_dir),
                journal,
                cues=cues,
                retry_invalid=args.retry_invalid,
                previous_root=args.prior_dir,
            )
            print(out / "summary.json")
            return
        cache = ResponseCache(out / "responses")
        journal.key = key
        with DefaultHttpxClient(
            event_hooks={"request": [journal.request], "response": [journal.response]}
        ) as client:
            api = OpenAICompatibleAdapter(
                model=MODEL,
                base_url=URL,
                api_key=key,
                cache=cache,
                http_client=client,
                max_retries=0,
                timeout=180,
                max_cost_usd=args.budget,
            )
            api.total_cost_usd = sum(load(f)["cost_usd"] for f in cache.cache_dir.glob("*.json"))
            results = batch(
                out,
                rows,
                PrefixReuse(api, args.prior_dir),
                journal,
                cues=cues,
                retry_invalid=args.retry_invalid,
                previous_root=args.prior_dir,
            )
        print(out / "summary.json", out / "review.md")
        if any(r["status"] in ("invalid_prediction", "invalid_mapping") for r in results.values()):
            sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    except BudgetExceededError as exc:
        sys.exit(str(exc))
