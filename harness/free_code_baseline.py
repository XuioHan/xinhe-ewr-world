"""E4 baseline sandbox: validates LLM-generated raw Python world implementations against 7 layers."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ewr.schema import FORBIDDEN_OBS_FIELDS, FORBIDDEN_OBS_SUBSTRINGS
from validators.diagnoser import build_repair_hints
from validators.pipeline import MAX_RANDOM_SUCCESS_RATE, MAX_REPLAY_DIFF, MIN_EXPERT_SUCCESS_RATE
from validators.types import ErrorCategory, LayerResult, ValidationReport

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "os",
        "subprocess",
        "socket",
        "shutil",
        "urllib",
        "requests",
        "http",
        "ctypes",
        "importlib",
        "pathlib",
        "sys",
        "multiprocessing",
    }
)

FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {"eval", "exec", "compile", "open", "__import__", "breakpoint"}
)

REQUIRED_WORLD_METHODS: tuple[str, ...] = (
    "reset",
    "step",
    "get_state",
    "get_policy_observation",
    "check_invariants",
    "is_success",
    "is_failure",
    "replay",
)


def check_free_code_ast(code_text: str) -> list[str]:
    """Static AST security and syntax check on generated Python world code."""
    try:
        tree = ast.parse(code_text)
    except SyntaxError as exc:
        return [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in FORBIDDEN_IMPORTS:
                    violations.append(f"Forbidden import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_IMPORTS:
                    violations.append(f"Forbidden import-from '{node.module}'")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                violations.append(f"Forbidden builtin call '{node.func.id}()'")
    return violations


def _fail(
    layers: list[LayerResult],
    layer: str,
    category: ErrorCategory,
    message: str,
    metrics: dict[str, Any] | None = None,
) -> ValidationReport:
    layers.append(LayerResult(layer=layer, passed=False, category=category, message=message))
    return ValidationReport(
        passed=False,
        failed_layer=layer,
        error_category=category,
        layers=layers,
        repair_hints=build_repair_hints(category, message),
        metrics=metrics or {},
    )


def _instantiate_world_and_expert(module: Any) -> tuple[Any, Any | None]:
    world = None
    for factory_name in ("build_world", "create_world", "make_world"):
        fn = getattr(module, factory_name, None)
        if callable(fn):
            world = fn()
            break
    if world is None:
        for attr_name in dir(module):
            obj = getattr(module, attr_name)
            if isinstance(obj, type) and all(
                callable(getattr(obj, m, None)) for m in REQUIRED_WORLD_METHODS
            ):
                world = obj()
                break
    if world is None:
        raise ValueError(
            "Candidate code must define build_world()/create_world() or a class with the 7 World Runtime API methods."
        )
    for m in REQUIRED_WORLD_METHODS:
        if not callable(getattr(world, m, None)):
            raise ValueError(f"World object missing required method '{m}'")

    expert = None
    for exp_name in ("build_expert", "make_expert", "ExpertPolicy"):
        exp_obj = getattr(module, exp_name, None)
        if callable(exp_obj):
            expert = exp_obj()
            break
    return world, expert


def validate_free_code_in_process(
    code_path: Path,
    *,
    replay_seeds: int = 5,
    replay_steps: int = 50,
) -> ValidationReport:
    """Execute and validate a free-code world file across all 7 validation layers."""
    layers: list[LayerResult] = []
    metrics: dict[str, Any] = {}
    code_text = code_path.read_text(encoding="utf-8")

    violations = check_free_code_ast(code_text)
    if violations:
        return _fail(layers, "program", "compile", f"AST check failed: {'; '.join(violations)}")

    try:
        spec = importlib.util.spec_from_file_location("candidate_free_world", code_path)
        if spec is None or spec.loader is None:
            return _fail(layers, "program", "compile", "Could not load module spec.")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        world, expert = _instantiate_world_and_expert(mod)
    except Exception as exc:
        return _fail(layers, "program", "compile", f"Free-code import/init failed: {exc}")

    layers.append(LayerResult(layer="program", passed=True, message="Free-code AST and interface validated."))

    # Layer 2: State layer
    try:
        state = world.reset(0)
        if not isinstance(state, dict) or "qpos" not in state or "qvel" not in state:
            return _fail(layers, "state", "numerical", "reset(0) state must be a dict containing 'qpos' and 'qvel'.")
        for k in ("qpos", "qvel"):
            arr = np.asarray(state[k], dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                return _fail(layers, "state", "numerical", f"Non-finite values in state['{k}']")
    except Exception as exc:
        return _fail(layers, "state", "numerical", f"State extraction failed: {exc}")

    layers.append(LayerResult(layer="state", passed=True, message="State fields complete and finite."))

    # Layer 3: Geometry layer
    max_pen = float(state.get("max_penetration", 0.0))
    metrics["initial_max_penetration"] = max_pen
    if max_pen > 0.002:
        return _fail(layers, "geometry", "geometry", f"Initial penetration {max_pen:.6f}m > 0.002m", metrics)
    layers.append(LayerResult(layer="geometry", passed=True, message="Initial geometry valid."))

    # Layer 4: Dynamics layer
    rng = np.random.default_rng(42)
    for mode in ("zero", "random"):
        world.reset(0)
        for step_idx in range(50):
            act = np.zeros(4, dtype=np.float64) if mode == "zero" else rng.uniform(-1.0, 1.0, size=4)
            world.step(act)
            ok, inv_violations = world.check_invariants()
            if not ok:
                return _fail(
                    layers,
                    "dynamics",
                    "dynamics",
                    f"Invariant failure during {mode} rollout at step {step_idx}: {inv_violations}",
                    metrics,
                )
    layers.append(LayerResult(layer="dynamics", passed=True, message="50-step dynamics invariants passed."))

    # Layer 5: Replay layer
    max_qpos_diff = 0.0
    max_qvel_diff = 0.0
    for seed in range(replay_seeds):
        act_rng = np.random.default_rng(1000 + seed)
        actions = act_rng.uniform(-1.0, 1.0, size=(replay_steps, 4))
        ta = world.replay({"seed": seed, "actions": actions})
        tb = world.replay(
            {
                "seed": seed,
                "actions": actions,
                "qpos_traj": ta["qpos_traj"],
                "qvel_traj": ta["qvel_traj"],
            }
        )
        max_qpos_diff = max(max_qpos_diff, float(tb["max_qpos_diff"]))
        max_qvel_diff = max(max_qvel_diff, float(tb["max_qvel_diff"]))

    metrics["replay_max_qpos_diff"] = max_qpos_diff
    metrics["replay_max_qvel_diff"] = max_qvel_diff
    if max_qpos_diff >= MAX_REPLAY_DIFF or max_qvel_diff >= MAX_REPLAY_DIFF:
        return _fail(
            layers,
            "replay",
            "numerical",
            f"Non-deterministic replay: qpos_diff={max_qpos_diff:.3e}, qvel_diff={max_qvel_diff:.3e}",
            metrics,
        )
    layers.append(LayerResult(layer="replay", passed=True, message="Deterministic replay verified."))

    # Layer 6: Reward & Anti-leakage layer
    world.reset(0)
    obs0 = world.get_policy_observation()
    leaked = [
        k
        for k in obs0.keys()
        if k.lower() in FORBIDDEN_OBS_FIELDS or any(sub in k.lower() for sub in FORBIDDEN_OBS_SUBSTRINGS)
    ]
    if leaked:
        return _fail(layers, "reward", "reward", f"Observation leakage keys detected: {leaked}", metrics)
    if world.is_success():
        return _fail(layers, "reward", "reward", "Task succeeds immediately at reset(0).", metrics)
    _, idle_rew, _, _, _ = world.step(np.zeros(4, dtype=np.float64))
    if not np.isfinite(idle_rew):
        return _fail(layers, "reward", "reward", f"Non-finite idle reward: {idle_rew}", metrics)
    layers.append(LayerResult(layer="reward", passed=True, message="Zero leakage and finite reward."))

    # Layer 7: Solvability layer
    random_wins = 0
    for seed in range(5):
        world.reset(seed)
        r_rng = np.random.default_rng(200 + seed)
        for _ in range(100):
            _, _, term, trunc, info = world.step(r_rng.uniform(-1.0, 1.0, size=4))
            if info.get("is_success"):
                random_wins += 1
                break
            if term or trunc:
                break
    random_rate = random_wins / 5.0
    metrics["random_success_rate"] = random_rate
    if random_rate > MAX_RANDOM_SUCCESS_RATE:
        return _fail(layers, "solvability", "unsolvable", f"Random success too high: {random_rate:.2f}", metrics)

    expert_wins = 0
    if expert is not None:
        for seed in range(3):
            world.reset(seed)
            if hasattr(expert, "reset"):
                expert.reset()
            obs = world.get_policy_observation()
            for _ in range(150):
                _, _, term, trunc, info = world.step(expert.act(obs))
                obs = world.get_policy_observation()
                if info.get("is_success"):
                    expert_wins += 1
                    break
                if term or trunc:
                    break
        expert_rate = expert_wins / 3.0
    else:
        expert_rate = 0.0
    metrics["expert_success_rate"] = expert_rate
    if expert_rate < MIN_EXPERT_SUCCESS_RATE:
        return _fail(
            layers,
            "solvability",
            "unsolvable",
            f"Expert success {expert_rate:.2f} < {MIN_EXPERT_SUCCESS_RATE:.2f}",
            metrics,
        )

    layers.append(LayerResult(layer="solvability", passed=True, message="Solvability checks passed."))
    return ValidationReport(passed=True, layers=layers, metrics=metrics)


def validate_free_code_in_sandbox(
    code_text: str,
    *,
    project_root: Path | None = None,
    timeout_sec: float = 30.0,
    replay_seeds: int = 5,
    replay_steps: int = 50,
) -> ValidationReport:
    """Run AST guard + isolated subprocess 7-layer validation on free-form Python world code."""
    violations = check_free_code_ast(code_text)
    if violations:
        msg = f"Free-code AST security/syntax violation: {'; '.join(violations)}"
        return _fail([], "program", "compile", msg)

    root = Path(project_root) if project_root is not None else DEFAULT_PROJECT_ROOT
    with tempfile.TemporaryDirectory(prefix="freecode_sandbox_") as tmp_dir:
        code_path = Path(tmp_dir) / "candidate_world.py"
        code_path.write_text(code_text, encoding="utf-8")

        cmd = [
            sys.executable,
            "-m",
            "harness.free_code_baseline",
            "--code-path",
            str(code_path),
            "--replay-seeds",
            str(replay_seeds),
            "--replay-steps",
            str(replay_steps),
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return _fail([], "program", "compile", f"Free-code sandbox timed out after {timeout_sec:.1f}s.")

        stdout = proc.stdout.strip()
        if stdout:
            try:
                return ValidationReport.model_validate_json(stdout.splitlines()[-1])
            except Exception as exc:
                return _fail([], "program", "compile", f"Failed to parse free-code validator output: {exc}")

        return _fail([], "program", "compile", f"Free-code validator produced no output: {proc.stderr.strip()}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a free-code Python world file.")
    parser.add_argument("--code-path", required=True, type=Path)
    parser.add_argument("--replay-seeds", type=int, default=5)
    parser.add_argument("--replay-steps", type=int, default=50)
    args = parser.parse_args()

    report = validate_free_code_in_process(
        args.code_path,
        replay_seeds=args.replay_seeds,
        replay_steps=args.replay_steps,
    )
    print(report.model_dump_json())
    return 0 if report.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
