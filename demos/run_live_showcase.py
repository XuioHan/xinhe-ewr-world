"""One-click showcase summarizing 6 fault-repair lessons and launching 3D hidden composite demo."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from adapters import FixtureMockAdapter
from benchmarks import load_selection_tasks
from ewr.serialization import ewr_json_schema
from harness.playbook import PlaybookStore
from validators import validate_ewr

FAULT_TASK_IDS = (
    "push_fix_clipping",
    "push_fix_unreachable",
    "pick_fix_invalid_physics",
    "drawer_fix_handle_out",
    "pick_fix_obs_leakage",
    "push_fix_trivial_goal",
)


def print_showcase_summary() -> None:
    tasks = {t.task_id: t for t in load_selection_tasks(include_hidden=False)}
    playbook = PlaybookStore(ROOT_DIR / "playbook.json")
    pb_entries = playbook.doc.entries

    print("=== 6-Fault Repair & Playbook Summary ===")
    print(f"{'Task ID':<26} | {'R1 Failed Layer':<16} | {'R2 Status':<10} | {'Playbook Match'}")
    print("-" * 88)

    for tid in FAULT_TASK_IDS:
        spec = tasks[tid]
        adapter = FixtureMockAdapter(tasks=[spec])
        msgs = [{"role": "user", "content": f"TASK_ID: {tid}"}]
        r1 = adapter.generate("ewr_generator", msgs, ewr_json_schema(), 2048, 1.0, seed=0)
        rep1 = validate_ewr(r1.content, replay_seeds=2, replay_steps=20)

        msgs.append({"role": "assistant", "content": r1.content})
        msgs.append({"role": "user", "content": f"VALIDATION_DIAGNOSTIC: {rep1.summary_text()}"})
        r2 = adapter.generate("ewr_repair", msgs, ewr_json_schema(), 2048, 1.0, seed=1)
        rep2 = validate_ewr(r2.content, replay_seeds=2, replay_steps=20)

        r1_tag = f"{rep1.failed_layer}/{rep1.error_category}"
        r2_tag = "PASS" if rep2.passed else "FAIL"
        matched_pb = next(
            (
                f"{e.id} ({e.category}|{e.template})"
                for e in pb_entries
                if e.category == rep1.error_category and e.template == spec.template
            ),
            "pending (run harness)",
        )
        print(f"{tid:<26} | {r1_tag:<16} | {r2_tag:<10} | {matched_pb}")

    outputs_dir = ROOT_DIR / "demos" / "outputs"
    print("\n=== Rendered Demo Assets ===")
    for name in (
        "drawer_open_and_close_demo.mp4",
        "hidden_drawer_then_place_demo.mp4",
        "hidden_clear_then_drawer_demo.mp4",
        "multistage_composite_storyboard.png",
        "repairs_trio_comparison.png",
    ):
        p = outputs_dir / name
        status = f"{p.stat().st_size / 1024:.1f} KB" if p.exists() else "MISSING"
        print(f"- {p} ({status})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 6-fault showcase summary and optional 3D viewer.")
    parser.add_argument("--headless", action="store_true", help="Print summary and paths without opening GUI.")
    parser.add_argument("--task", default="hidden_drawer_then_place", help="Task to show in 3D viewer.")
    args = parser.parse_args()

    print_showcase_summary()

    if not args.headless:
        cmd = [
            sys.executable,
            str(ROOT_DIR / "demos" / "view_interactive.py"),
            "--task",
            args.task,
            "--loop",
        ]
        return subprocess.call(cmd, cwd=str(ROOT_DIR))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
