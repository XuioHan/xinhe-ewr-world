"""CLI for iso-budget frozen Harness A/B evaluation on an unseen test split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adapters.manual_bridge_adapter import ManualBridgeAdapter
from adapters.mock_adapter import FixtureMockAdapter
from adapters.openai_adapter import OpenAICompatibleAdapter
from benchmarks.dataset_schema import DatasetSplitManifest
from benchmarks.preregistration import DEFAULT_PREREG_PATH, load_preregistration
from harness.frozen_ab import FrozenHarnessSpec, run_frozen_harness_ab, seal_frozen_spec
from harness.promote import compute_validator_hash


def _make_adapter_factory(adapter_name: str):
    def factory(vtasks, max_cost_usd: float):
        if adapter_name == "mock":
            return FixtureMockAdapter(video_tasks=vtasks, max_cost_usd=max_cost_usd)
        if adapter_name == "manual":
            return ManualBridgeAdapter(max_cost_usd=max_cost_usd)
        if adapter_name == "openai":
            return OpenAICompatibleAdapter(max_cost_usd=max_cost_usd)
        raise ValueError(f"Unsupported adapter: {adapter_name}")

    return factory


def main() -> int:
    parser = argparse.ArgumentParser(description="Run iso-budget frozen Harness A/B comparison.")
    parser.add_argument("--test-manifest", required=True, type=Path)
    parser.add_argument("--preregistration", type=Path, default=DEFAULT_PREREG_PATH)
    parser.add_argument("--adapter", choices=["mock", "manual", "openai"], default="mock")
    parser.add_argument("--fixed-playbook", type=Path, default=None)
    parser.add_argument("--evolved-playbook", type=Path, default=None)
    parser.add_argument("--max-calls", type=int, default=30)
    parser.add_argument("--max-tokens", type=int, default=50_000)
    parser.add_argument("--max-cost-usd", type=float, default=1.0)
    parser.add_argument("--runs-root", type=Path, default=Path("harness_runs"))
    parser.add_argument("--run-id", type=str, default="frozen_ab")
    parser.add_argument("--json-out", type=Path, default=Path("harness_runs/frozen_ab/report.json"))
    parser.add_argument("--md-out", type=Path, default=Path("harness_runs/frozen_ab/report.md"))
    args = parser.parse_args()

    prereg = load_preregistration(args.preregistration)
    manifest = DatasetSplitManifest.model_validate_json(args.test_manifest.read_text(encoding="utf-8"))
    vhash = compute_validator_hash()

    fixed_spec = seal_frozen_spec(
        FrozenHarnessSpec(
            name="fixed_harness",
            adapter_name=args.adapter,
            playbook_mode="none",
            playbook_path=str(args.fixed_playbook) if args.fixed_playbook else None,
            max_rounds=3,
            max_calls=args.max_calls,
            max_total_tokens=args.max_tokens,
            max_cost_usd=args.max_cost_usd,
            validator_sha256=vhash,
        )
    )
    evolved_spec = seal_frozen_spec(
        FrozenHarnessSpec(
            name="evolved_harness",
            adapter_name=args.adapter,
            playbook_mode="cross_task",
            playbook_path=str(args.evolved_playbook) if args.evolved_playbook else None,
            max_rounds=3,
            max_calls=args.max_calls,
            max_total_tokens=args.max_tokens,
            max_cost_usd=args.max_cost_usd,
            validator_sha256=vhash,
        )
    )

    result = run_frozen_harness_ab(
        test_manifest=manifest,
        prereg=prereg,
        fixed_spec=fixed_spec,
        evolved_spec=evolved_spec,
        adapter_factory=_make_adapter_factory(args.adapter),
        runs_root=args.runs_root,
        run_id=args.run_id,
        expected_validator_sha256=vhash,
        base_dir=REPO_ROOT,
    )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    args.md_out.write_text(result["markdown"], encoding="utf-8")
    print(result["markdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
