"""CLI entrypoint used by the subprocess sandbox to run 7-layer validation."""

from __future__ import annotations

import argparse
from pathlib import Path

from validators.pipeline import validate_ewr


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate an EWR JSON file across 7 layers.")
    parser.add_argument("--ewr-path", required=True, type=Path, help="Path to EWR JSON file.")
    parser.add_argument("--replay-seeds", type=int, default=5, help="Number of deterministic replay seeds.")
    parser.add_argument("--replay-steps", type=int, default=50, help="Steps per deterministic replay seed.")
    args = parser.parse_args()

    raw_text = args.ewr_path.read_text(encoding="utf-8")
    report = validate_ewr(
        raw_text,
        replay_seeds=args.replay_seeds,
        replay_steps=args.replay_steps,
    )
    print(report.model_dump_json())
    return 0 if report.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
