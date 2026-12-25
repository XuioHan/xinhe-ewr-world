"""Read completed Sol video-prefix runs only. No model calls, no changes to frozen results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent.parent.parent


def read(p: Path):
    return json.loads(p.read_text(encoding="utf8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--v14",
        action="store_true",
        help="Compare with v1.4 as a descriptive reference only",
    )
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    new = args.runs_dir / "intent20"
    control = (
        ROOT.parent / "harness_sol_base_v1_4_dev20" / "runs" / "sol_base_v1_4_dev20"
        if args.v14
        else args.runs_dir / "blind20"
    )
    for directory in [new, control]:
        if not (directory / "summary.json").exists():
            parser.error(f"Missing results at {directory}")
    ref, exp = [read(d / "batch.json") for d in [control, new]]
    if (
        ref["rows"] != exp["rows"]
        or exp["mode"] != "intent20"
        or (not args.v14 and (ref["mode"] != "blind20" or ref["sha256"] != exp["sha256"]))
    ):
        parser.error("Incompatible run modes, code or samples")
    a, b = [read(d / "summary.json") for d in [control, new]]
    rows = []
    for row in exp["rows"]:
        n = row["id"]
        x, y = a.get(n, {}), b.get(n, {})
        record = dict(id=n, base=x.get("status", "missing"), intent=y.get("status", "missing"))
        for prefix, obj in [("base", x), ("intent", y)]:
            condition = obj.get("selection", {}).get("future", {}).get("condition") or {}
            record[prefix + "_outcome"] = condition.get("outcome")
            record[prefix + "_palm"] = obj.get("manual_palm", {}).get("selected", {}).get("ade_256px")
            record[prefix + "_ade"] = obj.get("selected", {}).get("ade_256px")
        record["same_initialization"] = all(
            (control / n / "history" / name).is_file()
            and (new / n / "history" / name).is_file()
            and read(control / n / "history" / name) == read(new / n / "history" / name)
            for name in ["model.json", "cut_state.json"]
        )
        rows.append(record)
    out = new / ("paired_v14.csv" if args.v14 else "paired_blind.csv")
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(
        "completed",
        sum(r["intent"] == "ok" for r in rows),
        "/",
        len(rows),
        "accepted",
        sum(r["intent_outcome"] == "accepted" for r in rows),
    )
    for metric in ["palm", "ade"]:
        valid = [
            r
            for r in rows
            if r["base"] == r["intent"] == "ok"
            and r["base_" + metric] is not None
            and r["intent_" + metric] is not None
        ]
        for label, group in [
            ("paired", valid),
            ("matched initial state", [r for r in valid if r["same_initialization"]]),
        ]:
            if group:
                print(
                    metric,
                    label,
                    len(group),
                    *[round(statistics.mean(r[k + "_" + metric] for r in group), 3) for k in ("base", "intent")],
                )
    print(out)


if __name__ == "__main__":
    main()
