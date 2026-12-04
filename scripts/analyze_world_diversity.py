"""Offline structural diversity statistics across validated world banks."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ewr.serialization import ewr_from_json

DEFAULT_WORLD_DIRS = ("world_bank", "world_bank_hard", "world_bank_hidden")


def analyze_world_banks(
    world_dirs: tuple[str | Path, ...] | list[str | Path] = DEFAULT_WORLD_DIRS,
    *,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Scan validated world banks and compute structural & physical diversity statistics."""
    base = Path(root_dir) if root_dir is not None else ROOT_DIR
    ewr_paths: list[Path] = []
    for wd in world_dirs:
        wpath = Path(wd)
        if not wpath.is_absolute():
            wpath = base / wpath
        if not wpath.exists():
            continue
        for sub in sorted(wpath.iterdir()):
            f = sub / "ewr.json"
            if sub.is_dir() and f.exists():
                ewr_paths.append(f)

    template_counts: Counter[str] = Counter()
    obj_count_dist: Counter[int] = Counter()
    stage_count_dist: Counter[int] = Counter()
    signature_counts: Counter[str] = Counter()
    static_obstacle_worlds = 0
    multistage_worlds = 0
    masses: list[float] = []
    frictions: list[float] = []
    per_world: list[dict[str, Any]] = []

    for path in ewr_paths:
        ewr = ewr_from_json(path.read_text(encoding="utf-8"))
        template = ewr.task.template
        num_objects = len(ewr.entities.objects)
        num_fixtures = len(ewr.entities.fixtures)
        has_static = any(not o.movable for o in ewr.entities.objects)
        num_stages = len(ewr.task.stages) if ewr.task.stages else 1

        template_counts[template] += 1
        obj_count_dist[num_objects] += 1
        stage_count_dist[num_stages] += 1
        if has_static:
            static_obstacle_worlds += 1
        if num_stages > 1:
            multistage_worlds += 1

        for o in ewr.entities.objects:
            masses.append(float(o.mass))
            frictions.append(float(o.friction[0]))
        for fx in ewr.entities.fixtures:
            masses.append(float(fx.mass))
            frictions.append(float(fx.friction[0]))

        sig = f"({template}, objs={num_objects}, fixtures={num_fixtures}, static={has_static}, stages={num_stages})"
        signature_counts[sig] += 1

        per_world.append(
            {
                "task_id": ewr.task.task_id,
                "template": template,
                "num_objects": num_objects,
                "num_fixtures": num_fixtures,
                "has_static_obstacle": has_static,
                "num_stages": num_stages,
                "signature": sig,
            }
        )

    total = len(ewr_paths)
    entropy = 0.0
    if total > 0:
        for cnt in signature_counts.values():
            p = cnt / total
            entropy -= p * math.log(p)
    max_entropy = math.log(len(signature_counts)) if len(signature_counts) > 1 else 1.0
    norm_entropy = (entropy / max_entropy) if max_entropy > 0 else 0.0

    return {
        "total_worlds": total,
        "template_distribution": dict(sorted(template_counts.items())),
        "object_count_distribution": {str(k): v for k, v in sorted(obj_count_dist.items())},
        "stage_count_distribution": {str(k): v for k, v in sorted(stage_count_dist.items())},
        "static_obstacle_worlds": static_obstacle_worlds,
        "static_obstacle_ratio": (static_obstacle_worlds / total) if total else 0.0,
        "multistage_worlds": multistage_worlds,
        "multistage_ratio": (multistage_worlds / total) if total else 0.0,
        "mass_range": {
            "min": min(masses) if masses else None,
            "max": max(masses) if masses else None,
            "mean": (sum(masses) / len(masses)) if masses else None,
        },
        "sliding_friction_range": {
            "min": min(frictions) if frictions else None,
            "max": max(frictions) if frictions else None,
            "mean": (sum(frictions) / len(frictions)) if frictions else None,
        },
        "unique_structural_signatures": len(signature_counts),
        "structural_signature_counts": dict(signature_counts.most_common()),
        "shannon_diversity_entropy": entropy,
        "normalized_diversity_entropy": norm_entropy,
        "worlds": per_world,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze structural diversity across validated world banks.")
    parser.add_argument("--dirs", nargs="+", default=list(DEFAULT_WORLD_DIRS))
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT_DIR / "logs" / "world_diversity_report.json",
    )
    args = parser.parse_args()

    report = analyze_world_banks(args.dirs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"=== World Bank Structural Diversity ({report['total_worlds']} worlds) ===")
    print(f"Templates          : {report['template_distribution']}")
    print(f"Object Counts      : {report['object_count_distribution']}")
    print(f"Stage Counts       : {report['stage_count_distribution']}")
    print(
        f"Static Obstacles   : {report['static_obstacle_worlds']}/{report['total_worlds']} "
        f"({report['static_obstacle_ratio']:.1%})"
    )
    print(
        f"Multi-stage Worlds : {report['multistage_worlds']}/{report['total_worlds']} "
        f"({report['multistage_ratio']:.1%})"
    )
    mr = report["mass_range"]
    fr = report["sliding_friction_range"]
    print(f"Mass Range (kg)    : min={mr['min']}, max={mr['max']}, mean={mr['mean']:.3f}" if mr["min"] is not None else "Mass Range: N/A")
    print(f"Friction Range     : min={fr['min']}, max={fr['max']}, mean={fr['mean']:.3f}" if fr["min"] is not None else "Friction Range: N/A")
    print(
        f"Unique Signatures  : {report['unique_structural_signatures']} | "
        f"Shannon Entropy: {report['shannon_diversity_entropy']:.4f} "
        f"(Normalized: {report['normalized_diversity_entropy']:.4f})"
    )
    print(f"Report saved       : {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
