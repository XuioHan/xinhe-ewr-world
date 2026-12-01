"""World bank persistence for validated EWR worlds and MJCF artifacts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from ewr.schema import EWR
from ewr.serialization import ewr_hash, ewr_to_json
from validators.types import ValidationReport


class WorldBank:
    """Stores validated EWR contracts, compiled MJCF XML, and validation reports."""

    def __init__(self, root_dir: Path | str = "world_bank") -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def save_world(
        self,
        task_id: str,
        ewr: EWR,
        mjcf_xml: str,
        report: ValidationReport,
        *,
        rounds_used: int,
        repaired: bool,
    ) -> Path:
        task_dir = self.root_dir / task_id
        task_dir.mkdir(parents=True, exist_ok=True)

        (task_dir / "ewr.json").write_text(ewr_to_json(ewr), encoding="utf-8")
        (task_dir / "model.xml").write_text(mjcf_xml, encoding="utf-8")
        (task_dir / "validation_report.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )

        metadata = {
            "task_id": task_id,
            "template": ewr.task.template,
            "ewr_hash": ewr_hash(ewr),
            "rounds_used": rounds_used,
            "repaired": repaired,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "metrics": report.metrics,
        }
        (task_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return task_dir
