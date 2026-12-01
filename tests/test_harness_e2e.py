"""End-to-end Harness v0 closed-loop tests using FixtureMockAdapter and subprocess sandbox."""

from __future__ import annotations

import json
from pathlib import Path

from harness import PlaybookStore, run_harness


def test_harness_v0_end_to_end_repair_and_playbook(tmp_path: Path) -> None:
    world_bank_dir = tmp_path / "world_bank"
    playbook_path = tmp_path / "playbook.json"

    result = run_harness(
        adapter_name="mock",
        world_bank_dir=world_bank_dir,
        playbook_path=playbook_path,
        max_rounds=3,
        max_cost_usd=1.0,
        replay_seeds=5,
        verbose=True,
    )

    assert result.total_tasks == 5
    assert result.passed_tasks == 5
    assert result.repair_success_rate == 1.0
    assert result.pass_at_1 == 0.6  # 3 create tasks pass Round 1; 2 fault tasks pass Round 2

    by_id = {r.task_id: r for r in result.results}
    for tid in ("push_01", "pick_place_01", "drawer_01"):
        assert by_id[tid].passed is True
        assert by_id[tid].rounds_used == 1
        assert by_id[tid].repaired is False

    for tid in ("push_fix_clipping", "push_fix_unreachable"):
        assert by_id[tid].passed is True
        assert by_id[tid].rounds_used == 2
        assert by_id[tid].repaired is True
        assert by_id[tid].error_categories == ["geometry"]

    # Verify all 5 worlds persisted cleanly.
    for tid in by_id:
        tdir = world_bank_dir / tid
        assert (tdir / "ewr.json").exists()
        assert (tdir / "model.xml").exists()
        assert (tdir / "validation_report.json").exists()
        meta = json.loads((tdir / "metadata.json").read_text(encoding="utf-8"))
        assert meta["task_id"] == tid

    # Verify playbook recorded both geometry repair lessons.
    pb = PlaybookStore(playbook_path)
    assert len(pb.doc.entries) == 2
    assert all(e.category == "geometry" for e in pb.doc.entries)
