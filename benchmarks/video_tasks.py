"""Real-video prefix + short intent prompt task specifications and loaders."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

VIDEO_MANIFESTS_DIR = Path(__file__).resolve().parent / "video_manifests"
DEV20_MANIFEST = VIDEO_MANIFESTS_DIR / "dev20.json"
INTENT20_MANIFEST = VIDEO_MANIFESTS_DIR / "intent20.json"


def infer_template_from_intent(
    intent_prompt: str,
) -> Literal["push", "pick_place", "drawer"]:
    """Infer interactive manipulation template from a concise Chinese/English intent cue."""
    text = intent_prompt.strip().lower()
    if any(tok in text for tok in ("抽屉", "拉开", "推回抽屉", "合上抽屉", "drawer")):
        return "drawer"
    if any(
        tok in text
        for tok in ("抓取", "抓起", "拿起", "放进", "放到", "堆叠", "pick", "place", "grasp", "stack")
    ):
        return "pick_place"
    return "push"


class VideoTaskSpec(BaseModel):
    """Task contract conditioned on a REAL video prefix plus a short language intent cue."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1)
    intent_prompt: str = Field(default="", max_length=500)
    template: Literal["push", "pick_place", "drawer", "composite"] = "push"
    category: str = "video_create"
    split: Literal["dev", "val", "hidden", "custom"] = "dev"
    video_path: str | None = None
    video_sha256: str | None = None
    prefix_frames: int = Field(default=6, ge=2, le=18000)
    cut_frame: int | None = Field(default=None, ge=0)
    sample_frames: int = Field(default=6, ge=2, le=12)
    input_speed: float = Field(default=1.0, gt=0.0, le=10.0)
    max_steps: int = Field(default=150, ge=10, le=1000)
    workspace_min: tuple[float, float, float] = (-0.30, -0.30, 0.012)
    workspace_max: tuple[float, float, float] = (0.30, 0.30, 0.30)
    sol_run_dir: str | None = None
    fault_hint: str | None = None
    action_condition_path: str | None = None
    camera_calibration: dict[str, Any] | None = None

    @property
    def description(self) -> str:
        if self.intent_prompt.strip():
            return self.intent_prompt.strip()
        return f"Infer physical manipulation world from real video prefix '{self.task_id}'."


def _resolve_real_video_path(video_root: Path | None, episode_id: str) -> str | None:
    if video_root is None:
        return None
    candidates = [
        video_root / episode_id / "prefix.mp4",
        video_root / episode_id / "full.mp4",
        video_root / f"{episode_id}.mp4",
    ]
    for path in candidates:
        if path.is_file():
            return str(path.resolve())
    return str((video_root / episode_id / "full.mp4").resolve())


def load_intent20_video_tasks(
    *,
    video_root: Path | str | None = None,
    sol_runs_dir: Path | str | None = None,
    dev_manifest: Path = DEV20_MANIFEST,
    intent_manifest: Path = INTENT20_MANIFEST,
    blind: bool = False,
    limit: int | None = None,
) -> list[VideoTaskSpec]:
    """Load the 20 real RoboNet Dev20 + Intent20 video-prefix tasks as VideoTaskSpec items."""
    dev_data = json.loads(Path(dev_manifest).read_text(encoding="utf-8"))
    selected = dev_data["selected"]
    rows = [
        dict(id=item["id"], sha256=item["sha256"], cut=int(item["prefix_frames"]) - 1)
        for item in selected
    ]
    from trajectory_harness.intent import instructions as load_intent_map

    cue_map = load_intent_map(rows, path=Path(intent_manifest))

    vroot = Path(video_root) if video_root is not None else None
    sroot = Path(sol_runs_dir) if sol_runs_dir is not None else None

    tasks: list[VideoTaskSpec] = []
    for item in selected:
        ep_id = item["id"]
        cut = int(item["prefix_frames"]) - 1
        cue = "" if blind else cue_map[ep_id]
        sol_dir: str | None = None
        if sroot is not None and (sroot / ep_id).is_dir():
            sol_dir = str((sroot / ep_id).resolve())
        tasks.append(
            VideoTaskSpec(
                task_id=ep_id,
                intent_prompt=cue,
                template=infer_template_from_intent(cue),
                category="video_create",
                split="dev",
                video_path=_resolve_real_video_path(vroot, ep_id),
                video_sha256=item["sha256"],
                prefix_frames=int(item["prefix_frames"]),
                cut_frame=cut,
                sample_frames=6,
                sol_run_dir=sol_dir,
            )
        )
    return tasks[:limit] if limit is not None else tasks


def make_custom_video_task(
    video_path: Path | str,
    intent_prompt: str,
    *,
    task_id: str | None = None,
    prefix_frames: int = 6,
    sample_frames: int = 6,
    template: Literal["push", "pick_place", "drawer", "composite"] | None = None,
    sol_run_dir: Path | str | None = None,
    category: str = "video_create",
) -> VideoTaskSpec:
    """Wrap any local real .mp4 video prefix + short language prompt as a VideoTaskSpec."""
    path = Path(video_path).resolve()
    sha = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    tid = task_id or path.stem
    chosen_template = template or infer_template_from_intent(intent_prompt)
    return VideoTaskSpec(
        task_id=tid,
        intent_prompt=intent_prompt.strip(),
        template=chosen_template,
        category=category,
        split="custom",
        video_path=str(path),
        video_sha256=sha,
        prefix_frames=prefix_frames,
        cut_frame=prefix_frames - 1,
        sample_frames=min(sample_frames, prefix_frames),
        sol_run_dir=str(Path(sol_run_dir).resolve()) if sol_run_dir is not None else None,
    )


def load_video_task_file(path: Path | str) -> list[VideoTaskSpec]:
    """Load one or more VideoTaskSpec items from a YAML or JSON file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    raw: Any = json.loads(text) if p.suffix.lower() == ".json" else yaml.safe_load(text)
    if isinstance(raw, list):
        return [VideoTaskSpec.model_validate(item) for item in raw]
    if isinstance(raw, dict) and "tasks" in raw and isinstance(raw["tasks"], list):
        return [VideoTaskSpec.model_validate(item) for item in raw["tasks"]]
    return [VideoTaskSpec.model_validate(raw)]


def video_task_from_benchmark_sample(
    sample: Any,
    *,
    base_dir: Path | None = None,
    category: str = "video_create",
) -> VideoTaskSpec:
    """Convert a VideoBenchmarkSample into VideoTaskSpec via strictly stripped AgentInputBundle."""
    from benchmarks.dataset_schema import resolve_sample_path

    bundle = sample.to_agent_input()
    vpath = resolve_sample_path(bundle.prefix_video_path, base_dir)
    apath = resolve_sample_path(bundle.action_condition_path, base_dir)
    template = bundle.task_family if bundle.task_family in ("push", "pick_place", "drawer") else "push"
    return VideoTaskSpec(
        task_id=bundle.sample_id,
        intent_prompt=bundle.intent_text,
        template=template,  # type: ignore[arg-type]
        category=category,
        split="dev",
        video_path=vpath.as_posix() if vpath is not None else bundle.prefix_video_path,
        prefix_frames=bundle.prefix_frames,
        cut_frame=bundle.prefix_frames - 1,
        sample_frames=min(6, bundle.prefix_frames),
        input_speed=1.0,
        action_condition_path=apath.as_posix() if apath is not None else bundle.action_condition_path,
        camera_calibration=bundle.camera_calibration.model_dump(mode="json"),
    )
