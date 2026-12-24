"""Lightweight on-demand downloader for official `google-deepmind/mujoco_menagerie` robot CAD meshes.

Downloads ONLY the exact visual STL/OBJ meshes + XML reference files for the 4 core manipulation
robots (`franka_emika_panda`, `google_robot`, `trossen_wx250s`, `rethink_robotics_sawyer`) into
the gitignored directory `assets/menagerie/` (~10-25 MB total instead of cloning the full repo).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "assets" / "menagerie"

MENAGERIE_TARGETS: dict[str, dict[str, Any]] = {
    "franka": {
        "subdir": "franka_emika_panda",
        "xml_files": ["panda.xml"],
    },
    "google_robot": {
        "subdir": "google_robot",
        "xml_files": ["robot.xml"],
    },
    "widowx": {
        "subdir": "trossen_wx250s",
        "xml_files": ["wx250s.xml"],
    },
    "sawyer": {
        "subdir": "rethink_robotics_sawyer",
        "xml_files": ["sawyer.xml"],
    },
}


def _fetch_dir_listing(client: httpx.Client, repo_path: str) -> list[dict[str, Any]]:
    url = f"https://api.github.com/repos/google-deepmind/mujoco_menagerie/contents/{repo_path}"
    resp = client.get(url, headers={"Accept": "application/vnd.github.v3+json", "User-Agent": "xinhe-ewr-world"})
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, list) else []


def _download_file(client: httpx.Client, url: str, dest: Path, *, force: bool = False) -> bool:
    if dest.is_file() and dest.stat().st_size > 0 and not force:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = client.get(url, follow_redirects=True, headers={"User-Agent": "xinhe-ewr-world"})
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return True


def fetch_robot_menagerie(
    robot_key: str,
    *,
    out_root: Path = DEFAULT_OUT,
    force: bool = False,
    timeout: float = 45.0,
) -> dict[str, Any]:
    cfg = MENAGERIE_TARGETS[robot_key]
    subdir = cfg["subdir"]
    robot_dir = out_root / subdir
    assets_dir = robot_dir / "assets"
    downloaded = 0
    skipped = 0
    total_bytes = 0

    with httpx.Client(timeout=timeout) as client:
        root_items = _fetch_dir_listing(client, subdir)
        wanted_root = set(cfg["xml_files"]) | {"LICENSE"}
        for item in root_items:
            if item.get("type") == "file" and item.get("name") in wanted_root and item.get("download_url"):
                dest = robot_dir / item["name"]
                if _download_file(client, item["download_url"], dest, force=force):
                    downloaded += 1
                else:
                    skipped += 1
                total_bytes += dest.stat().st_size

        asset_items = _fetch_dir_listing(client, f"{subdir}/assets")
        for item in asset_items:
            if item.get("type") != "file" or not item.get("download_url"):
                continue
            name = str(item["name"])
            low = name.lower()
            if not low.endswith((".stl", ".obj", ".mtl", ".png")):
                continue
            dest = assets_dir / name
            if _download_file(client, item["download_url"], dest, force=force):
                downloaded += 1
            else:
                skipped += 1
            total_bytes += dest.stat().st_size

    return {
        "robot_key": robot_key,
        "subdir": subdir,
        "downloaded": downloaded,
        "skipped": skipped,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "assets_dir": str(assets_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch official MuJoCo Menagerie STL/OBJ meshes into assets/menagerie/")
    parser.add_argument("--robots", nargs="+", default=list(MENAGERIE_TARGETS.keys()), choices=list(MENAGERIE_TARGETS.keys()))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    results = []
    for rk in args.robots:
        print(f"[Menagerie] Fetching {rk} ({MENAGERIE_TARGETS[rk]['subdir']})...", flush=True)
        try:
            res = fetch_robot_menagerie(rk, out_root=args.out_dir, force=args.force)
            print(
                f"  -> OK: downloaded={res['downloaded']}, skipped={res['skipped']}, size={res['total_mb']} MB ({res['assets_dir']})",
                flush=True,
            )
            results.append(res)
        except Exception as exc:
            print(f"  -> WARN: failed to fetch {rk}: {exc}", flush=True)
            results.append({"robot_key": rk, "error": str(exc)})
    manifest = args.out_dir / "menagerie_manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Menagerie] Manifest saved -> {manifest}", flush=True)


if __name__ == "__main__":
    main()
