"""Filesystem resolution for the scoring layer.

The upstream evalkit kept three environment roots here (alignment results, DROID scene
metadata, rollouts). In RobotArena360 every scene input comes from the asset release layout
(:mod:`robotarena360.paths`), so this module only maps scene ids onto that layout:

    <assets>/<scene>/metadata/lang.txt                     instruction (fallback)
    <assets>/_global/task_mapping.json                     instruction (preferred)
    <assets>/<scene>/metadata/masks/physical_properties.json   object rows
    <assets>/<scene>/metadata/physical_properties.json         object rows (some scenes)
    <assets>/<scene>/metadata/masks/result.json                object rows (fallback)
    <assets>/<scene>/alignment/operation_surface_plane_fit.json  fitted table
    <assets>/<scene>/metadata/{intrinsics,extrinsics}.npy      camera (review/video only)

Rollouts are never located implicitly: every discovery call takes an explicit run
directory. The maintainer tools (``python -m robotarena360.scoring ...``) read a default
from ``RA360_ROLLOUT_ROOT`` and write under ``RA360_SCORING_OUT`` (default
``./results/scoring``).
"""

from __future__ import annotations

import os
from pathlib import Path

from robotarena360 import paths as ra_paths

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = PACKAGE_ROOT / "task_specs"

OUT_DIR = Path(os.environ.get("RA360_SCORING_OUT", "results/scoring"))
ROLLOUT_ROOT: Path | None = (
    Path(os.environ["RA360_ROLLOUT_ROOT"]) if os.environ.get("RA360_ROLLOUT_ROOT") else None
)


def assets_root(explicit: str | os.PathLike | None = None) -> Path:
    return Path(ra_paths.resolve_assets_root(str(explicit) if explicit else None))


def scene_paths(scene: str, root: str | os.PathLike | None = None) -> ra_paths.ScenePaths:
    return ra_paths.ScenePaths(str(assets_root(root)), scene)


def scene_meta_dir(scene: str, root=None) -> Path:
    return Path(scene_paths(scene, root).metadata_dir)


def task_mapping_json(root=None) -> Path:
    return Path(assets_root(root)) / ra_paths.GLOBAL_DIR / "task_mapping.json"


def lang_txt(scene: str, root=None) -> Path:
    return Path(scene_paths(scene, root).lang_txt)


def physical_properties_json(scene: str, root=None) -> Path:
    return scene_meta_dir(scene, root) / "masks" / "physical_properties.json"


def root_physical_properties_json(scene: str, root=None) -> Path:
    """Some scenes only carry the enrichment file at the metadata root."""
    return scene_meta_dir(scene, root) / "physical_properties.json"


def result_json(scene: str, root=None) -> Path:
    return scene_meta_dir(scene, root) / "masks" / "result.json"


def plane_fit_json(scene: str, root=None) -> Path:
    return Path(scene_paths(scene, root).operation_surface_json)


def intrinsics_npy(scene: str, root=None) -> Path:
    return scene_meta_dir(scene, root) / "intrinsics.npy"


def extrinsics_npy(scene: str, root=None) -> Path:
    return scene_meta_dir(scene, root) / "extrinsics.npy"
