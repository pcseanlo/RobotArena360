"""Resolve per-scene asset paths from the RobotArena360 asset release layout.

The Hugging Face dataset ``pcseanlo/RobotArena360_Assets`` is laid out as::

    <assets_root>/
      _global/
        task_mapping.json
        sysid/shared_sysid_v2.json
        sysid/shared_sysid_v3_balanced.json
      <scene>/
        interactable_background_assets/   gaussian_trimmed.ply, collider.glb
        alignment/                        aligned_pose_refined.npy,
                                          aligned_pose_scene_scale_refined.npy,
                                          operation_surface_plane_fit.json,
                                          operation_surface_shadow_v2.json,
                                          cropped_collision/
        metadata/                         intrinsics.npy, extrinsics.npy, joints.npy,
                                          lang.txt, masks/*.json
        assets/                           image_XXXX_segmented.glb
        scene_background/                 tabletop_hybrid/surface_texture.png

The evaluator consumes a scene through ``--scene-root <assets_root>/<scene>`` and derives
every file below from that folder; this module exists so the runner, the tests and the
download tooling agree on the layout and can validate it before a run starts.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass


ASSETS_ROOT_ENV = "ROBOTARENA360_ASSETS"

BACKGROUND_DIR = "interactable_background_assets"
ALIGNMENT_DIR = "alignment"
METADATA_DIR = "metadata"
OBJECTS_DIR = "assets"
SCENE_BACKGROUND_DIR = "scene_background"
GLOBAL_DIR = "_global"

REQUIRED_SCENE_FILES = (
    os.path.join(BACKGROUND_DIR, "collider.glb"),
    os.path.join(ALIGNMENT_DIR, "aligned_pose_refined.npy"),
    os.path.join(ALIGNMENT_DIR, "aligned_pose_scene_scale_refined.npy"),
    os.path.join(ALIGNMENT_DIR, "operation_surface_plane_fit.json"),
    os.path.join(ALIGNMENT_DIR, "operation_surface_shadow_v2.json"),
    os.path.join(METADATA_DIR, "intrinsics.npy"),
    os.path.join(METADATA_DIR, "extrinsics.npy"),
    os.path.join(METADATA_DIR, "joints.npy"),
    os.path.join(METADATA_DIR, "lang.txt"),
    os.path.join(METADATA_DIR, "masks", "result.json"),
    os.path.join(METADATA_DIR, "masks", "transformations.json"),
)


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ASSETS_DIRNAME = "RobotArena360_assets"
DEFAULT_ASSETS_ROOT = os.path.join(REPO_ROOT, DEFAULT_ASSETS_DIRNAME)


def resolve_assets_root(explicit: str | None = None) -> str:
    """Locate the asset release directory.

    Resolution order: an explicit value (``assets.root`` in the merged config, which
    ``configs/local.yaml`` can set once, or ``--assets-root``), then the
    ``ROBOTARENA360_ASSETS`` environment variable, then ``<repo>/RobotArena360_assets``,
    where ``scripts/download_assets.sh`` puts the download by default.
    """
    candidates = [
        ("assets.root / --assets-root", explicit),
        (ASSETS_ROOT_ENV, os.environ.get(ASSETS_ROOT_ENV)),
        ("default", DEFAULT_ASSETS_ROOT),
    ]
    for source, value in candidates:
        if not value:
            continue
        root = os.path.abspath(os.path.expanduser(os.path.expandvars(str(value))))
        if os.path.isdir(root):
            return root
        if source != "default":
            raise FileNotFoundError(f"Assets root from {source} does not exist: {root}")
    raise FileNotFoundError(
        f"No assets found. Run scripts/download_assets.sh (default location {DEFAULT_ASSETS_ROOT}), "
        "or point at an existing download with assets.root in configs/local.yaml, --assets-root, "
        f"or {ASSETS_ROOT_ENV}."
    )


@dataclass(frozen=True)
class ScenePaths:
    """Every file the evaluator reads for one scene."""

    assets_root: str
    scene: str

    @property
    def scene_root(self) -> str:
        return os.path.join(self.assets_root, self.scene)

    @property
    def splat_dir(self) -> str:
        return os.path.join(self.scene_root, BACKGROUND_DIR)

    def splat_ply(self, name: str = "gaussian_trimmed.ply") -> str:
        return os.path.join(self.splat_dir, name)

    @property
    def collider_glb(self) -> str:
        return os.path.join(self.splat_dir, "collider.glb")

    @property
    def alignment_dir(self) -> str:
        return os.path.join(self.scene_root, ALIGNMENT_DIR)

    @property
    def aligned_pose(self) -> str:
        return os.path.join(self.alignment_dir, "aligned_pose_refined.npy")

    @property
    def scene_scale(self) -> str:
        return os.path.join(self.alignment_dir, "aligned_pose_scene_scale_refined.npy")

    @property
    def operation_surface_json(self) -> str:
        return os.path.join(self.alignment_dir, "operation_surface_plane_fit.json")

    @property
    def shadow_receiver_json(self) -> str:
        return os.path.join(self.alignment_dir, "operation_surface_shadow_v2.json")

    @property
    def cropped_collision_dir(self) -> str:
        return os.path.join(self.alignment_dir, "cropped_collision")

    @property
    def metadata_dir(self) -> str:
        return os.path.join(self.scene_root, METADATA_DIR)

    @property
    def objects_dir(self) -> str:
        return os.path.join(self.scene_root, OBJECTS_DIR)

    @property
    def scene_background_dir(self) -> str:
        return os.path.join(self.scene_root, SCENE_BACKGROUND_DIR)

    @property
    def lang_txt(self) -> str:
        return os.path.join(self.metadata_dir, "lang.txt")

    def instruction(self) -> str:
        with open(self.lang_txt, encoding="utf-8") as handle:
            return handle.read().strip()

    def missing(self, splat_ply_name: str = "gaussian_trimmed.ply") -> list[str]:
        """Relative paths of required files that are absent."""
        required = list(REQUIRED_SCENE_FILES) + [os.path.join(BACKGROUND_DIR, splat_ply_name)]
        return [rel for rel in required if not os.path.isfile(os.path.join(self.scene_root, rel))]


def global_dir(assets_root: str) -> str:
    return os.path.join(assets_root, GLOBAL_DIR)


def sysid_profile_json(assets_root: str, name: str = "shared_sysid_v2.json") -> str:
    return os.path.join(global_dir(assets_root), "sysid", name)


def task_mapping(assets_root: str) -> dict[str, str]:
    path = os.path.join(global_dir(assets_root), "task_mapping.json")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def list_scenes(assets_root: str) -> list[str]:
    """Scene folders present under the assets root, sorted by their numeric id."""
    scenes = [
        name
        for name in os.listdir(assets_root)
        if os.path.isdir(os.path.join(assets_root, name, METADATA_DIR))
    ]

    def key(name: str) -> tuple[str, int]:
        digits = "".join(ch for ch in name if ch.isdigit())
        return (name.rstrip("0123456789"), int(digits) if digits else -1)

    return sorted(scenes, key=key)
