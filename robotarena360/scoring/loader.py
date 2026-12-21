"""Loading of ``*_sim_stats.npz`` rollouts.

See SPEC.md section 1.2 for the schema and section 1.3 for the traps this module exists
to absorb: the pad midpoint rather than ``ee_pos``, warm-up steps, and bbox handling.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from . import paths as _paths

# Steps 0..4 have time_s < 0; they are warm-up and never define rest state.
WARMUP_STEPS = 5

_EPISODE_RE = re.compile(
    r"^(?P<scene>[a-z0-9]+)_(?P<date>\d{8})_(?P<time>\d{6})_"
    r"(?P<robot>\w+?)_(?P<episode>ep\d+)_(?P<tag>.+)_sim_stats$"
)

# Legacy rollout folders (pre-ra360) carried a model suffix that named nothing:
# "<scene>_<ts>_gr00t_default". Current folders are "<scene>_<ts>_<model>[_<pi profile>]".
_LEGACY_POLICY_ALIASES = {
    "pi_official_droid_jointpos": "pi",
    "pi_official_droid": "pi",
    "pi_pi0_fast_droid_jointpos": "pi",
    "gr00t_default": "gr00t",
    "molmoact2_default": "molmoact2",
    "galaxea_default": "galaxea",
    "cosmos3_default": "cosmos3",
    "rldx_default": "rldx",
}
_FOLDER_RE = re.compile(r"^(?P<scene>[a-z0-9]+)_(?P<date>\d{8})_(?P<time>\d{6})_(?P<policy>.+)$")


@dataclass(frozen=True)
class EpisodeId:
    """Identity parsed from the rollout directory and filename."""

    scene: str
    policy: str
    run: str  # <date>_<time> of the rollout process
    episode: str = "ep00"  # epNN token; several episodes share one run timestamp

    @property
    def key(self) -> str:
        return f"{self.scene}/{self.policy}/{self.run}/{self.episode}"

    def __str__(self) -> str:  # pragma: no cover - display only
        return self.key


class Episode:
    """One rollout: the npz arrays plus the derived quantities everything else needs."""

    def __init__(self, path: Path, data: dict[str, np.ndarray], ident: EpisodeId):
        self.path = path
        self.id = ident
        self._d = data

    # ------------------------------------------------------------------ loading

    @classmethod
    def from_npz(cls, path: str | Path) -> "Episode":
        path = Path(path)
        with np.load(path, allow_pickle=False) as npz:
            data = {k: npz[k] for k in npz.files}
        return cls(path, data, _parse_identity(path))

    @classmethod
    def from_arrays(cls, data: dict[str, np.ndarray], ident: EpisodeId, path: str | Path | None = None) -> "Episode":
        """Wrap in-memory arrays (the dict the evaluator is about to save as npz).

        Used for in-process scoring at episode end; ``path`` is only needed for
        :meth:`video` lookups.
        """
        arrays = {k: np.asarray(v) for k, v in data.items()}
        return cls(Path(path) if path is not None else Path(f"{ident.scene}_{ident.run}_{ident.episode}_sim_stats.npz"), arrays, ident)

    def __repr__(self) -> str:  # pragma: no cover - display only
        return f"<Episode {self.id.key} T={self.T} N={self.n_objects}>"

    # ------------------------------------------------------------------- basics

    @property
    def T(self) -> int:
        return int(self._d["step"].shape[0])

    @property
    def dt(self) -> float:
        return float(self._d["env_dt"][0])

    @property
    def time_s(self) -> np.ndarray:
        return self._d["time_s"]

    @property
    def t0(self) -> int:
        """First non-warm-up step. Rest state is read here, not at index 0."""
        return WARMUP_STEPS

    def raw(self, key: str) -> np.ndarray:
        return self._d[key]

    def has(self, key: str) -> bool:
        return key in self._d

    # ------------------------------------------------------------------ objects

    @cached_property
    def object_names(self) -> list[str]:
        return [str(x) for x in self._d["object_names"]]

    @property
    def n_objects(self) -> int:
        return len(self.object_names)

    @property
    def object_bbox(self) -> np.ndarray:
        """(T, N, 2, 3) world axis-aligned [min, max]. Inflates under rotation."""
        return self._d["object_bbox_world"]

    @property
    def object_quat(self) -> np.ndarray:
        """(T, N, 4) wxyz."""
        return self._d["object_quat_wxyz"]

    @property
    def object_origin(self) -> np.ndarray:
        """(T, N, 3) link-0 origin. Prefer :meth:`center` for geometry."""
        return self._d["object_pos"]

    def center(self, i: int) -> np.ndarray:
        """(T, 3) bbox centre of object ``i``."""
        return self.object_bbox[:, i].mean(axis=1)

    def bottom(self, i: int) -> np.ndarray:
        """(T,) bbox min-z of object ``i``."""
        return self.object_bbox[:, i, 0, 2]

    def top(self, i: int) -> np.ndarray:
        """(T,) bbox max-z of object ``i``."""
        return self.object_bbox[:, i, 1, 2]

    def extent(self, i: int) -> np.ndarray:
        """(T, 3) bbox size of object ``i``."""
        return self.object_bbox[:, i, 1] - self.object_bbox[:, i, 0]

    def rest_extent(self, i: int) -> np.ndarray:
        """(3,) bbox size at t0, the rotation-honest size reference."""
        return self.extent(i)[self.t0]

    def rest_center(self, i: int) -> np.ndarray:
        """(3,) bbox centre at t0."""
        return self.center(i)[self.t0]

    def rest_bottom(self, i: int) -> float:
        """Resting bbox min-z at t0 — the reference for lift (SPEC 1.4)."""
        return float(self.bottom(i)[self.t0])

    def radius(self, i: int) -> float:
        """Half the t0 bbox diagonal: a scale for proximity thresholds."""
        return float(np.linalg.norm(self.rest_extent(i)) / 2.0)

    # ------------------------------------------------------------------ gripper

    def _link_mid(self, left: str, right: str) -> np.ndarray:
        names = [str(x) for x in self._d["gripper_link_names"]]
        pos = self._d["gripper_link_pos"]
        return 0.5 * (pos[:, names.index(left)] + pos[:, names.index(right)])

    @cached_property
    def pad_mid(self) -> np.ndarray:
        """(T, 3) midpoint of the ``*_pad`` link origins.

        These origins sit at the knuckle, roughly 10cm short of where the fingers actually
        close, so this is **not** the grasp point. Kept for diagnostics only — use
        :attr:`tcp`.
        """
        return self._link_mid("left_pad", "right_pad")

    @cached_property
    def tcp(self) -> np.ndarray:
        """(T, 3) tool centre point: the midpoint of the finger followers (SPEC 1.3.5).

        Calibrated against 41 confirmed rigid grasps spanning 13 scenes: a held object's
        centre sits 0.82 object-radii from this point (90th percentile 1.02, and 98% of
        grasps within 1.5 radii). The pad-origin midpoint scores 2.03 radii with only 12%
        inside 1.5, and ``ee_pos`` is worse still.
        """
        return self._link_mid("left_follower", "right_follower")

    @property
    def closedness(self) -> np.ndarray:
        """(T,) 0.0 open -> ~1.03 closed. Faithful aperture proxy (SPEC 1.3.6)."""
        return self._d["gripper_closedness"]

    @property
    def ee_pos(self) -> np.ndarray:
        return self._d["ee_pos"]

    @property
    def ee_quat(self) -> np.ndarray:
        """(T, 4) wxyz."""
        return self._d["ee_quat_wxyz"]

    @property
    def arm_qvel(self) -> np.ndarray:
        return self._d["arm_joint_qvel"]

    # -------------------------------------------------------------------- video

    def video(self, which: str = "main") -> Path | None:
        """Path to a companion mp4. Frame index == step index (SPEC 5)."""
        stem = self.path.name.replace("_sim_stats.npz", "")
        candidate = self.path.parent / f"{stem}_{which}.mp4"
        return candidate if candidate.exists() else None


def policy_from_folder(folder_name: str) -> str:
    """Policy id from the rollout folder ``<scene>_<date>_<time>_<policy...>``.

    Legacy suffixes (``gr00t_default``, ``pi_official_droid_jointpos``) map to the bare model
    name; current folders yield the model, or ``<model>_<profile>`` for the pi adapter.
    """
    for full, short in _LEGACY_POLICY_ALIASES.items():
        if folder_name.endswith("_" + full):
            return short
    m = _FOLDER_RE.match(folder_name)
    if m is not None:
        return m.group("policy")
    return folder_name.split("_")[-1]


def _parse_identity(path: Path) -> EpisodeId:
    m = _EPISODE_RE.match(path.stem)
    if m is None:
        raise ValueError(f"unrecognized rollout filename: {path.name}")
    return EpisodeId(
        scene=m.group("scene"),
        policy=policy_from_folder(path.parent.name),
        run=f"{m.group('date')}_{m.group('time')}",
        episode=m.group("episode"),
    )


def parse_episode_path(path: str | Path) -> EpisodeId:
    """Identity of a rollout npz without loading it."""
    return _parse_identity(Path(path))


def find_episodes(scene: str | None = None, root: str | Path | None = None) -> list[Path]:
    """All ``*_sim_stats.npz`` under ``root`` (recursively), optionally for one scene.

    ``root`` defaults to ``RA360_ROLLOUT_ROOT`` for the maintainer tools; the runner always
    passes the run directory explicitly.
    """
    root = Path(root) if root is not None else _paths.ROLLOUT_ROOT
    if root is None:
        raise ValueError("find_episodes needs a rollout root (argument or RA360_ROLLOUT_ROOT)")
    pattern = f"**/{scene}_*_sim_stats.npz" if scene else "**/*_sim_stats.npz"
    return sorted(p for p in root.glob(pattern) if p.is_file())


def list_scenes(root: str | Path | None = None) -> list[str]:
    """Scenes that actually have rollouts, in numeric order."""
    scenes = {p.name.split("_")[0] for p in find_episodes(root=root)}

    def sort_key(s: str) -> tuple[str, int]:
        digits = "".join(c for c in s if c.isdigit())
        return (s.rstrip("0123456789"), int(digits) if digits else 0)

    return sorted(scenes, key=sort_key)


def load_scene_episodes(scene: str, root: str | Path | None = None) -> list[Episode]:
    return [Episode.from_npz(p) for p in find_episodes(scene, root=root)]
