"""Per-scene metadata: instruction, object identity, and the operation surface.

See SPEC.md section 1.4. The index binding between npz objects and the metadata rows is
the single most dangerous join in this repo, so it is asserted rather than assumed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import paths


class SceneMetaError(RuntimeError):
    """Raised when scene metadata cannot be bound safely to the npz objects."""


@dataclass(frozen=True)
class ObjectInfo:
    """One row of ``masks/physical_properties.json``, bound to an npz object index."""

    index: int
    name: str
    width: float | None
    height: float | None
    length: float | None
    mass: float | None
    friction: float | None
    surface: str | None

    @property
    def slug(self) -> str:
        return self.name.lower().strip()


@dataclass(frozen=True)
class Surface:
    """The fitted tabletop / operation surface, axis-aligned in XY for all 21 scenes."""

    center: np.ndarray  # (3,)
    size: np.ndarray  # (3,)
    extents: np.ndarray  # (2,) along basis_u, basis_v
    basis_u: np.ndarray  # (3,)
    basis_v: np.ndarray  # (3,)
    normal: np.ndarray  # (3,)

    @property
    def top_z(self) -> float:
        """Height of the surface. Matches resting bbox bottoms to <0.2mm in 17/21 scenes."""
        return float(self.center[2] + self.size[2] / 2.0)

    @property
    def axis_aligned(self) -> bool:
        return bool(
            np.allclose(self.basis_u, [1, 0, 0])
            and np.allclose(self.basis_v, [0, 1, 0])
            and np.allclose(self.normal, [0, 0, 1])
        )

    def local_uv(self, xy: np.ndarray) -> np.ndarray:
        """(..., 2) coordinates of world XY points in the surface's own (u, v) basis.

        The footprint is a rectangle in this basis but not in world XY: three scenes
        (``droid8``, ``droid820``, ``droid980``) have tables yawed ~78 degrees.
        """
        delta = np.asarray(xy, dtype=float)[..., :2] - self.center[:2]
        return np.stack([delta @ self.basis_u[:2], delta @ self.basis_v[:2]], axis=-1)

    def clearance_xy(self, xy: np.ndarray) -> np.ndarray:
        """(...,) signed distance into the footprint: positive inside, negative outside."""
        uv = np.abs(self.local_uv(xy))
        return np.min(self.extents / 2.0 - uv, axis=-1)

    def contains_xy(self, xy: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """(...,) bool: is each XY point inside the footprint, shrunk by ``margin``?"""
        return self.clearance_xy(xy) >= margin

    def corners_xy(self) -> np.ndarray:
        """(4, 2) world XY corners of the footprint rectangle."""
        hu, hv = self.extents / 2.0
        signs = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]], dtype=float)
        return self.center[:2] + signs[:, :1] * hu * self.basis_u[:2] + signs[:, 1:] * hv * self.basis_v[:2]

    @property
    def bounds_xy(self) -> tuple[float, float, float, float]:
        """(x_min, x_max, y_min, y_max) of the footprint's world-axis-aligned envelope.

        Used for direction words ("the left side of the table"), which are defined in the
        robot frame regardless of how the table itself is yawed.
        """
        c = self.corners_xy()
        return float(c[:, 0].min()), float(c[:, 0].max()), float(c[:, 1].min()), float(c[:, 1].max())


@dataclass(frozen=True)
class SceneMeta:
    scene: str
    instruction: str
    objects: tuple[ObjectInfo, ...]
    surface: Surface

    # ------------------------------------------------------------------ lookups

    def by_index(self, i: int) -> ObjectInfo:
        return self.objects[i]

    def index_of(self, name: str) -> int:
        """Exact-name lookup. Raises when the label is duplicated (SPEC 1.4)."""
        want = name.lower().strip()
        hits = [o.index for o in self.objects if o.slug == want]
        if not hits:
            raise SceneMetaError(
                f"{self.scene}: no object named {name!r}; have {[o.name for o in self.objects]}"
            )
        if len(hits) > 1:
            raise SceneMetaError(
                f"{self.scene}: {name!r} is ambiguous (indices {hits}); resolve by index"
            )
        return hits[0]

    def search(self, *words: str) -> list[ObjectInfo]:
        """Substring search over labels — an authoring aid, never used inside a spec."""
        out = []
        for o in self.objects:
            if all(w.lower() in o.slug for w in words):
                out.append(o)
        return out

    @property
    def names(self) -> list[str]:
        return [o.name for o in self.objects]


def _load_instruction(scene: str, root=None) -> str:
    mapping_path = paths.task_mapping_json(root)
    if mapping_path.exists():
        mapping = json.loads(mapping_path.read_text())
        if scene in mapping:
            return str(mapping[scene]).strip()
    lang = paths.lang_txt(scene, root)
    if lang.exists():
        return lang.read_text().strip()
    raise SceneMetaError(f"{scene}: no instruction in task_mapping.json or lang.txt")


def _load_object_rows(scene: str, root=None) -> list[dict]:
    for path in (
        paths.physical_properties_json(scene, root),
        paths.root_physical_properties_json(scene, root),
        paths.result_json(scene, root),
    ):
        if path.exists():
            rows = json.loads(path.read_text())
            if isinstance(rows, list) and rows:
                return rows
    raise SceneMetaError(f"{scene}: no physical_properties.json or result.json")


def _load_surface(scene: str, root=None) -> Surface:
    path = paths.plane_fit_json(scene, root)
    if not path.exists():
        raise SceneMetaError(f"{scene}: missing {path.name}")
    sel = json.loads(path.read_text())["selected"]
    return Surface(
        center=np.asarray(sel["center"], dtype=float),
        size=np.asarray(sel["size"], dtype=float),
        extents=np.asarray(sel["extents"], dtype=float),
        basis_u=np.asarray(sel["basis_u"], dtype=float),
        basis_v=np.asarray(sel["basis_v"], dtype=float),
        normal=np.asarray(sel["plane_normal"], dtype=float),
    )


@lru_cache(maxsize=None)
def load_scene(scene: str, n_objects: int | None = None, root: str | None = None) -> SceneMeta:
    """Assemble a :class:`SceneMeta`.

    ``n_objects`` is the count from an episode npz. When given, the binding is checked:
    npz object ``i`` is metadata row ``i``, and there must be at least as many rows as
    spawned objects (``droid980`` has 7 rows for 5 objects). A shortfall means the row
    order cannot be trusted, so we refuse rather than mis-label every score.
    """
    rows = _load_object_rows(scene, root)
    if n_objects is not None and n_objects > len(rows):
        raise SceneMetaError(
            f"{scene}: npz has {n_objects} objects but metadata has only {len(rows)} rows; "
            "index binding is unsafe"
        )
    keep = rows if n_objects is None else rows[:n_objects]

    def num(row: dict, key: str) -> float | None:
        v = row.get(key)
        return float(v) if isinstance(v, (int, float)) else None

    objects = tuple(
        ObjectInfo(
            index=i,
            name=str(row.get("object_name", f"object_{i}")),
            width=num(row, "width"),
            height=num(row, "height"),
            length=num(row, "length"),
            mass=num(row, "mass"),
            friction=num(row, "friction"),
            surface=row.get("surface"),
        )
        for i, row in enumerate(keep)
    )
    return SceneMeta(
        scene=scene,
        instruction=_load_instruction(scene, root),
        objects=objects,
        surface=_load_surface(scene, root),
    )
