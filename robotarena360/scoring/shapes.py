"""Drawable world-space geometry, so a success condition can be *seen* and not only read.

A primitive that tests a region of space can also describe that region. These dataclasses
are that description: plain world coordinates in the simulator frame (x-forward, y-left,
z-up), carrying no drawing logic of their own so that both the camera overlay and the
top-down map can render the same object in their own way.

Every shape exposes :meth:`outline`, a closed loop of world points suitable for projecting
into the image, and the flat shapes additionally expose :meth:`xy` for the map view.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: Roles drive colour and legend text; the drawing code never inspects the label text.
GOAL = "goal"  # the region the actor must reach
LIMIT = "limit"  # a height or line the actor must cross
CONTEXT = "context"  # supporting geometry (table, rim) drawn faintly


@dataclass(frozen=True)
class Shape:
    label: str
    role: str = GOAL

    def outline(self) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass(frozen=True)
class Rect(Shape):
    """Axis-aligned world rectangle at a fixed height: a receptacle mouth, a cloth, a mat."""

    lo: tuple[float, float] = (0.0, 0.0)
    hi: tuple[float, float] = (0.0, 0.0)
    z: float = 0.0

    def xy(self) -> np.ndarray:
        (x0, y0), (x1, y1) = self.lo, self.hi
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])

    def outline(self) -> np.ndarray:
        xy = self.xy()
        return np.column_stack([xy, np.full(len(xy), self.z)])


@dataclass(frozen=True)
class Circle(Shape):
    """A horizontal distance tolerance around a point: "close to", "within 15 cm of"."""

    center: tuple[float, float] = (0.0, 0.0)
    radius: float = 0.0
    z: float = 0.0
    segments: int = 64

    def xy(self) -> np.ndarray:
        a = np.linspace(0, 2 * np.pi, self.segments + 1)
        return np.column_stack([
            self.center[0] + self.radius * np.cos(a),
            self.center[1] + self.radius * np.sin(a),
        ])

    def outline(self) -> np.ndarray:
        xy = self.xy()
        return np.column_stack([xy, np.full(len(xy), self.z)])


@dataclass(frozen=True)
class HalfPlane(Shape):
    """The goal side of a line: "move it to the left", "past the middle of the table".

    ``normal`` points *into* the goal region and ``offset`` is the signed distance of the
    boundary from the origin along it, so the goal is ``normal . p >= offset``. Drawn as
    the boundary line, clipped to ``span`` about ``anchor`` so it stays on the table.
    """

    normal: tuple[float, float] = (1.0, 0.0)
    offset: float = 0.0
    z: float = 0.0
    anchor: tuple[float, float] = (0.0, 0.0)
    span: float = 0.5

    def line_xy(self) -> np.ndarray:
        n = np.asarray(self.normal, dtype=float)
        n = n / max(float(np.linalg.norm(n)), 1e-9)
        tangent = np.array([-n[1], n[0]])
        # Foot of the boundary nearest the anchor, so the drawn segment stays in view.
        a = np.asarray(self.anchor, dtype=float)
        foot = a + (self.offset - float(a @ n)) * n
        return np.array([foot - self.span * tangent, foot + self.span * tangent])

    def xy(self) -> np.ndarray:
        return self.line_xy()

    def outline(self) -> np.ndarray:
        xy = self.line_xy()
        return np.column_stack([xy, np.full(len(xy), self.z)])


@dataclass(frozen=True)
class HeightLine(Shape):
    """A height the actor must cross or hold: a lift target, a rim, the table top.

    Carries the XY location it applies at, so the camera view can draw it as a short
    horizontal tick in the right place rather than an infinite plane.
    """

    z: float = 0.0
    at_xy: tuple[float, float] = (0.0, 0.0)
    half_width: float = 0.06

    def outline(self) -> np.ndarray:
        x, y = self.at_xy
        w = self.half_width
        return np.array([[x - w, y - w, self.z], [x + w, y - w, self.z],
                         [x + w, y + w, self.z], [x - w, y + w, self.z],
                         [x - w, y - w, self.z]])


@dataclass(frozen=True)
class Path(Shape):
    """A trajectory: the actor's centre over time, or the TCP."""

    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))

    def outline(self) -> np.ndarray:
        return np.asarray(self.points, dtype=float)


def shapes_of(curve, ctx, step: int) -> list[Shape]:
    """Collect the drawable geometry a curve tests, at one step.

    Shapes are per-step because receptacles move: the bowl a block must end up in is
    wherever the bowl is *now*, not where it started.
    """
    out: list[Shape] = []
    seen: set[int] = set()

    def walk(c) -> None:
        if id(c) in seen:
            return
        seen.add(id(c))
        if getattr(c, "shapes_fn", None) is not None:
            try:
                out.extend(c.shapes_fn(ctx, step))
            except Exception:  # noqa: BLE001 — a drawing failure must never break scoring
                pass
        for part in getattr(c, "parts", ()):
            walk(part)

    walk(curve)
    return out
