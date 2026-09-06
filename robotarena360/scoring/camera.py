"""Projecting world geometry into the rendered frames.

Each scene carries the DROID camera it was reconstructed from:

    <assets>/<scene>/metadata/intrinsics.npy   (3, 3)  pinhole K
    <assets>/<scene>/metadata/extrinsics.npy   (4, 4)  world -> camera

Two facts make this usable directly, both verified across all 21 scenes:

* the extrinsic maps the **simulator's own world frame** (x-forward, y-left, z-up) to the
  camera, in the standard OpenCV convention — no axis flips, no separate alignment
  transform. Projecting the t=0 object centres of ``droid34`` lands them within ~10 px of
  where those objects are visible in the render.
* the render resolution equals ``2 * (cx, cy)`` **per scene** — it is not a constant across
  the set; scenes render at 636x344, 638x361, 640x370, 643x353 and 651x352. Nothing needs
  rescaling as long as the right scene's intrinsics are used.

:func:`Camera.check` asserts the second, so a scene whose render stops matching its
intrinsics fails loudly instead of drawing a plausible, wrong overlay.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import paths as _paths


class CameraUnavailable(RuntimeError):
    """Raised when a scene has no usable camera, so callers can skip the overlay."""


@dataclass(frozen=True)
class Camera:
    scene: str
    K: np.ndarray  # (3, 3)
    E: np.ndarray  # (4, 4) world -> camera

    @property
    def size(self) -> tuple[int, int]:
        """Render size implied by the principal point, as (width, height)."""
        return int(round(2 * self.K[0, 2])), int(round(2 * self.K[1, 2]))

    def project(self, points_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points ``(N, 3)`` to pixels ``(N, 2)`` plus camera-frame depth ``(N,)``.

        Depth is returned rather than silently dropped: points behind the camera project
        to a mirrored, entirely wrong pixel, and only the caller knows whether to clip the
        segment or discard the shape.
        """
        p = np.atleast_2d(np.asarray(points_world, dtype=float))
        cam = (self.E @ np.column_stack([p, np.ones(len(p))]).T).T[:, :3]
        depth = cam[:, 2]
        safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
        px = (self.K @ (cam / safe[:, None]).T).T[:, :2]
        return px, depth

    def visible(self, px: np.ndarray, depth: np.ndarray, margin: float = 200.0) -> np.ndarray:
        """Mask of points in front of the camera and not wildly outside the frame."""
        w, h = self.size
        return (
            (depth > 1e-3)
            & (px[:, 0] > -margin) & (px[:, 0] < w + margin)
            & (px[:, 1] > -margin) & (px[:, 1] < h + margin)
        )

    def check(self, video: Path) -> None:
        """Verify the render matches this camera. Raises :class:`CameraUnavailable`."""
        got = video_size(video)
        want = self.size
        if got != want:
            raise CameraUnavailable(
                f"{self.scene}: render is {got[0]}x{got[1]} but intrinsics imply "
                f"{want[0]}x{want[1]} — refusing to draw an overlay that would be offset"
            )


@lru_cache(maxsize=None)
def load_camera(scene: str) -> Camera:
    k_path, e_path = _paths.intrinsics_npy(scene), _paths.extrinsics_npy(scene)
    for p in (k_path, e_path):
        if not p.exists():
            raise CameraUnavailable(f"{scene}: missing {p.name}")
    K = np.load(k_path).astype(float)
    E = np.load(e_path).astype(float)
    if K.shape != (3, 3) or E.shape != (4, 4):
        raise CameraUnavailable(f"{scene}: unexpected camera shapes {K.shape}, {E.shape}")
    return Camera(scene=scene, K=K, E=E)


@lru_cache(maxsize=None)
def video_size(video: Path) -> tuple[int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    w, h = (int(v) for v in out.split(",")[:2])
    return w, h


@lru_cache(maxsize=None)
def video_timing(video: Path) -> tuple[int, float]:
    """``(frame count, duration in seconds)`` of a render, counted rather than estimated."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames,duration", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    ).stdout.strip().split(",")
    values = [v for v in out if v not in ("", "N/A")]
    n_frames = next(int(v) for v in values if v.isdigit())
    duration = next((float(v) for v in values if not v.isdigit()), 0.0)
    return n_frames, duration


@dataclass(frozen=True)
class FrameMap:
    """Maps render frame index to npz step index.

    A render covers the whole trajectory at a uniform rate, but not necessarily one frame
    per step. The original drops recorded one frame per step (2000 frames, 2000 steps),
    and both the debug movie and the review sheets were written against that identity.
    Later drops decimate — ``stock-zero-delay-20260804`` renders 624 frames at 15 fps for
    a ~2000-step, 50 Hz trajectory — under which the identity silently shows the state of
    the first fifth of the rollout stretched across the whole video.

    Frame ``f`` samples the trajectory at ``f * T / n_frames``, which is the identity when
    ``n_frames == T``, so the old drops are unaffected.

    The frame *count* is the only usable link. Container duration is not: the old renders
    stamp 60 fps playback on a 2000-step, 130 s trajectory, so their duration disagrees
    with wall clock by 4x while their frames still map one-to-one onto steps.
    """

    n_frames: int
    T: int

    def step(self, frame: int) -> int:
        if self.n_frames <= 1:
            return 0
        return min(self.T - 1, max(0, round(frame * self.T / self.n_frames)))

    def frame(self, step: int) -> int:
        if self.T <= 0:
            return 0
        return min(self.n_frames - 1, max(0, round(step * self.n_frames / self.T)))


def frame_map(video: Path, T: int) -> FrameMap:
    """Frame->step map for a render, from its counted frames and the trajectory length."""
    n_frames, _ = video_timing(video)
    if n_frames <= 0:
        raise CameraUnavailable(f"{video.name}: no decodable frames")
    return FrameMap(n_frames=n_frames, T=T)


def project_polyline(cam: Camera, points_world: np.ndarray) -> np.ndarray | None:
    """Project a polyline, dropping it entirely if any vertex is behind the camera.

    Partially-behind geometry is discarded rather than clipped: a half-drawn goal region
    is more misleading than an absent one, and in this dataset the camera always sees the
    whole table anyway.
    """
    px, depth = cam.project(points_world)
    if np.any(depth <= 1e-3):
        return None
    return px
