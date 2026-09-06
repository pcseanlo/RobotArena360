"""Visual diagnostics for a scored run: debug videos, contact sheets, gallery, figures.

Thin wrapper over the vendored evalkit tools so ``ra360 score`` and ``ra360 run`` can
produce them for a run directory:

* **video**   ``movie.render_scene``: the rollout beside the live score, stage and term
  curves (needs ``ffmpeg``; reads the episode ``*_main.mp4`` / ``*_wrist.mp4``).
* **review**  ``review.review_scene``: contact sheets of probe frames for the best, median
  and worst episode of a scene (needs ``ffmpeg``).
* **gallery** ``report.build_report``: ``gallery.html`` with stage-curve plots per episode
  and ``leaderboard.csv`` (matplotlib only).
* **figures** ``visualize.scene_figures``: success-condition overlays as PNGs.

Everything is written under ``<run_dir>/viz/`` by default.
"""

from __future__ import annotations

import base64
import os
import shutil
import sys
from pathlib import Path

from . import paths as _paths
from .loader import list_scenes
from .registry import TaskNotFound, has_task


def _select_scenes(run_dir: Path, scenes: list[str] | None) -> list[str]:
    present = list_scenes(root=run_dir)
    if scenes:
        wanted = [s for s in scenes if s in present]
        missing = [s for s in scenes if s not in present]
        if missing:
            print(f"[viz] no rollouts for: {', '.join(missing)}", file=sys.stderr)
    else:
        wanted = present
    skipped = [s for s in wanted if not has_task(s)]
    if skipped:
        print(f"[viz] no task spec, skipped: {', '.join(skipped)}", file=sys.stderr)
    return [s for s in wanted if has_task(s)]


def render_run_visuals(
    run_dir: str | os.PathLike,
    *,
    out_dir: str | os.PathLike | None = None,
    scenes: list[str] | None = None,
    video: int | str | None = None,
    review: int | None = None,
    gallery: bool = False,
    figures: int | None = None,
    stride: int = 2,
    fps: int = 25,
    log=sys.stdout,
) -> dict[str, list[Path]]:
    """Render the requested diagnostics for every scored scene of ``run_dir``.

    ``video``: episodes per scene (``3`` = worst/median/best probes, ``"all"`` = every
    episode). ``review``/``figures``: probe episodes per scene. Returns the written paths
    per kind.
    """
    run_dir = Path(run_dir)
    out_root = Path(out_dir) if out_dir else run_dir / "viz"
    _paths.ROLLOUT_ROOT = run_dir  # the evalkit tools discover episodes through this root
    written: dict[str, list[Path]] = {"video": [], "review": [], "gallery": [], "figures": []}
    chosen = _select_scenes(run_dir, scenes)
    if not chosen:
        print("[viz] nothing to render", file=sys.stderr)
        return written

    needs_ffmpeg = video is not None or review is not None
    if needs_ffmpeg and shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required for --video / --review; install it or drop those flags")

    if video is not None:
        from .movie import render_scene

        n_eps = None if str(video) == "all" else int(video)
        for scene in chosen:
            print(f"[viz] video {scene}", file=log)
            try:
                render_scene(scene, out_dir=out_root / "video" / scene, episodes=n_eps, stride=stride, fps=fps)
            except TaskNotFound:
                continue
            written["video"] += sorted((out_root / "video" / scene).glob("*.mp4"))

    if review is not None:
        from .review import review_scene

        for scene in chosen:
            print(f"[viz] review {scene}", file=log)
            try:
                out = review_scene(scene, out_dir=out_root / "review" / scene, episodes=int(review))
            except TaskNotFound:
                continue
            written["review"] += sorted(Path(out).glob("*.png"))

    if figures is not None:
        from .visualize import figure_suffix, scene_figures

        for scene in chosen:
            print(f"[viz] figures {scene}", file=log)
            try:
                figs = scene_figures(scene, episodes=int(figures))
            except TaskNotFound:
                continue
            target = out_root / "figures" / scene
            target.mkdir(parents=True, exist_ok=True)
            for name, b64 in figs.items():
                path = target / f"{name}{figure_suffix(name)}"
                path.write_bytes(base64.b64decode(b64))
                written["figures"].append(path)

    if gallery:
        from .report import build_report

        print(f"[viz] gallery ({len(chosen)} scenes)", file=log)
        html = build_report(chosen, out_dir=out_root)
        written["gallery"] = [Path(html), out_root / "leaderboard.csv"]

    return written
