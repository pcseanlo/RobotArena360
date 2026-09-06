"""Frame-accurate visual review of a task spec (SPEC section 5).

A render spans the whole trajectory at a uniform rate, so any step can be looked at
directly — via :func:`evalkit.camera.frame_map`, since the frame index only equals the
step index on drops that recorded one frame per step. This module picks the probe steps,
extracts the frames with ffmpeg, and tiles them into annotated contact sheets that are
then read back and judged.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .camera import FrameMap, frame_map
from .loader import Episode, find_episodes
from .paths import OUT_DIR
from .registry import load_task
from .scene import load_scene
from .spec import Result, evaluate

STRIP_FRAMES = 12
GATE = 0.6  # a stage is "reached" for review purposes here, below the success tau


def _font(size: int) -> ImageFont.FreeTypeFont:
    for candidate in (
        "/usr/share/fonts/adobe-source-code-pro/SourceCodePro-Regular.otf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        "/usr/share/fonts/google-droid-sans-fonts/DroidSans.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
    return ImageFont.load_default(size)


@dataclass
class Probe:
    """One frame worth looking at, and why."""

    step: int
    reason: str

    @property
    def label(self) -> str:
        return f"t={self.step}  {self.reason}"


def probe_steps(result: Result, n_strip: int = STRIP_FRAMES, T: int = 2000) -> list[Probe]:
    """Stage-gate crossings, the score peak, and a uniform strip — deduplicated."""
    probes: dict[int, str] = {}

    def add(step: int | None, reason: str) -> None:
        if step is None or not (0 <= step < T):
            return
        probes[step] = reason if step not in probes else f"{probes[step]}; {reason}"

    for name, curve in result.gated.items():
        hits = np.nonzero(curve >= GATE)[0]
        if hits.size:
            add(int(hits[0]), f"{name} reached ({curve[hits[0]]:.2f})")
        else:
            add(int(np.argmax(curve)), f"{name} peak only {curve.max():.2f}")

    add(int(np.argmax(result.score_curve)), f"score peak {result.trajectory_score:.2f}")
    add(5, "start")
    add(T - 1, "end")
    for step in np.linspace(0, T - 1, n_strip, dtype=int):
        add(int(step), "strip")
    return [Probe(step, probes[step]) for step in sorted(probes)]


def extract_frames(
    video: Path, steps: list[int], out_dir: Path, fmap: FrameMap | None = None
) -> dict[int, Path]:
    """Pull the render frames showing the given npz steps out of an mp4.

    ``fmap`` converts step to frame index; without one the identity is assumed, which only
    holds on drops that recorded one frame per step (see :class:`evalkit.camera.FrameMap`).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if not steps:
        return {}
    frame_of = {s: (fmap.frame(s) if fmap else s) for s in steps}
    # Decimated renders can collapse two probe steps onto one frame; ffmpeg emits each
    # matching frame once, so the request has to be deduped or the zip below misaligns.
    wanted = sorted(set(frame_of.values()))
    select = "+".join(f"eq(n\\,{f})" for f in wanted)
    pattern = out_dir / "f_%04d.png"
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(video),
        "-vf", f"select='{select}'", "-vsync", "0", "-frame_pts", "0", str(pattern),
    ]
    subprocess.run(cmd, check=True)
    produced = sorted(out_dir.glob("f_*.png"))
    if len(produced) != len(wanted):
        # ffmpeg emits in order; a mismatch means a frame index was out of range.
        wanted = wanted[: len(produced)]
    by_frame = dict(zip(wanted, produced))
    return {s: by_frame[f] for s, f in frame_of.items() if f in by_frame}


def _annotate(img: Image.Image, lines: list[str], width: int) -> Image.Image:
    """Scale a frame to ``width`` and add a caption bar beneath it."""
    scale = width / img.width
    img = img.resize((width, max(1, int(img.height * scale))), Image.LANCZOS)
    font = _font(13)
    bar = 6 + 16 * len(lines)
    canvas = Image.new("RGB", (width, img.height + bar), (18, 18, 20))
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        draw.text((5, img.height + 3 + 16 * i), line, font=font, fill=(235, 235, 235))
    return canvas


def contact_sheet(
    episode: Episode,
    result: Result,
    probes: list[Probe],
    out_path: Path,
    columns: int = 4,
    tile_width: int = 420,
) -> Path | None:
    """Tile the probe frames of one episode, with stage values burned into each tile."""
    main = episode.video("main")
    wrist = episode.video("wrist")
    if main is None:
        return None

    steps = [p.step for p in probes]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        fmap = frame_map(main, episode.T)
        main_frames = extract_frames(main, steps, tmp_path / "main", fmap)
        wrist_frames = (
            extract_frames(wrist, steps, tmp_path / "wrist",
                           frame_map(wrist, episode.T))
            if wrist else {}
        )

        tiles: list[Image.Image] = []
        for probe in probes:
            if probe.step not in main_frames:
                continue
            img = Image.open(main_frames[probe.step]).convert("RGB")
            if probe.step in wrist_frames:
                # Inset the wrist view: grasp claims are only checkable from up close.
                w = Image.open(wrist_frames[probe.step]).convert("RGB")
                w = w.resize((img.width // 3, img.height // 3), Image.LANCZOS)
                img.paste(w, (img.width - w.width, 0))
            # Wrap the stage values: the terminal stage is the one that matters most and
            # must never be the entry that falls off the end of the line.
            # Show the *soft* stage values, because those are what the printed score is
            # built from. Captioning a soft score with strict stage numbers makes a sheet
            # that cannot be reconciled by the reviewer, and it is how an over-crediting
            # soft term stayed hidden: droid2/gr00t/20260612_013925 showed "place_in=0.00"
            # beside "score=0.54", the 0.54 being three-fifths made of soft place_in.
            values = [
                f"{name}={result.soft_gated[name][probe.step]:.2f}"
                if result.soft_gated
                else f"{name}={result.gated[name][probe.step]:.2f}"
                for name in result.gated
            ]
            per_line = 3
            lines = [probe.label, f"score={result.score_curve[probe.step]:.2f}"]
            for i in range(0, len(values), per_line):
                lines.append("  ".join(values[i : i + per_line]))
            tiles.append(_annotate(img, lines, tile_width))

        if not tiles:
            return None

        cols = min(columns, len(tiles))
        rows = (len(tiles) + cols - 1) // cols
        tw, th = tiles[0].width, max(t.height for t in tiles)
        header = 44
        sheet = Image.new("RGB", (cols * tw, header + rows * th), (12, 12, 14))
        draw = ImageDraw.Draw(sheet)
        title = (
            f"{result.scene}  {result.policy}/{result.episode}   "
            f"score={result.trajectory_score:.3f}  success={result.success}"
        )
        draw.text((8, 6), title, font=_font(17), fill=(255, 255, 255))
        draw.text((8, 26), f"wrist view inset top-right", font=_font(12), fill=(160, 160, 165))
        for i, tile in enumerate(tiles):
            sheet.paste(tile, ((i % cols) * tw, header + (i // cols) * th))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def pick_probe_episodes(results: list[Result], n: int = 3) -> list[Result]:
    """Best, median and worst by trajectory score (SPEC 5.2)."""
    ordered = sorted(results, key=lambda r: r.trajectory_score)
    if len(ordered) <= n:
        return ordered
    if n == 3:
        return [ordered[-1], ordered[len(ordered) // 2], ordered[0]]
    picks = np.linspace(len(ordered) - 1, 0, n).astype(int)
    return [ordered[i] for i in picks]


def review_scene(scene: str, out_dir: Path | None = None, episodes: int = 3) -> Path:
    """Score a scene, pick probes, and write one contact sheet per probe episode."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required for review")
    out_dir = out_dir or (OUT_DIR / "review" / scene)
    out_dir.mkdir(parents=True, exist_ok=True)

    task = load_task(scene)
    scored: list[tuple[Episode, Result]] = []
    for path in find_episodes(scene):
        ep = Episode.from_npz(path)
        scored.append((ep, evaluate(task, ep, load_scene(scene, ep.n_objects))))

    chosen = pick_probe_episodes([r for _, r in scored], episodes)
    labels = {id(r): tag for r, tag in zip(chosen, ["best", "median", "worst"])}
    for ep, result in scored:
        if result not in chosen:
            continue
        tag = labels.get(id(result), "probe")
        probes = probe_steps(result, T=ep.T)
        out = out_dir / f"{scene}_{tag}_{result.policy}_{result.episode}.png"
        contact_sheet(ep, result, probes, out)
    return out_dir
