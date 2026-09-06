"""Debug videos: the rollout beside its score curve, stage curves and terminal terms.

A contact sheet (:mod:`evalkit.review`) answers "was the verdict right at these 20 frames".
This module answers the other question — *where* in the episode a curve does something
surprising — by playing the whole rollout with a cursor tracking every curve at once.

The curve panels are rendered **once** as a static image and only the cursor and the
numeric readout move per frame. Re-rendering matplotlib 2000 times would dominate the
runtime and produce exactly the same pixels.

Both channels are drawn (SPEC 2.1): the soft curves that make up the score and the strict
curves that decide success. Seeing them disagree is usually the point.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from . import curves as C  # noqa: E402
from .camera import (  # noqa: E402
    CameraUnavailable,
    frame_map,
    load_camera,
    project_polyline,
    video_size,
)
from .loader import Episode, find_episodes  # noqa: E402
from .paths import OUT_DIR  # noqa: E402
from .primitives import Ctx  # noqa: E402
from .registry import load_task  # noqa: E402
from .review import _font  # noqa: E402
from .scene import load_scene  # noqa: E402
from .shapes import shapes_of  # noqa: E402
from .spec import Result, TaskSpec, evaluate  # noqa: E402
from .visualize import (  # noqa: E402
    PATH_RGB,
    _draw_shape_px,
    _short,
    dedupe,
    leaf_terms,
    moving_objects,
    terminal_stage,
)

BG = (18, 18, 20)
FG = (235, 235, 235)
DIM = (150, 150, 158)
CURSOR = (255, 90, 90)
FG_HEX = "#dcdce4"
DIM_HEX = "#96969e"
PANEL_W = 900  # px, the curve column
STAGE_COLORS = ["#4c9bd6", "#e0913c", "#5cb85c", "#b06cc4", "#d9534f", "#3fb6a8", "#c9b03a"]


# ------------------------------------------------------------------ curve panels


def _panels(
    spec: TaskSpec, result: Result, ctx: Ctx, width_px: int = PANEL_W
) -> tuple[Image.Image, float, float, list[tuple[str, np.ndarray, str]]]:
    """Render the static curve panels.

    Returns the image, the left/right pixel x of the shared plot area (so a cursor can be
    drawn across every panel at the right place), and the readout rows.
    """
    T = ctx.T
    stage_names = spec.stage_names
    weights = spec.normalized_weights()
    stage_curves = result.soft_gated or result.gated

    terms = leaf_terms(terminal_stage(spec).soft or terminal_stage(spec).curve)
    term_rows = [(_short(c.label, 30), c(ctx)) for c in terms]

    fig, axes = plt.subplots(
        3, 1, figsize=(width_px / 100.0, 7.4), sharex=True,
        gridspec_kw={"height_ratios": [1.15, 1.0, 1.0], "hspace": 0.16},
    )
    fig.patch.set_facecolor("#121214")
    for ax in axes:
        ax.set_facecolor("#1b1b1f")
        ax.tick_params(colors=DIM_HEX, labelsize=7)
        for s in ax.spines.values():
            s.set_color("#3a3a42")
        ax.grid(alpha=0.15, lw=0.5)
        ax.set_xlim(0, T)
        ax.set_ylim(-0.03, 1.05)

    # --- panel 1: the score itself, and the operator that produces the scalar
    ax = axes[0]
    sustained = C.trailing_min(result.score_curve, spec.success_hold_steps)
    ax.plot(result.score_curve, color="#7fc4ff", lw=1.4, label="score(t)")
    ax.plot(sustained, color="#ffd166", lw=1.1, ls="--",
            label=f"trailing_min({spec.success_hold_steps})  -> max = {result.trajectory_score:.3f}")
    ax.axhline(result.trajectory_score, color="#ffd166", lw=0.7, alpha=0.5)
    if result.success_step is not None:
        s = result.success_step
        ax.axvspan(s, s + spec.success_hold_steps, color="#2a9d5c", alpha=0.30)
        ax.axvline(s, color="#3ddc84", lw=1.2)
        ax.text(s, 1.06, f"success held {spec.success_hold_steps}", color="#3ddc84", fontsize=7)
    ax.legend(fontsize=6.5, loc="upper left", facecolor="#1b1b1f", edgecolor="#3a3a42",
              labelcolor=FG_HEX, framealpha=0.85)
    ax.set_title("score  (soft channel)", color=FG_HEX, fontsize=8.5, loc="left")

    # --- panel 2: per-stage soft curves, after gating, with their weights
    ax = axes[1]
    for i, name in enumerate(stage_names):
        ax.plot(stage_curves[name], lw=1.2, color=STAGE_COLORS[i % len(STAGE_COLORS)],
                label=f"{name} (w={weights[name]:.2f})")
    ax.legend(fontsize=6.5, ncol=2, loc="upper left", facecolor="#1b1b1f",
              edgecolor="#3a3a42", labelcolor=FG_HEX, framealpha=0.85)
    ax.set_title("stages, gated  (soft)", color=FG_HEX, fontsize=8.5, loc="left")

    # --- panel 3: the terminal condition term by term, plus both channels of it
    ax = axes[2]
    for i, (name, curve) in enumerate(term_rows):
        ax.plot(curve, lw=1.0, alpha=0.9, color=STAGE_COLORS[i % len(STAGE_COLORS)], label=name)
    ax.plot(result.raw[spec.terminal], lw=1.6, color="#ff8fa3", ls=":",
            label=f"STRICT {spec.terminal} (decides success)")
    ax.axhline(spec.success_tau, color="#ff8fa3", lw=0.7, alpha=0.6)
    ax.legend(fontsize=6.5, ncol=2, loc="upper left", facecolor="#1b1b1f",
              edgecolor="#3a3a42", labelcolor=FG_HEX, framealpha=0.85)
    ax.set_title(f"terms of '{spec.terminal}'  (soft leaves + strict channel)",
                 color=FG_HEX, fontsize=8.5, loc="left")
    ax.set_xlabel("step", color=FG_HEX, fontsize=8)

    # Explicit margins rather than tight_layout: the cursor's data-x -> pixel-x mapping is
    # read straight off the axes box, so that box has to be known exactly and identically
    # for all three panels. tight_layout also warns on shared axes here.
    fig.subplots_adjust(left=0.075, right=0.995, top=0.955, bottom=0.075, hspace=0.22)
    fig.canvas.draw()
    # buffer_rgba, not tostring_rgb: the latter was removed in matplotlib 3.10.
    img = Image.frombuffer(
        "RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1
    ).convert("RGB")
    # Data x -> pixel x, taken from the shared axes box so the cursor lines up with all
    # three panels rather than being guessed from the figure edges.
    box = axes[0].get_position()
    x0 = box.x0 * img.width
    x1 = box.x1 * img.width
    plt.close(fig)

    rows: list[tuple[str, np.ndarray, str]] = [("score(t)", result.score_curve, "#7fc4ff")]
    for i, name in enumerate(stage_names):
        rows.append((name, stage_curves[name], STAGE_COLORS[i % len(STAGE_COLORS)]))
    rows.append((f"STRICT {spec.terminal}", result.raw[spec.terminal], "#ff8fa3"))
    for i, (name, curve) in enumerate(term_rows):
        rows.append(("  " + name, curve, STAGE_COLORS[i % len(STAGE_COLORS)]))
    return img, x0, x1, rows


# ------------------------------------------------------------------ frame streams


def _stream_frames(video: Path, stride: int, size: tuple[int, int]):
    """Yield ``(frame index, PIL.Image)`` for every ``stride``-th frame, without disk.

    The index is the *render* frame number; the caller converts it to an npz step with a
    :class:`~evalkit.camera.FrameMap`, which is not the identity on decimated renders.
    """
    w, h = size
    vf = f"select=not(mod(n\\,{stride}))" if stride > 1 else "null"
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(video),
        "-vf", vf, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3 * 4)
    try:
        index = 0
        while True:
            buf = proc.stdout.read(w * h * 3)
            if len(buf) < w * h * 3:
                break
            yield index, Image.frombytes("RGB", (w, h), buf)
            index += stride
    finally:
        if proc.stdout:
            proc.stdout.close()
        proc.wait()


# -------------------------------------------------------------------- composition


def _overlay(img: Image.Image, cam, ctx: Ctx, spec: TaskSpec, actors, step: int) -> Image.Image:
    """Project the goal geometry and the actor paths onto one frame."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for shape in dedupe(shapes_of(terminal_stage(spec).curve, ctx, step)):
        _draw_shape_px(draw, cam, shape)
    for i in actors:
        path = ctx.ep.center(i)[ctx.ep.t0 : max(ctx.ep.t0 + 1, step + 1)]
        if len(path) > 2:
            px = project_polyline(cam, path[:: max(1, len(path) // 200)])
            if px is not None:
                draw.line([tuple(p) for p in px], fill=(*PATH_RGB, 235), width=2)
        pn, d = cam.project(ctx.ep.center(i)[step][None])
        if d[0] > 1e-3:
            draw.ellipse([pn[0, 0] - 5, pn[0, 1] - 5, pn[0, 0] + 5, pn[0, 1] + 5],
                         fill=(*PATH_RGB, 255))
    return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")


def _readout(rows, step: int, height: int, width: int, footer: list[str]) -> Image.Image:
    """The numbers behind the cursor, so a frame can be read without eyeballing a curve."""
    panel = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(panel)
    small = _font(11)
    draw.text((8, 6), f"t = {step}", font=_font(15), fill=FG)
    y = 28
    for name, curve, colour in rows:
        v = float(curve[min(step, len(curve) - 1)])
        draw.rectangle([8, y + 4, 14, y + 10], fill=colour)
        draw.text((20, y), name[:30], font=small, fill=DIM if name.startswith("  ") else FG)
        # A short bar makes the magnitude readable at a glance next to the number.
        bar_x = 20 + 205
        draw.rectangle([bar_x, y + 4, bar_x + 64, y + 10], outline=(70, 70, 78))
        if v > 0:
            draw.rectangle([bar_x, y + 4, bar_x + max(1, int(64 * v)), y + 10], fill=colour)
        draw.text((bar_x + 72, y), f"{v:.3f}", font=small, fill=FG)
        y += 15
        if y > height - 16 - 14 * len(footer):
            break

    # Standing facts about the episode, in the space the readout does not need.
    y = height - 8 - 14 * len(footer)
    draw.line([(8, y - 6), (width - 8, y - 6)], fill=(60, 60, 68))
    for line in footer:
        draw.text((8, y), line, font=small, fill=DIM)
        y += 14
    return panel


def _footer_lines(spec: TaskSpec, result: Result) -> list[str]:
    """Why the episode ends up where it does, beyond the curves."""
    diag = result.diagnostics
    disturbed = diag.get("disturbed_objects") or []
    off = diag.get("off_surface") or {}
    lines = [
        f"trajectory={result.trajectory_score:.3f}  peak={result.peak_score:.3f}  "
        f"final={result.final_score:.3f}  clean={result.cleanliness:.2f}",
        f"tau={spec.success_tau}  hold={spec.success_hold_steps}  "
        f"success_step={result.success_step if result.success_step is not None else '-'}"
        + ("  [proxy success]" if result.proxy_success else ""),
    ]
    if result.variant:
        lines.append(f"variant: {result.variant[:60]}")
    if disturbed:
        lines.append("disturbed: " + ", ".join(
            f"{d['name']}({d['displacement_m']}m)" for d in disturbed[:3]))
    if off:
        lines.append("off-surface: " + ", ".join(off))
    return lines


def render_episode(
    scene: str,
    result: Result,
    ep: Episode,
    out_path: Path,
    stride: int = 2,
    fps: int = 25,
    frame_width: int = 720,
) -> Path | None:
    """Write one debug video. Returns ``None`` when the scene has no usable camera."""
    video = ep.video("main")
    if video is None:
        return None
    meta = load_scene(scene, ep.n_objects)
    task = load_task(scene)
    spec = task if hasattr(task, "stages") else task.variants[0]
    ctx = Ctx(ep=ep, meta=meta)

    cam = None
    try:
        cam = load_camera(scene)
        cam.check(video)
    except (CameraUnavailable, Exception):  # noqa: BLE001 — draw without overlay
        cam = None

    fmap = frame_map(video, ep.T)
    panels, px0, px1, rows = _panels(spec, result, ctx)
    footer = _footer_lines(spec, result)
    actors = moving_objects(spec, ep) or sorted(set(spec.objects.values()))
    size = video_size(video)
    wrist = ep.video("wrist")

    scale = frame_width / size[0]
    fh = int(size[1] * scale)
    readout_h = max(panels.height - fh, 150)
    canvas_w = frame_width + panels.width
    canvas_h = max(panels.height, fh + readout_h)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-v", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{canvas_w}x{canvas_h}",
         "-r", str(fps), "-i", "pipe:0",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out_path)],
        stdin=subprocess.PIPE,
    )

    header = _font(14)
    try:
        wrist_stream = _stream_frames(wrist, stride, video_size(wrist)) if wrist else None
        for index, frame in _stream_frames(video, stride, size):
            if index >= fmap.n_frames:
                break
            step = fmap.step(index)
            if cam is not None:
                frame = _overlay(frame, cam, ctx, spec, actors, step)
            frame = frame.resize((frame_width, fh), Image.BILINEAR)

            canvas = Image.new("RGB", (canvas_w, canvas_h), BG)
            canvas.paste(frame, (0, 0))
            if wrist_stream is not None:
                try:
                    _, wf = next(wrist_stream)
                    iw = frame_width // 3
                    wf = wf.resize((iw, int(wf.height * iw / wf.width)), Image.BILINEAR)
                    canvas.paste(wf, (frame_width - iw - 6, 6))
                except StopIteration:
                    wrist_stream = None

            canvas.paste(_readout(rows, step, readout_h, frame_width, footer), (0, fh))
            canvas.paste(panels, (frame_width, 0))

            draw = ImageDraw.Draw(canvas)
            cx = frame_width + px0 + (px1 - px0) * (step / max(ctx.T - 1, 1))
            draw.line([(cx, 0), (cx, panels.height)], fill=CURSOR, width=2)
            flag = "SUCCESS" if result.success else "no success"
            proxy = " [proxy]" if result.proxy_success else ""
            title = (f"{scene} {result.policy}/{result.episode}  "
                     f"score={result.trajectory_score:.3f}  {flag}{proxy}")
            # Banded, because this sits over the rollout and the frame behind it is not
            # guaranteed to be dark — a caption that becomes unreadable on a bright table
            # is worse than one that covers a few pixels.
            draw.rectangle([0, fh - 22, frame_width, fh], fill=BG)
            draw.text((8, fh - 19), title, font=header,
                      fill=(90, 230, 140) if result.success else FG)

            enc.stdin.write(canvas.tobytes())
    finally:
        if enc.stdin:
            enc.stdin.close()
        enc.wait()
    return out_path


def render_scene(
    scene: str,
    out_dir: Path | None = None,
    episodes: int | None = 3,
    stride: int = 2,
    fps: int = 25,
    runs: list[str] | None = None,
) -> list[Path]:
    """Debug videos for a scene.

    ``runs`` names episodes explicitly; ``episodes=None`` renders every episode of the
    scene; otherwise the worst, median and best by trajectory score.
    """
    out_dir = out_dir or (OUT_DIR / "video" / scene)
    task = load_task(scene)
    scored: list[tuple[Episode, Result]] = []
    for path in find_episodes(scene):
        ep = Episode.from_npz(path)
        scored.append((ep, evaluate(task, ep, load_scene(scene, ep.n_objects))))

    if runs:
        chosen = [(ep, r) for ep, r in scored if r.episode in runs]
    elif episodes is None:
        chosen = sorted(scored, key=lambda er: -er[1].trajectory_score)
    else:
        ordered = sorted(scored, key=lambda er: er[1].trajectory_score)
        picks = {0: "worst", len(ordered) // 2: "median", len(ordered) - 1: "best"}
        chosen = [ordered[i] for i in sorted(picks)[:episodes]] if ordered else []

    written = []
    for ep, result in chosen:
        name = f"{scene}_{result.policy}_{result.episode}.mp4"
        out = out_dir / name
        # Skip what is already rendered, so a long run over every episode can be resumed
        # after an interruption instead of starting again.
        if out.exists() and out.stat().st_size > 0:
            print(f"  have   {out}")
            written.append(out)
            continue
        got = render_episode(scene, result, ep, out, stride=stride, fps=fps)
        if got:
            written.append(got)
            print(f"  wrote {got}")
        else:
            print(f"  skipped {name}: no main video")
    return written
