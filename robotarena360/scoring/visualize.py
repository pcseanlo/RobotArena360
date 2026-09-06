"""Making a success condition visible.

Four views, each answering a question the score alone cannot:

1. :func:`overlay_figure` — the goal region drawn on the actual rendered frame. *Is the
   condition where I think it is?* This is the check that would have caught ``droid34``'s
   sheet being bound to the wrong object.
2. :func:`scene_map_figure` — the same geometry from above and from the side, metrically
   exact, including what the camera cannot see.
3. :func:`term_timeline_figure` — the terminal condition broken into its terms over time.
   *Which term is actually doing the work?* A term true for most of an episode contributes
   nothing to a product, which is how ``droid1142``'s pour was scoring 0.94.
4. :func:`sweep_figure` — success count against a swept threshold. *Is this verdict robust
   or is it sitting on a cliff?*

All four return base64 PNGs for inline embedding, matching ``report.stage_curve_figure``.
"""

from __future__ import annotations

import base64
import io
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon as MplPolygon  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from .camera import CameraUnavailable, load_camera, project_polyline  # noqa: E402
from .loader import Episode  # noqa: E402
from .primitives import Ctx  # noqa: E402
from .review import _font, extract_frames  # noqa: E402
from .scene import SceneMeta  # noqa: E402
from .shapes import CONTEXT, GOAL, LIMIT, Circle, HalfPlane, HeightLine, Rect, shapes_of  # noqa: E402
from .spec import Result, TaskSpec  # noqa: E402

#: Role colours, shared between the pixel overlay (RGB) and the maps (matplotlib).
ROLE_RGB = {GOAL: (60, 220, 130), LIMIT: (255, 170, 60), CONTEXT: (150, 150, 160)}
ROLE_HEX = {GOAL: "#3cdc82", LIMIT: "#ffaa3c", CONTEXT: "#9696a0"}
PATH_RGB = (90, 170, 255)


def _b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=95, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _img_b64(img: Image.Image) -> str:
    """Photographic sheets go out as JPEG: 521 KB as PNG against 158 KB here, and the
    gallery embeds one per scene."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92, optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def terminal_stage(spec: TaskSpec):
    return next(s for s in spec.stages if s.name == spec.terminal)


def dedupe(shapes: list) -> list:
    """Drop repeats. ``place_all_in`` asks about the same bowl once per object."""
    out, seen = [], set()
    for s in shapes:
        key = (type(s).__name__, s.label, s.role, repr(np.round(s.outline(), 4).tolist()))
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def key_steps(result: Result, T: int) -> list[tuple[int, str]]:
    """The few steps worth drawing: start, peak, success, end."""
    steps: dict[int, str] = {}
    steps[5] = "start"
    peak = int(np.argmax(result.score_curve))
    steps[peak] = f"peak score {result.trajectory_score:.2f}"
    if result.success_step is not None:
        steps[result.success_step] = f"SUCCESS (t={result.success_step})"
    steps[T - 1] = "end"
    return sorted(steps.items())


def moving_objects(spec: TaskSpec, ep: Episode, min_travel: float = 0.02) -> list[int]:
    """Objects named by the spec that actually move — the ones whose path is worth drawing."""
    out = []
    for i in sorted(set(spec.objects.values())):
        travel = float(np.max(np.linalg.norm(ep.center(i) - ep.rest_center(i), axis=-1)))
        if travel >= min_travel:
            out.append(i)
    return out


# --------------------------------------------------------------- 1. camera overlay


def _mostly_off_frame(cam, shape, threshold: float = 0.3) -> bool:
    """Is much of this shape outside the image?

    Worth saying out loud: in ``droid28`` the jug sits at the very edge of frame and its
    mouth is seen nearly edge-on, so the goal draws as a three-pixel sliver. That looks
    exactly like a broken overlay, and a reviewer should be told which it is.
    """
    px, depth = cam.project(shape.outline())
    if np.any(depth <= 1e-3):
        return True
    w, h = cam.size
    outside = (px[:, 0] < 0) | (px[:, 0] > w) | (px[:, 1] < 0) | (px[:, 1] > h)
    return float(outside.mean()) > threshold


def _draw_shape_px(draw: ImageDraw.ImageDraw, cam, shape, width: int = 2) -> None:
    """Draw one shape onto an RGBA overlay. Areas are filled so they read as regions."""
    px = project_polyline(cam, shape.outline())
    if px is None:
        return
    rgb = ROLE_RGB.get(shape.role, ROLE_RGB[CONTEXT])
    pts = [tuple(p) for p in px]
    if isinstance(shape, HalfPlane):
        draw.line(pts, fill=(*rgb, 255), width=width + 1)
        # Which side of the line is the goal is not inferable from the line itself, so
        # project a short step along the normal and draw it as an arrow.
        n = np.asarray(shape.normal, dtype=float)
        n = n / max(float(np.linalg.norm(n)), 1e-9)
        mid = shape.line_xy().mean(axis=0)
        tip = np.array([[mid[0] + n[0] * 0.08, mid[1] + n[1] * 0.08, shape.z]])
        tip_px, tip_d = cam.project(tip)
        base_px, base_d = cam.project(np.array([[mid[0], mid[1], shape.z]]))
        if tip_d[0] > 1e-3 and base_d[0] > 1e-3:
            draw.line([tuple(base_px[0]), tuple(tip_px[0])], fill=(*rgb, 255), width=width + 1)
            draw.ellipse([tip_px[0, 0] - 3, tip_px[0, 1] - 3, tip_px[0, 0] + 3, tip_px[0, 1] + 3],
                         fill=(*rgb, 255))
    elif isinstance(shape, HeightLine):
        draw.line(pts, fill=(*rgb, 255), width=width + 1)
    else:
        # A filled area is far easier to judge against the pixels than an outline: the
        # question being asked is "does the goal cover the right part of the table?".
        draw.polygon(pts, fill=(*rgb, 60 if shape.role == GOAL else 28),
                     outline=(*rgb, 255), width=width)


def overlay_figure(
    scene: str,
    ep: Episode,
    meta: SceneMeta,
    spec: TaskSpec,
    result: Result,
    tile_width: int = 430,
) -> str | None:
    """Frames at the key steps with the success geometry projected on top.

    Returns ``None`` when the scene has no usable camera, rather than drawing an overlay
    that would be plausibly and invisibly offset.
    """
    video = ep.video("main")
    if video is None:
        return None
    try:
        cam = load_camera(scene)
        cam.check(video)
    except (CameraUnavailable, Exception):  # noqa: BLE001 — skip, never mislead
        return None

    ctx = Ctx(ep=ep, meta=meta)
    stage = terminal_stage(spec)
    actors = moving_objects(spec, ep) or sorted(set(spec.objects.values()))
    steps = key_steps(result, ep.T)
    off_frame = False

    with tempfile.TemporaryDirectory() as tmp:
        frames = extract_frames(video, [s for s, _ in steps], Path(tmp))
        tiles: list[Image.Image] = []
        for step, why in steps:
            if step not in frames:
                continue
            img = Image.open(frames[step]).convert("RGB")
            layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(layer)

            for shape in dedupe(shapes_of(stage.curve, ctx, step)):
                _draw_shape_px(draw, cam, shape)
                if shape.role == GOAL:
                    off_frame |= _mostly_off_frame(cam, shape)

            # Path so far, so the still frame carries the history that led to it.
            for i in actors:
                path = ep.center(i)[5 : max(6, step + 1)]
                if len(path) > 2:
                    px = project_polyline(cam, path[:: max(1, len(path) // 200)])
                    if px is not None:
                        draw.line([tuple(p) for p in px], fill=(*PATH_RGB, 235), width=2)
                p0, _ = cam.project(ep.rest_center(i)[None])
                pn, _ = cam.project(ep.center(i)[step][None])
                r = 5
                draw.ellipse([p0[0, 0] - r, p0[0, 1] - r, p0[0, 0] + r, p0[0, 1] + r],
                             outline=(*PATH_RGB, 255), width=2)
                draw.ellipse([pn[0, 0] - r, pn[0, 1] - r, pn[0, 0] + r, pn[0, 1] + r],
                             fill=(*PATH_RGB, 255))
            img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")

            scale = tile_width / img.width
            img = img.resize((tile_width, int(img.height * scale)), Image.LANCZOS)
            term = result.gated[spec.terminal][step]
            canvas = Image.new("RGB", (tile_width, img.height + 38), (18, 18, 20))
            canvas.paste(img, (0, 0))
            d = ImageDraw.Draw(canvas)
            d.text((5, img.height + 3), f"t={step}  {why}", font=_font(12), fill=(235, 235, 235))
            d.text((5, img.height + 19), f"{spec.terminal}={term:.2f}   score={result.score_curve[step]:.2f}",
                   font=_font(12), fill=(235, 235, 235))
            tiles.append(canvas)

    if not tiles:
        return None

    cols = len(tiles)
    tw, th = tiles[0].width, max(t.height for t in tiles)
    header = 42
    sheet = Image.new("RGB", (cols * tw, header + th), (12, 12, 14))
    d = ImageDraw.Draw(sheet)
    title = f"{scene}  {result.policy}/{result.episode}  —  goal geometry projected into the render"
    d.text((8, 5), title, font=_font(15), fill=(255, 255, 255))
    if off_frame:
        d.text((8 + int(7.6 * len(title)), 5), "  [goal partly off-frame — read the map instead]",
               font=_font(13), fill=(255, 170, 60))
    x = 8
    for name, rgb in (("goal region", ROLE_RGB[GOAL]), ("threshold / rim", ROLE_RGB[LIMIT]),
                      ("referent", ROLE_RGB[CONTEXT]),
                      ("object path (open circle = start)", PATH_RGB)):
        d.text((x, 24), "■", font=_font(11), fill=rgb)
        d.text((x + 13, 24), name, font=_font(11), fill=(170, 170, 175))
        x += 13 + int(6.1 * len(name)) + 16
    for i, tile in enumerate(tiles):
        sheet.paste(tile, (i * tw, header))
    return _img_b64(sheet)


# ------------------------------------------------------------ 2. top-down + side


def scene_map_figure(
    scene: str, ep: Episode, meta: SceneMeta, spec: TaskSpec, result: Result
) -> str:
    """Metric top-down and side views of the goal, independent of the camera."""
    ctx = Ctx(ep=ep, meta=meta)
    stage = terminal_stage(spec)
    step = int(np.argmax(result.score_curve))
    shapes = dedupe(shapes_of(stage.curve, ctx, step))
    actors = moving_objects(spec, ep) or sorted(set(spec.objects.values()))

    fig, (ax, axz) = plt.subplots(1, 2, figsize=(12.4, 5.0),
                                  gridspec_kw={"width_ratios": [1.25, 1]})

    # --- top-down (x forward, y left). Plotted with +y to the left of the page so the
    # picture matches the robot's own view rather than the maths convention.
    corners = meta.surface.corners_xy()
    # Plotted as (-y, x) so the page matches the robot's own view: forward is up, left is
    # left. The table is drawn as its true rotated rectangle, not its envelope — three
    # scenes have tables yawed ~78 degrees.
    ax.add_patch(MplPolygon(np.column_stack([-corners[:, 1], corners[:, 0]]), closed=True,
                            facecolor="#f2efe6", edgecolor="#b9b0a0", lw=1.4, zorder=0))
    for o in meta.objects:
        c = ep.rest_center(o.index)
        e = ep.rest_extent(o.index)
        ax.add_patch(plt.Rectangle((-(c[1] + e[1] / 2), c[0] - e[0] / 2), e[1], e[0],
                                   fill=False, edgecolor="#888", lw=0.9, zorder=2))
        ax.text(-c[1], c[0] + e[0] / 2 + 0.012, f"{o.index} {o.name}", fontsize=6.5,
                ha="center", color="#555", zorder=3)

    for s in shapes:
        col = ROLE_HEX.get(s.role, ROLE_HEX[CONTEXT])
        if isinstance(s, (Rect, Circle)):
            xy = s.xy()
            ax.fill(-xy[:, 1], xy[:, 0], color=col, alpha=0.16 if s.role == GOAL else 0.07,
                    zorder=1)
            ax.plot(-xy[:, 1], xy[:, 0], color=col, lw=1.6,
                    ls="-" if s.role == GOAL else "--", zorder=4, label=s.label)
        elif isinstance(s, HalfPlane):
            xy = s.line_xy()
            ax.plot(-xy[:, 1], xy[:, 0], color=col, lw=2.0, ls="-", zorder=4, label=s.label)
            n = np.asarray(s.normal, dtype=float)
            mid = xy.mean(axis=0)
            ax.annotate("", xy=(-(mid[1] + n[1] * 0.07), mid[0] + n[0] * 0.07),
                        xytext=(-mid[1], mid[0]),
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.6), zorder=4)

    for i in actors:
        p = ep.center(i)[5:]
        ax.plot(-p[:, 1], p[:, 0], color="#4c8bf5", lw=1.2, alpha=0.85, zorder=5)
        ax.plot(-p[0, 1], p[0, 0], "o", mfc="none", mec="#4c8bf5", ms=7, zorder=6)
        ax.plot(-p[step - 5, 1], p[step - 5, 0], "o", color="#4c8bf5", ms=7, zorder=6)

    ax.set_aspect("equal")
    ax.set_xlabel("$-y$  (right $\\rightarrow$)")
    ax.set_ylabel("$x$  (forward $\\uparrow$)")
    has_xy_goal = bool(ax.get_legend_handles_labels()[1])
    ax.set_title(
        f"{scene} — top-down at t={step}" if has_xy_goal
        else f"{scene} — top-down at t={step}  (no horizontal goal: see the side view)",
        fontsize=10,
    )
    if has_xy_goal:
        ax.legend(fontsize=6.5, loc="upper left", framealpha=0.9)
    ax.tick_params(labelsize=7)

    # --- side view: heights over time, which is where containment and lift live.
    t = np.arange(ep.T)
    for i in actors:
        axz.plot(t, ep.bottom(i), color="#4c8bf5", lw=1.3,
                 label=f"obj{i} underside")
        axz.axhline(float(ep.rest_bottom(i)), color="#9696a0", lw=1.0, ls=":",
                    label=f"obj{i} rest height")
    for s in shapes:
        if isinstance(s, HeightLine):
            axz.axhline(s.z, color=ROLE_HEX.get(s.role, "#999"), lw=1.5, ls="--",
                        label=s.label)
        elif isinstance(s, Rect) and s.role == GOAL:
            axz.axhline(s.z, color=ROLE_HEX[GOAL], lw=1.2, ls="-.", alpha=0.7,
                        label=f"{s.label} (height)")
    axz.axvline(step, color="#333", lw=0.9, alpha=0.5)
    if result.success_step is not None:
        axz.axvline(result.success_step, color="#2a9d5c", lw=1.4)
    # Without a floor on the range, a task with no height component autoscales to a couple
    # of millimetres and physics jitter reads as the object bouncing.
    lo, hi = axz.get_ylim()
    if hi - lo < 0.04:
        mid = 0.5 * (lo + hi)
        axz.set_ylim(mid - 0.02, mid + 0.02)
    axz.set_xlabel("step")
    axz.set_ylabel("z (m)")
    axz.set_title("heights over time", fontsize=10)
    axz.legend(fontsize=6.5, loc="best", framealpha=0.9)
    axz.tick_params(labelsize=7)

    fig.tight_layout()
    return _b64(fig)


# --------------------------------------------------------- 3. term decomposition


def leaf_terms(curve, max_terms: int = 8) -> list:
    """Flatten a combinator to its leaves, so a conjunction can be judged term by term."""
    leaves: list = []

    def walk(c) -> None:
        if len(leaves) >= max_terms:
            return
        if not c.parts:
            leaves.append(c)
            return
        for p in c.parts:
            walk(p)

    walk(curve)
    return leaves


def _short(label: str, n: int = 46) -> str:
    return label if len(label) <= n else label[: n - 1] + "…"


#: Terms that are *meant* to hold most of the time: they guard against a goal being
#: claimed mid-flight, rather than representing progress themselves. Flagging these as
#: ambient would bury the signal among expected noise.
GUARD_PREFIXES = ("settled", "on_surface", "within_footprint", "upright")


def _is_guard(label: str) -> bool:
    return label.startswith(GUARD_PREFIXES)


def term_timeline_figure(
    ep: Episode, meta: SceneMeta, spec: TaskSpec, result: Result
) -> str:
    """The terminal condition, term by term, with the hold window marked.

    The row to look at is any term shaded almost everywhere: it is satisfied ambiently and
    is contributing nothing to the conjunction.
    """
    ctx = Ctx(ep=ep, meta=meta)
    stage = terminal_stage(spec)
    terms = leaf_terms(stage.curve)
    rows = [(_short(c.label), c(ctx), _is_guard(c.label)) for c in terms]
    rows.append((f"[gate] prereqs of {spec.terminal}", result.gates[spec.terminal], True))
    rows.append((f"[terminal] {spec.terminal} (gated)", result.gated[spec.terminal], True))

    fig, ax = plt.subplots(figsize=(11.5, 0.42 * len(rows) + 1.9))
    tau = spec.success_tau
    gate = result.gates[spec.terminal]
    for k, (name, curve, guard) in enumerate(rows):
        y = len(rows) - k - 1
        held = curve >= tau
        frac = float(held.mean())
        # "Free" satisfaction: the term holds while the stage's prerequisites do not. That,
        # not mere frequency, is the reward-hacking tell — in droid1142 `tilted` was true
        # for 75% of the episode because the cup had been knocked over, long before it was
        # ever carried over the bowl. A term that holds for most of an episode *after* the
        # gate opens is just a goal achieved early and kept, which is what success is.
        free = float((held & (gate < 0.1)).mean())
        suspect = free > 0.25 and not guard
        ax.imshow(curve[None, :], aspect="auto", cmap="Greens", vmin=0, vmax=1,
                  extent=(0, len(curve), y, y + 0.82))
        ax.text(-len(curve) * 0.012, y + 0.41, name, ha="right", va="center", fontsize=8,
                family="monospace")
        flag = f"  <- {free:.0%} of it with prereqs unmet: satisfied for free" if suspect else ""
        ax.text(len(curve) * 1.008, y + 0.41, f"{frac:5.0%}{flag}", ha="left", va="center",
                fontsize=7.5, color="#b3670f" if suspect else "#555", family="monospace")

    if result.success_step is not None:
        s = result.success_step
        ax.axvspan(s, s + spec.success_hold_steps, color="#2a9d5c", alpha=0.25)
        ax.axvline(s, color="#2a9d5c", lw=1.5)
        ax.text(s, len(rows) + 0.05, f"success: {spec.success_hold_steps} steps held",
                fontsize=7.5, color="#2a9d5c")

    ax.set_ylim(0, len(rows))
    ax.set_xlim(0, len(rows[0][1]))
    ax.set_yticks([])
    ax.set_xlabel("step")
    ax.set_title(
        f"{spec.scene} {result.policy}/{result.episode} — terms of '{spec.terminal}'"
        f"   (shaded = satisfied; right column = share of episode held)",
        fontsize=9.5,
    )
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    return _b64(fig)


# ------------------------------------------------------------ 4. threshold sweep


def sweep_figure(scene: str, sweep, episodes: list[Episode], meta_by_n: dict) -> str | None:
    """Success count and mean score against a swept threshold.

    Answers whether a verdict is robust or balanced on a cliff — the difference between
    "the threshold is a judgement call" and "the threshold is deciding the result".
    """
    from .spec import evaluate

    counts, means = [], []
    for value in sweep.values:
        spec = sweep.build(value)
        results = [evaluate(spec, ep, meta_by_n[ep.n_objects]) for ep in episodes]
        counts.append(sum(r.success for r in results))
        means.append(float(np.mean([r.trajectory_score for r in results])))

    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.plot(sweep.values, counts, "o-", color="#2a9d5c", label="successes")
    ax.set_xlabel(sweep.label)
    ax.set_ylabel("successes", color="#2a9d5c")
    ax.set_ylim(-0.3, max(len(episodes), max(counts) + 1))
    ax.axvline(sweep.default, color="#333", ls="--", lw=1.2)
    ax.text(sweep.default, ax.get_ylim()[1] * 0.96, "  chosen", fontsize=8, va="top")

    ax2 = ax.twinx()
    ax2.plot(sweep.values, means, "s--", color="#4c8bf5", ms=4, label="mean score")
    ax2.set_ylabel("mean score", color="#4c8bf5")
    ax2.set_ylim(0, 1)

    ax.set_title(f"{scene} — sensitivity to {sweep.label}", fontsize=10)
    ax.tick_params(labelsize=8)
    ax2.tick_params(labelsize=8)
    fig.tight_layout()
    return _b64(fig)


# ------------------------------------------------------------------ orchestration


def figure_mime(name: str) -> str:
    """Overlays are photographic frames encoded as JPEG; the plots stay PNG."""
    return "image/jpeg" if name.startswith("overlay") else "image/png"


def figure_suffix(name: str) -> str:
    return ".jpg" if figure_mime(name) == "image/jpeg" else ".png"


def scene_figures(scene: str, episodes: int = 2) -> dict[str, str]:
    """Every success-condition figure for one scene, as ``name -> base64 PNG``.

    Overlays and timelines are drawn for the highest-scoring episodes: a condition is
    easiest to falsify where it claims the most. The maps and the sweep are per-scene.
    """
    from .loader import find_episodes
    from .registry import load_task
    from .scene import load_scene
    from .spec import evaluate, evaluate_spec

    task = load_task(scene)
    eps = [Episode.from_npz(p) for p in find_episodes(scene)]
    meta_by_n = {ep.n_objects: load_scene(scene, ep.n_objects) for ep in eps}
    scored = [(ep, evaluate(task, ep, meta_by_n[ep.n_objects])) for ep in eps]
    scored.sort(key=lambda er: -er[1].trajectory_score)

    figures: dict[str, str] = {}
    best_ep, best_res = scored[0]
    best_meta = meta_by_n[best_ep.n_objects]

    # A TaskGroup scores by its best reading, so draw the reading that actually won.
    def spec_for(ep: Episode, result: Result) -> TaskSpec:
        if hasattr(task, "stages"):
            return task
        return max(task.variants,
                   key=lambda v: (lambda r: (r.success, r.trajectory_score))(
                       evaluate_spec(v, ep, meta_by_n[ep.n_objects])))

    figures["map"] = scene_map_figure(scene, best_ep, best_meta, spec_for(best_ep, best_res),
                                      best_res)

    for rank, (ep, res) in enumerate(scored[:episodes]):
        tag = "best" if rank == 0 else f"ep{rank + 1}"
        spec = spec_for(ep, res)
        meta = meta_by_n[ep.n_objects]
        overlay = overlay_figure(scene, ep, meta, spec, res)
        if overlay:
            figures[f"overlay_{tag}_{res.policy}"] = overlay
        figures[f"terms_{tag}_{res.policy}"] = term_timeline_figure(ep, meta, spec, res)

    sweep = getattr(load_task_module(scene), "SWEEP", None)
    if sweep is not None:
        fig = sweep_figure(scene, sweep, eps, meta_by_n)
        if fig:
            figures["sweep"] = fig
    return figures


def load_task_module(scene: str):
    """The task *module*, for optional declarations like ``SWEEP`` that are not on the spec."""
    import importlib

    return importlib.import_module(f"robotarena360.task_specs.{scene}")
