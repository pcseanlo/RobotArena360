"""Reporting: stage-curve plots, a cross-task leaderboard, and an HTML gallery."""

from __future__ import annotations

import base64
import csv
import html
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .loader import Episode, find_episodes  # noqa: E402
from .paths import OUT_DIR, TASKS_DIR  # noqa: E402
from .registry import TaskNotFound, load_task  # noqa: E402
from .scene import load_scene  # noqa: E402
from .spec import Result, evaluate  # noqa: E402

POLICY_COLORS = {"pi": "#4c8bf5", "gr00t": "#e8833a", "molmoact2": "#3fae7a", "cosmos3": "#b06ec4"}


def _score_scene(scene: str) -> list[Result]:
    task = load_task(scene)
    out = []
    for path in find_episodes(scene):
        ep = Episode.from_npz(path)
        out.append(evaluate(task, ep, load_scene(scene, ep.n_objects)))
    return out


def stage_curve_figure(scene: str, results: list[Result]) -> str:
    """Stacked stage curves per episode, as a base64 PNG for inline embedding.

    Degenerate detectors (flat curves, stages that never move) are obvious at a glance
    here in a way they are not in a table of peaks.
    """
    stage_names = list(results[0].gated)
    n = len(results)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.5 * rows), squeeze=False)
    cmap = plt.get_cmap("viridis")
    colors = [cmap(i / max(1, len(stage_names) - 1)) for i in range(len(stage_names))]

    for ax, r in zip(axes.flat, sorted(results, key=lambda r: -r.trajectory_score)):
        ax.stackplot(
            np.arange(len(r.score_curve)),
            *[r.gated[s] / max(1, len(stage_names)) for s in stage_names],
            labels=stage_names,
            colors=colors,
        )
        ax.plot(r.score_curve, color="#111", lw=1.2, label="score")
        ax.set_ylim(0, 1)
        ax.set_title(
            f"{r.policy} {r.episode[-11:]}  {r.trajectory_score:.2f}"
            + ("  SUCCESS" if r.success else ""),
            fontsize=9,
        )
        ax.tick_params(labelsize=7)
    for ax in axes.flat[n:]:
        ax.axis("off")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False)
    fig.suptitle(f"{scene} — gated stage curves (stacked) and total score", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def leaderboard_rows(all_results: dict[str, list[Result]]) -> list[dict]:
    rows = []
    for scene, results in all_results.items():
        for r in results:
            rows.append(
                {
                    "scene": scene,
                    "policy": r.policy,
                    "episode": r.episode,
                    "score": round(r.trajectory_score, 4),
                    "final_score": round(r.final_score, 4),
                    "success": int(r.success),
                    "proxy_success": int(r.proxy_success),
                    "variant": r.variant or "",
                }
            )
    return rows


def _policy_table(rows: list[dict]) -> list[dict]:
    policies = sorted({r["policy"] for r in rows})
    scenes = sorted({r["scene"] for r in rows})
    table = []
    for p in policies:
        sub = [r for r in rows if r["policy"] == p]
        # Exclude proxy scenes from the headline success count: those successes are
        # kinematic and not comparable with the rest.
        real = [r for r in sub if not r["proxy_success"]]
        table.append(
            {
                "policy": p,
                "episodes": len(sub),
                "scenes": len({r["scene"] for r in sub}),
                "mean_score": round(float(np.mean([r["score"] for r in sub])), 3),
                "successes": sum(r["success"] for r in real),
                "success_rate": round(sum(r["success"] for r in real) / max(1, len(real)), 3),
            }
        )
    return sorted(table, key=lambda r: -r["mean_score"])


def _html_table(rows: list[dict], columns: list[str]) -> str:
    head = "".join(f"<th>{html.escape(c)}</th>" for c in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(r.get(c, '')))}</td>" for c in columns) + "</tr>"
        for r in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


CSS = """
:root { color-scheme: light dark; }
body { font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
       margin: 0 auto; max-width: 1100px; padding: 2rem 1.25rem; }
h1 { margin-bottom: .2rem; } h2 { margin-top: 2.5rem; border-bottom: 1px solid #8884; padding-bottom: .3rem; }
h3 { margin-bottom: .3rem; font-size: 1.05rem; }
.sub { opacity: .7; margin-top: 0; }
table { border-collapse: collapse; width: 100%; margin: .8rem 0; font-size: 13.5px; }
th, td { text-align: left; padding: .35rem .6rem; border-bottom: 1px solid #8883; }
th { font-weight: 600; }
img { width: 100%; height: auto; border-radius: 6px; margin: .5rem 0; }
.scene { margin-bottom: 2.5rem; }
.tag { display: inline-block; font-size: 11.5px; padding: .1rem .45rem; border-radius: 4px;
       background: #8883; margin-left: .4rem; vertical-align: middle; }
.proxy { background: #d9822b33; color: #b3670f; }
.notes { opacity: .8; font-size: 13.5px; }
details { margin: .5rem 0; } summary { cursor: pointer; font-size: 13.5px; }
pre { white-space: pre-wrap; font-size: 12.5px; background: #8881; padding: .6rem; border-radius: 6px; }
@media (prefers-color-scheme: dark) { .proxy { color: #e8a55c; } }
"""


#: Caption for each figure, so the gallery says what the picture is for rather than
#: leaving a reviewer to infer it.
FIGURE_CAPTIONS = {
    "map": "Top-down and side view of the goal, in metres. The shaded area is the region "
           "the object must reach; the blue trace is where it actually went.",
    "overlay": "The same goal geometry projected into the rendered frame. If the shaded "
               "region does not sit on the thing the instruction names, the success "
               "condition is bound to the wrong place.",
    "terms": "The success condition split into its terms. A term shaded almost everywhere "
             "while the prerequisites are unmet is satisfied for free and is contributing "
             "nothing.",
    "sweep": "How the verdict responds to the threshold. Flat means the choice of number "
             "is not deciding the outcome.",
}


def _caption_for(name: str) -> str:
    for key, text in FIGURE_CAPTIONS.items():
        if name.startswith(key):
            return text
    return ""


def _success_condition_block(scene: str) -> str:
    """The success-condition figures for one scene, collapsed behind a summary."""
    try:
        from .visualize import figure_mime, scene_figures

        figures = scene_figures(scene, episodes=1)
    except Exception as exc:  # noqa: BLE001 — a figure must never break the report
        return f"<p class='notes'>(success-condition figures unavailable: {html.escape(str(exc))})</p>"
    if not figures:
        return ""
    body = []
    for name, b64 in figures.items():
        caption = _caption_for(name)
        body.append(f"<p class='notes'><b>{html.escape(name)}</b> — {html.escape(caption)}</p>")
        body.append(f"<img alt='{scene} {name}' src='data:{figure_mime(name)};base64,{b64}'>")
    return (
        "<details><summary>what the success condition looks like</summary>"
        + "".join(body)
        + "</details>"
    )


def build_report(scenes: list[str], out_dir: Path | None = None) -> Path:
    """Write ``leaderboard.csv`` and a self-contained ``gallery.html``."""
    out_dir = out_dir or OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results: dict[str, list[Result]] = {}
    for scene in scenes:
        try:
            all_results[scene] = _score_scene(scene)
        except TaskNotFound:
            continue
    if not all_results:
        raise RuntimeError("no scored scenes")

    rows = leaderboard_rows(all_results)
    csv_path = out_dir / "leaderboard.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    policy_rows = _policy_table(rows)
    scene_rows = []
    for scene, results in all_results.items():
        task = load_task(scene)
        scores = [r.trajectory_score for r in results]
        scene_rows.append(
            {
                "scene": scene,
                "instruction": task.instruction,
                "n": len(results),
                "mean": round(float(np.mean(scores)), 3),
                "max": round(float(np.max(scores)), 3),
                "successes": sum(r.success for r in results),
                "proxy": "yes" if getattr(task, "proxy_success", False) else "",
            }
        )

    parts = [
        f"<style>{CSS}</style>",
        "<h1>DROID trajectory evaluation</h1>",
        f"<p class='sub'>{len(rows)} episodes across {len(all_results)} scenes. "
        "Score is max-over-time of the gated staged progress curve, in [0,1]. "
        "No penalties are applied; side effects are diagnostics only.</p>",
        "<h2>By policy</h2>",
        "<p class='notes'>Success counts exclude proxy scenes, whose success is kinematic "
        "and not comparable with the rest.</p>",
        _html_table(policy_rows, ["policy", "episodes", "scenes", "mean_score", "successes", "success_rate"]),
        "<h2>By scene</h2>",
        _html_table(scene_rows, ["scene", "instruction", "n", "mean", "max", "successes", "proxy"]),
        "<h2>Per-scene detail</h2>",
    ]

    for scene, results in all_results.items():
        task = load_task(scene)
        proxy = "<span class='tag proxy'>proxy success</span>" if getattr(task, "proxy_success", False) else ""
        parts.append(f"<div class='scene'><h3>{scene}{proxy}</h3>")
        parts.append(f"<p class='sub'>{html.escape(task.instruction)}</p>")
        if getattr(task, "notes", ""):
            parts.append(f"<p class='notes'>{html.escape(task.notes)}</p>")
        parts.append(f"<img alt='{scene} stage curves' src='data:image/png;base64,{stage_curve_figure(scene, results)}'>")
        parts.append(_success_condition_block(scene))
        parts.append(
            _html_table(
                sorted(
                    [
                        {
                            "policy": r.policy,
                            "episode": r.episode,
                            "score": f"{r.trajectory_score:.3f}",
                            "final": f"{r.final_score:.3f}",
                            "success": "yes" if r.success else "",
                            "reading": r.variant or "",
                        }
                        for r in results
                    ],
                    key=lambda r: -float(r["score"]),
                ),
                ["policy", "episode", "score", "final", "success", "reading"],
            )
        )
        review = TASKS_DIR / f"{scene}.review.md"
        if review.exists():
            parts.append(
                "<details><summary>frame-review verdict</summary>"
                f"<pre>{html.escape(review.read_text())}</pre></details>"
            )
        parts.append("</div>")

    html_path = out_dir / "gallery.html"
    html_path.write_text(
        f"<!doctype html><html><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>DROID trajectory evaluation</title></head><body>{''.join(parts)}</body></html>"
    )
    return html_path
