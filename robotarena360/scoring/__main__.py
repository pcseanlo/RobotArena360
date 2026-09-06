"""Maintainer tools: ``python -m robotarena360.scoring {score,check,review,video,viz,report} <scene|all>``.

These operate on the rollout root given by ``RA360_ROLLOUT_ROOT`` (or ``--root``) and read
scene assets from ``ROBOTARENA360_ASSETS``. The benchmark entry points are ``ra360 run`` and
``ra360 score``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .loader import Episode, find_episodes, list_scenes
from .paths import OUT_DIR
from .registry import TaskNotFound, load_task
from .scene import load_scene
from .spec import Result, evaluate


def stages_of(task) -> list:
    """Stages of a spec, or of the first variant of a group (they share a shape)."""
    return list(getattr(task, "stages", None) or task.variants[0].stages)


def _scenes(argument: str) -> list[str]:
    return list_scenes() if argument == "all" else argument.split(",")


def score_scene(scene: str) -> list[Result]:
    task = load_task(scene)
    results = []
    for path in find_episodes(scene):
        episode = Episode.from_npz(path)
        meta = load_scene(scene, episode.n_objects)
        results.append(evaluate(task, episode, meta))
    return results


def _print_scene(scene: str, results: list[Result], verbose: bool) -> None:
    task = load_task(scene)
    proxy = " [proxy success]" if getattr(task, "proxy_success", False) else ""
    print(f"\n=== {scene}: {task.instruction!r}{proxy}")
    for r in sorted(results, key=lambda r: -r.trajectory_score):
        flag = "SUCCESS" if r.success else "       "
        line = (
            f"  {flag} {r.policy:10} {r.episode}  score={r.trajectory_score:.3f} "
            f"peak={r.peak_score:.3f} final={r.final_score:.3f} clean={r.cleanliness:.2f}"
        )
        if r.variant:
            line += f"  [{r.variant}]"
        print(line)
        if verbose:
            print("           " + "  ".join(f"{k}={v:.2f}" for k, v in r.stage_peaks.items()))
            disturbed = r.diagnostics.get("disturbed_objects") or []
            if disturbed:
                print("           disturbed: " + ", ".join(
                    f"{d['name']}({d['displacement_m']}m)" for d in disturbed
                ))


def cmd_score(args: argparse.Namespace) -> int:
    rows: list[dict] = []
    for scene in _scenes(args.scene):
        try:
            results = score_scene(scene)
        except TaskNotFound as exc:
            print(f"  !! {scene}: {exc}", file=sys.stderr)
            continue
        _print_scene(scene, results, args.verbose)
        for r in results:
            rows.append(
                {
                    "scene": r.scene,
                    "policy": r.policy,
                    "episode": r.episode,
                    "score": round(r.trajectory_score, 4),
                    "peak_score": round(r.peak_score, 4),
                    "final_score": round(r.final_score, 4),
                    "cleanliness": round(r.cleanliness, 4),
                    "success": int(r.success),
                    "success_step": r.success_step if r.success_step is not None else "",
                    "proxy_success": int(r.proxy_success),
                    "variant": r.variant or "",
                    **{f"stage_{k}": round(v, 4) for k, v in r.stage_peaks.items()},
                }
            )

    if rows:
        _summary(rows)
    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        fields = sorted({k for row in rows for k in row})
        head = [
            "scene", "policy", "episode", "score", "peak_score", "final_score",
            "cleanliness", "success",
        ]
        fields = head + [f for f in fields if f not in head]
        with out.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {out} ({len(rows)} rows)")
    return 0


def _summary(rows: list[dict]) -> None:
    print("\n=== summary by policy")
    policies = sorted({r["policy"] for r in rows})
    print(f"  {'policy':12} {'n':>4} {'mean score':>11} {'success':>9}")
    for p in policies:
        sub = [r for r in rows if r["policy"] == p]
        mean = float(np.mean([r["score"] for r in sub]))
        succ = sum(r["success"] for r in sub)
        print(f"  {p:12} {len(sub):4d} {mean:11.3f} {succ:5d}/{len(sub):<3d}")


def cmd_check(args: argparse.Namespace) -> int:
    """State-only sanity gate (SPEC 5) across every scored scene."""
    problems: list[str] = []
    for scene in _scenes(args.scene):
        try:
            results = score_scene(scene)
            task = load_task(scene)
        except Exception as exc:  # noqa: BLE001 - report and continue
            problems.append(f"{scene}: FAILED to score ({exc})")
            continue
        scores = np.array([r.trajectory_score for r in results])
        spread = float(scores.max() - scores.min())
        if spread < 1e-6:
            problems.append(f"{scene}: degenerate — all {len(scores)} episodes score {scores[0]:.3f}")
        terminal = getattr(task, "terminal", None) or task.variants[0].terminal
        for r in results:
            # The soft channel must not score an *easier* goal than the strict one. If it
            # reports the goal fully achieved, the strict channel has to agree, or the score
            # is calling a task complete that the success flag rejects. This is what a
            # residual bottoming out before its strict predicate saturates looks like: on
            # droid4 a soft goal that vanished at the table midline instead of 3 cm past it
            # peaked at 1.000 against a strict terminal peak of 0.41.
            #
            # Stated on peaks, not pointwise: the soft curves are smoothed, so at a
            # transition they legitimately lag the strict ones by a few frames.
            if r.soft:
                soft_peak = float(np.max(r.soft[terminal]))
                strict_peak = float(np.max(r.raw[terminal]))
                if soft_peak >= 0.95 and strict_peak < 0.9:
                    problems.append(
                        f"{scene}/{r.policy}/{r.episode}: soft {terminal!r} peaks at "
                        f"{soft_peak:.3f} (goal complete) but strict {terminal!r} only "
                        f"reaches {strict_peak:.3f} — the soft residual vanishes before the "
                        "strict predicate saturates"
                    )
            moved = max(r.diagnostics["target_max_displacement_m"].values())
            if moved < 0.005 and r.trajectory_score > 0.35:
                problems.append(
                    f"{scene}/{r.policy}/{r.episode}: scores {r.trajectory_score:.3f} but no "
                    f"target moved ({moved:.4f}m)"
                )
            # A goal stage that is already satisfied while its prerequisites are still
            # unmet is measuring something ambient rather than the policy's doing, and is
            # a standing invitation to reward hacking. This is the shape of the droid1142
            # pour bug: `tilted` was true for 1502/2000 steps because the cup had been
            # knocked over, so the conjunction fired for entirely the wrong reason.
            for stage in stages_of(task):
                if stage.weight < 0.2 or not stage.requires:
                    continue
                raw, gate = r.raw[stage.name], r.gates[stage.name]
                free = float(((raw >= 0.9) & (gate < 0.1)).mean())
                if free > 0.25:
                    problems.append(
                        f"{scene}/{r.policy}/{r.episode}: goal stage {stage.name!r} is >=0.9 "
                        f"for {free:.0%} of the episode while its prerequisites are unmet — "
                        "it is satisfied for free"
                    )
        print(f"  {scene:10} n={len(results):2d} spread={spread:.3f} "
              f"max={scores.max():.3f} mean={scores.mean():.3f} "
              f"success={sum(r.success for r in results)}")
    if problems:
        print("\n!! problems")
        for p in problems:
            print("   " + p)
        return 1
    print("\nall checks passed")
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    from .review import review_scene

    for scene in _scenes(args.scene):
        out = review_scene(scene, out_dir=Path(args.out) if args.out else None,
                           episodes=args.episodes)
        print(f"{scene}: {out}")
    return 0


def cmd_video(args: argparse.Namespace) -> int:
    from .movie import render_scene

    for scene in _scenes(args.scene):
        print(f"{scene}:")
        render_scene(
            scene,
            out_dir=Path(args.out) if args.out else None,
            episodes=None if args.all else args.episodes,
            stride=args.stride,
            fps=args.fps,
            runs=args.runs.split(",") if args.runs else None,
        )
    return 0


def cmd_viz(args: argparse.Namespace) -> int:
    """Write the success-condition figures as standalone PNGs, for iterating on them."""
    import base64

    from .visualize import figure_suffix, scene_figures

    out_root = Path(args.out) if args.out else (OUT_DIR / "viz")
    for scene in _scenes(args.scene):
        try:
            figures = scene_figures(scene, episodes=args.episodes)
        except TaskNotFound as exc:
            print(f"  !! {scene}: {exc}", file=sys.stderr)
            continue
        out_dir = out_root / scene
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, b64 in figures.items():
            path = out_dir / f"{name}{figure_suffix(name)}"
            path.write_bytes(base64.b64decode(b64))
            print(f"  wrote {path}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from .report import build_report

    scenes = _scenes(args.scene)
    out = build_report(scenes, out_dir=Path(args.out) if args.out else OUT_DIR)
    print(f"wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m robotarena360.scoring", description=__doc__)
    parser.add_argument("--root", help="rollout root (default: RA360_ROLLOUT_ROOT)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("score", help="score episodes and print a table")
    p.add_argument("scene", help="scene id, comma-separated list, or 'all'")
    p.add_argument("--csv", help="also write a per-episode CSV here")
    p.add_argument("-v", "--verbose", action="store_true", help="show per-stage peaks")
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("check", help="state-only sanity gate")
    p.add_argument("scene", nargs="?", default="all")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("review", help="extract annotated frame sheets for visual review")
    p.add_argument("scene")
    p.add_argument("--out", help="directory for the sheets")
    p.add_argument("--episodes", type=int, default=3, help="probe episodes (best/median/worst)")
    p.set_defaults(func=cmd_review)

    p = sub.add_parser("video", help="debug video: rollout beside score, stage and term curves")
    p.add_argument("scene", help="scene id, comma-separated list, or 'all'")
    p.add_argument("--out", help="output directory")
    p.add_argument("--episodes", type=int, default=3, help="probe episodes (worst/median/best)")
    p.add_argument("--all", action="store_true", help="every episode, not just the probes")
    p.add_argument("--runs", help="explicit run ids, comma-separated, instead of the probes")
    p.add_argument("--stride", type=int, default=2, help="keep every Nth frame (2 = ~2x faster)")
    p.add_argument("--fps", type=int, default=25)
    p.set_defaults(func=cmd_video)

    p = sub.add_parser("viz", help="success-condition figures as standalone PNGs")
    p.add_argument("scene", help="scene id, comma-separated list, or 'all'")
    p.add_argument("--out", help="output directory")
    p.add_argument("--episodes", type=int, default=2,
                   help="probe episodes to draw overlays for (best first)")
    p.set_defaults(func=cmd_viz)

    p = sub.add_parser("report", help="curves, leaderboard and HTML gallery")
    p.add_argument("scene", nargs="?", default="all")
    p.add_argument("--out", help="output directory")
    p.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    if args.root:
        from . import paths as _paths
        _paths.ROLLOUT_ROOT = Path(args.root)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
