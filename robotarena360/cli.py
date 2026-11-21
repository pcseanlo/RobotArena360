"""``ra360`` command line: run the benchmark, inspect configs, list scenes."""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shlex
import signal
import subprocess
import sys
import traceback

from robotarena360 import config as ra_config
from robotarena360 import paths as ra_paths
from robotarena360 import probe as ra_probe
from robotarena360.scoring import batch as ra_batch


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--policy", "-p", default=None,
                        help="Policy config name under configs/policies (gr00t, pi05, pi0_fast, "
                             "molmoact2, galaxea, rldx, cosmos3). Overrides policy.name.")
    parser.add_argument("--config", "-c", default=None,
                        help="User YAML merged on top of the defaults (any subset of keys).")
    parser.add_argument("--set", "-s", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE",
                        help="Override one key, e.g. --set physics.arm_gain_profile=pi-kpkd. Repeatable.")
    parser.add_argument("--assets-root", default=None,
                        help=f"Asset release directory (default: ${ra_paths.ASSETS_ROOT_ENV}).")
    parser.add_argument("--base", default=ra_config.DEFAULT_CONFIG, help=argparse.SUPPRESS)


def _load(args: argparse.Namespace) -> dict:
    overrides = list(args.overrides)
    if args.assets_root:
        overrides.append(f"assets.root={args.assets_root}")
    if getattr(args, "scenes", None):
        overrides.append("run.scenes=" + json.dumps(list(args.scenes)))
    if getattr(args, "episodes", None) is not None:
        overrides.append(f"run.episodes={args.episodes}")
    if getattr(args, "max_steps", None) is not None:
        overrides.append(f"run.max_steps={args.max_steps}")
    if getattr(args, "run_name", None):
        overrides.append(f"run.name={args.run_name}")
    if getattr(args, "output_root", None):
        overrides.append(f"run.output_root={args.output_root}")
    if getattr(args, "host", None):
        overrides.append(f"policy.host={args.host}")
    if getattr(args, "port", None) is not None:
        overrides.append(f"policy.port={args.port}")
    return ra_config.load_config(
        policy=args.policy, user_config=args.config, overrides=overrides, base=args.base
    )


def _add_viz_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("visual diagnostics (written under <run_dir>/viz)")
    group.add_argument("--video", metavar="N|all", default=None,
                       help="Debug video per scene (rollout beside score/stage curves): N probe episodes "
                            "(worst/median/best) or 'all'. Needs ffmpeg.")
    group.add_argument("--review", metavar="N", type=int, default=None,
                       help="Contact sheets of probe frames for N episodes per scene. Needs ffmpeg.")
    group.add_argument("--gallery", action="store_true",
                       help="gallery.html with per-episode stage curves plus leaderboard.csv.")
    group.add_argument("--figures", metavar="N", type=int, default=None,
                       help="Success-condition overlay figures for the N best episodes per scene.")
    group.add_argument("--viz", action="store_true",
                       help="Shorthand for --video 3 --gallery.")
    group.add_argument("--viz-out", default=None, help="Output directory (default: <run_dir>/viz).")
    group.add_argument("--stride", type=int, default=2, help="Keep every Nth frame in videos.")
    group.add_argument("--fps", type=int, default=25)


def _render_viz(args: argparse.Namespace, run_dir: str, scenes: list[str] | None) -> None:
    video = args.video
    gallery = args.gallery
    if args.viz:
        video = video or "3"
        gallery = True
    if video is None and args.review is None and not gallery and args.figures is None:
        return
    from robotarena360.scoring import viz as ra_viz

    written = ra_viz.render_run_visuals(
        run_dir, out_dir=args.viz_out, scenes=scenes, video=video, review=args.review,
        gallery=gallery, figures=args.figures, stride=args.stride, fps=args.fps,
    )
    for kind, paths in written.items():
        if paths:
            print(f"[viz] {kind}: {len(paths)} file(s) under {paths[0].parent if kind != 'gallery' else paths[0].parent}")


# ------------------------------------------------------------------ subcommands


def cmd_show_config(args: argparse.Namespace) -> int:
    cfg = _load(args)
    sys.stdout.write(ra_config.dump_yaml(cfg))
    return 0


def cmd_list_scenes(args: argparse.Namespace) -> int:
    root = ra_paths.resolve_assets_root(args.assets_root)
    try:
        mapping = ra_paths.task_mapping(root)
    except FileNotFoundError:
        mapping = {}
    for scene in ra_paths.list_scenes(root):
        sp = ra_paths.ScenePaths(root, scene)
        instruction = mapping.get(scene) or (sp.instruction() if os.path.isfile(sp.lang_txt) else "")
        missing = sp.missing()
        status = "ok" if not missing else f"MISSING {len(missing)}: {', '.join(missing[:3])}"
        from robotarena360.scoring import has_task
        spec = "spec" if has_task(scene) else "no-spec"
        print(f"{scene:10s} {status:10s} {spec:8s} {instruction}")
    return 0


def run_evaluator(argv: list[str]) -> int:
    """Run ``evaluator.main(argv)`` for one scene in a fresh Python process and return its exit code.

    One process per scene, as the upstream shell loop runs it: gs-nyx keeps process-global renderer
    state that Genesis' teardown does not release, so a second scene in the same process starts on a
    half-destroyed Nyx ("Singleton already initialized") and a later one can segfault.
    """
    code = "import sys; from robotarena360.evaluator import main; main(sys.argv[1:])"
    return subprocess.call([sys.executable, "-c", code, *argv])


def _describe_exit(code: int) -> str:
    if code < 0:
        try:
            return f"was killed by {signal.Signals(-code).name}"
        except ValueError:
            return f"was killed by signal {-code}"
    return f"exited with {code}"


def cmd_run(args: argparse.Namespace) -> int:
    cfg = _load(args)
    assets_root = ra_paths.resolve_assets_root(ra_config.get_path(cfg, "assets.root"))
    scenes = list(ra_config.get_path(cfg, "run.scenes") or [])
    if not scenes:
        print("No scenes selected (run.scenes / run.scenes_file / --scenes).", file=sys.stderr)
        return 2
    policy = ra_config.get_path(cfg, "policy.name")
    host = str(ra_config.get_path(cfg, "policy.host", "127.0.0.1"))
    port = ra_config.get_path(cfg, "policy.port")
    if port is None:
        print(f"policy.port is not set for policy {policy}.", file=sys.stderr)
        return 2
    splat_name = str(ra_config.get_path(cfg, "assets.splat_ply_name", "gaussian_trimmed.ply"))

    # Validate assets before touching the simulator.
    problems = {}
    for scene in scenes:
        missing = ra_paths.ScenePaths(assets_root, scene).missing(splat_name)
        if missing:
            problems[scene] = missing
    if problems:
        for scene, missing in problems.items():
            print(f"[assets] {scene}: missing {missing}", file=sys.stderr)
        print("Run scripts/download_assets.sh to fetch the assets.", file=sys.stderr)
        return 2

    rec_dir = ra_config.run_output_dir(cfg)
    per_scene_argv = {scene: ra_config.build_argv(cfg, scene, rec_dir, assets_root) for scene in scenes}

    print(f"[ra360] policy={policy} server={host}:{port} scenes={len(scenes)} "
          f"episodes={ra_config.get_path(cfg, 'run.episodes')} max_steps={ra_config.get_path(cfg, 'run.max_steps')}")
    print(f"[ra360] output={rec_dir}")

    if args.dry_run:
        print("--- merged config ---")
        sys.stdout.write(ra_config.dump_yaml(cfg))
        print("--- evaluator argv per scene ---")
        for scene in scenes:
            print(f"[{scene}]")
            print("  " + shlex.join(per_scene_argv[scene]))
        return 0

    os.makedirs(rec_dir, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(rec_dir, f"merged_config_{stamp}.yaml"), "w", encoding="utf-8") as handle:
        handle.write(ra_config.dump_yaml(cfg))
    with open(os.path.join(rec_dir, f"argv_{stamp}.txt"), "w", encoding="utf-8") as handle:
        for scene in scenes:
            handle.write(f"# {scene}\n{shlex.join(per_scene_argv[scene])}\n\n")

    if not args.skip_probe:
        timeout_s = float(ra_config.get_path(cfg, "policy.ready_timeout_s", 0) or 0)
        print(f"[ra360] probing {policy} server at {host}:{port} (timeout {timeout_s:.0f}s)...")
        if not ra_probe.wait_until_ready(policy, host, int(port), timeout_s):
            print(f"ERROR: no {policy} policy server is listening on {host}:{port}.\n"
                  f"Start it first (see docs/POLICY_SERVERS.md) or pass --set policy.host=<node>.",
                  file=sys.stderr)
            return 1
        print("[ra360] policy server is up")

    benchmark_scenes = list(ra_config.get_path(cfg, "run.scenes") or [])
    min_episodes = int(ra_config.get_path(cfg, "scoring.min_episodes", 4) or 0)

    def aggregate(final: bool) -> None:
        try:
            rows = ra_batch.score_run(rec_dir, assets_root=assets_root)
            summary = ra_batch.summarize(rows, benchmark_scenes=benchmark_scenes, min_episodes=min_episodes)
            paths = ra_batch.write_outputs(rec_dir, rows, summary)
            if final:
                print("\n" + ra_batch.leaderboard_markdown(summary))
                print(f"[ra360] wrote {paths['episodes']}, {paths['summary']}, {paths['leaderboard']}")
            else:
                macro = summary["macro"]
                print(f"[ra360] running leaderboard: {macro['n_episodes']} episodes, "
                      f"macro SR {macro['macro_success_rate']} (scenes {macro['n_scenes']}/{macro['n_scenes_expected']})")
        except Exception:
            traceback.print_exc()
            print("[ra360] WARNING: aggregation failed; rollouts are intact, rerun `ra360 score`.", file=sys.stderr)

    failed: list[str] = []
    for index, scene in enumerate(scenes, 1):
        print(f"\n===== [{index}/{len(scenes)}] {scene} =====")
        print("[ra360] " + shlex.join(["ra360-evaluator", *per_scene_argv[scene]]), flush=True)
        code = run_evaluator(per_scene_argv[scene])
        if code != 0:
            failed.append(scene)
            print(f"ERROR: evaluator {_describe_exit(code)} for scene {scene}; continuing.", file=sys.stderr)
            if args.fail_fast:
                break
        if not args.no_score and index < len(scenes):
            aggregate(final=False)

    if not args.no_score:
        aggregate(final=True)
        try:
            _render_viz(args, rec_dir, scenes)
        except Exception:
            traceback.print_exc()
            print("[ra360] WARNING: visual diagnostics failed; rerun `ra360 score ... --viz`.", file=sys.stderr)
    if failed:
        print(f"\n{len(failed)} scene(s) failed: {' '.join(failed)}", file=sys.stderr)
        return 1
    print(f"\nAll {len(scenes)} scene(s) finished. Recordings: {rec_dir}")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    run_dir = os.path.abspath(args.run_dir)
    if not os.path.isdir(run_dir):
        print(f"ra360 score: not a directory: {run_dir}", file=sys.stderr)
        return 2
    assets_root = ra_paths.resolve_assets_root(args.assets_root)
    benchmark_scenes: list[str] = []
    if args.scenes_file:
        benchmark_scenes = list(ra_config.load_yaml(ra_config._config_file(args.scenes_file, "scenes")).get("scenes", []))
    rows = ra_batch.score_run(run_dir, assets_root=assets_root, rescore=args.rescore, setup=args.setup)
    if not rows:
        print("ra360 score: no scored episodes found (no *_sim_stats.npz, or no task specs).", file=sys.stderr)
        return 1
    summary = ra_batch.summarize(rows, benchmark_scenes=benchmark_scenes or None, min_episodes=args.min_episodes)
    paths = ra_batch.write_outputs(run_dir, rows, summary)
    print(ra_batch.leaderboard_markdown(summary))
    print(f"[ra360] wrote {paths['episodes']}, {paths['summary']}, {paths['leaderboard']}")
    _render_viz(args, run_dir, args.scenes)
    return 0


# ------------------------------------------------------------------ entry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ra360", description="RobotArena360 benchmark runner.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Evaluate a policy on the benchmark scenes.")
    _add_config_args(run)
    run.add_argument("--scenes", nargs="+", default=None, help="Subset of scenes (default: config list).")
    run.add_argument("--episodes", type=int, default=None)
    run.add_argument("--max-steps", type=int, default=None)
    run.add_argument("--run-name", default=None, help="Overrides run.name (output sub-directory).")
    run.add_argument("--output-root", default=None, help="Overrides run.output_root.")
    run.add_argument("--host", default=None, help="Policy server host (overrides policy.host).")
    run.add_argument("--port", type=int, default=None, help="Policy server port (overrides policy.port).")
    run.add_argument("--dry-run", action="store_true", help="Print merged config and argv; do not run.")
    run.add_argument("--skip-probe", action="store_true", help="Do not wait for the policy server.")
    run.add_argument("--fail-fast", action="store_true", help="Stop at the first failing scene.")
    run.add_argument("--no-score", action="store_true",
                     help="Skip the per-run aggregation (episodes.csv / summary.json / leaderboard.md).")
    _add_viz_args(run)
    run.set_defaults(func=cmd_run)

    score = sub.add_parser("score", help="Score a run directory and write its leaderboard.")
    score.add_argument("run_dir", help="results/<run.name>/<policy> (or any folder of rollouts).")
    score.add_argument("--assets-root", default=None)
    score.add_argument("--scenes", nargs="+", default=None, help="Restrict visual diagnostics to these scenes.")
    score.add_argument("--rescore", action="store_true",
                       help="Ignore existing *_score.json sidecars and re-run the task specs on the npz files.")
    score.add_argument("--scenes-file", default="droid_benchmark",
                       help="Scene list defining the benchmark coverage (configs/scenes/<name>.yaml); '' for none.")
    score.add_argument("--min-episodes", type=int, default=4,
                       help="Scenes with fewer episodes mark the summary as provisional.")
    score.add_argument("--setup", default=None, help="Label for the 'setup' column (default: <policy>/<run.name>).")
    _add_viz_args(score)
    score.set_defaults(func=cmd_score)

    show = sub.add_parser("show-config", help="Print the merged configuration.")
    _add_config_args(show)
    show.set_defaults(func=cmd_show_config)

    ls = sub.add_parser("list-scenes", help="List scenes in the assets root with their instructions.")
    ls.add_argument("--assets-root", default=None)
    ls.set_defaults(func=cmd_list_scenes)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (ra_config.ConfigError, FileNotFoundError) as exc:
        print(f"ra360: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
