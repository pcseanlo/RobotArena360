"""Score a benchmark run directory and aggregate it into a leaderboard.

A run directory is what ``ra360 run`` writes: ``<output_root>/<run.name>/<policy>/`` with
one ``<scene>_<ts>_<model>[_<profile>]/`` folder per rollout and the per-episode
``*_sim_stats.npz`` (+ ``*_score.json`` when the evaluator scored in-process).

Outputs, written next to the rollouts:

* ``episodes.csv``   one row per episode (same columns as the lab's ``score_batch.py``)
* ``summary.json``   per-scene and macro success rate / score with cluster-bootstrap CIs
* ``leaderboard.md`` the same table for humans
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

from . import score_episode, result_record
from .loader import Episode, EpisodeId, find_episodes, parse_episode_path
from .registry import TaskNotFound, load_task
from .scene import SceneMetaError

EPISODE_COLUMNS = [
    "setup", "policy", "config", "scene", "run", "ep", "instruction",
    "score", "peak_score", "final_score", "cleanliness",
    "success", "success_step", "proxy_success", "variant", "stage_peaks", "npz",
]

BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 0


def _instruction(task) -> str:
    return getattr(task, "instruction", None) or task.variants[0].instruction


def _score_json_path(npz: Path) -> Path:
    return npz.with_name(npz.name.replace("_sim_stats.npz", "_score.json"))


def _row_from_record(rec: dict, ident: EpisodeId, setup: str, npz_rel: str) -> dict:
    policy, _, config = setup.partition("/")
    return {
        "setup": setup,
        "policy": ident.policy,
        "config": config or "",
        "scene": ident.scene,
        "run": ident.run,
        "ep": ident.episode,
        "instruction": rec.get("instruction") or "",
        "score": round(float(rec["score"]), 4),
        "peak_score": round(float(rec["peak_score"]), 4),
        "final_score": round(float(rec["final_score"]), 4),
        "cleanliness": round(float(rec["cleanliness"]), 4),
        "success": int(bool(rec["success"])),
        "success_step": rec["success_step"] if rec.get("success_step") is not None else "",
        "proxy_success": int(bool(rec.get("proxy_success", False))),
        "variant": rec.get("variant") or "",
        "stage_peaks": ";".join(f"{k}={float(v):.3f}" for k, v in rec["stage_peaks"].items()),
        "npz": npz_rel,
    }


def score_run(
    run_dir: str | os.PathLike,
    *,
    assets_root: str | None = None,
    rescore: bool = False,
    setup: str | None = None,
    log=sys.stderr,
) -> list[dict]:
    """Rows for every ``*_sim_stats.npz`` under ``run_dir``.

    Existing ``*_score.json`` sidecars are reused unless ``rescore`` is set; episodes whose
    scene has no task spec are skipped with a note.
    """
    run_dir = Path(run_dir)
    if setup is None:
        # <output_root>/<run.name>/<policy> -> "<policy>/<run.name>"
        setup = f"{run_dir.name}/{run_dir.parent.name}" if run_dir.parent.name else run_dir.name
    rows: list[dict] = []
    skipped: dict[str, int] = {}
    for npz in find_episodes(root=run_dir):
        ident = parse_episode_path(npz)
        npz_rel = str(npz.relative_to(run_dir))
        sidecar = _score_json_path(npz)
        rec: dict | None = None
        if not rescore and sidecar.exists():
            try:
                rec = json.loads(sidecar.read_text())
            except (OSError, ValueError):
                rec = None
        if rec is None:
            try:
                result = score_episode(Episode.from_npz(npz), assets_root=assets_root)
                rec = result_record(result, instruction=_instruction(load_task(ident.scene)))
            except TaskNotFound:
                skipped[ident.scene] = skipped.get(ident.scene, 0) + 1
                continue
            except SceneMetaError as exc:
                print(f"!! {npz_rel}: {exc}", file=log)
                continue
            except Exception:  # noqa: BLE001 - report and continue with the rest of the run
                print(f"!! {npz_rel}: scoring failed", file=log)
                traceback.print_exc(file=log)
                continue
        rows.append(_row_from_record(rec, ident, setup, npz_rel))
    for scene, n in sorted(skipped.items()):
        print(f"[score] {scene}: no task spec, {n} episode(s) left unscored", file=log)
    return rows


# --------------------------------------------------------------------------- aggregation


def _cluster_bootstrap(per_scene: dict[str, np.ndarray], samples: int, seed: int) -> tuple[float, float]:
    """95% cluster bootstrap of the macro mean: resample scenes, then episodes within scene."""
    keys = list(per_scene)
    if not keys:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    out = np.empty(samples)
    for b in range(samples):
        pick = rng.choice(len(keys), len(keys), replace=True)
        means = []
        for i in pick:
            values = per_scene[keys[i]]
            means.append(values[rng.integers(0, len(values), len(values))].mean())
        out[b] = float(np.mean(means))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def summarize(
    rows: list[dict],
    *,
    benchmark_scenes: list[str] | None = None,
    min_episodes: int = 4,
    bootstrap_samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Per-scene and macro statistics for one run (one policy)."""
    by_scene: dict[str, list[dict]] = {}
    for row in rows:
        by_scene.setdefault(row["scene"], []).append(row)

    def scene_key(name: str) -> tuple[str, int]:
        digits = "".join(ch for ch in name if ch.isdigit())
        return (name.rstrip("0123456789"), int(digits) if digits else -1)

    scenes = {}
    for scene in sorted(by_scene, key=scene_key):
        sub = by_scene[scene]
        scores = np.array([r["score"] for r in sub], dtype=float)
        succ = np.array([r["success"] for r in sub], dtype=float)
        scenes[scene] = {
            "n": int(len(sub)),
            "instruction": sub[0]["instruction"],
            "success_rate": round(float(succ.mean()), 4),
            "successes": int(succ.sum()),
            "mean_score": round(float(scores.mean()), 4),
            "median_score": round(float(np.median(scores)), 4),
            "score_std": round(float(scores.std(ddof=0)), 4),
            "max_score": round(float(scores.max()), 4),
            "mean_cleanliness": round(float(np.mean([r["cleanliness"] for r in sub])), 4),
            "proxy_success": bool(any(r["proxy_success"] for r in sub)),
        }

    expected = list(benchmark_scenes) if benchmark_scenes else list(scenes)
    missing = [s for s in expected if s not in scenes]
    thin = [s for s in expected if s in scenes and scenes[s]["n"] < min_episodes]
    covered = [s for s in expected if s in scenes]

    sr_by_scene = {s: np.array([r["success"] for r in by_scene[s]], dtype=float) for s in covered}
    sc_by_scene = {s: np.array([r["score"] for r in by_scene[s]], dtype=float) for s in covered}
    sr_lo, sr_hi = _cluster_bootstrap(sr_by_scene, bootstrap_samples, seed)
    sc_lo, sc_hi = _cluster_bootstrap(sc_by_scene, bootstrap_samples, seed + 1)
    all_rows = [r for s in covered for r in by_scene[s]]

    macro = {
        "n_episodes": int(len(all_rows)),
        "n_scenes": int(len(covered)),
        "n_scenes_expected": int(len(expected)),
        "macro_success_rate": round(float(np.mean([scenes[s]["success_rate"] for s in covered])), 4) if covered else None,
        "macro_success_ci95": [round(sr_lo, 4), round(sr_hi, 4)] if covered else None,
        "micro_success_rate": round(float(np.mean([r["success"] for r in all_rows])), 4) if all_rows else None,
        "macro_mean_score": round(float(np.mean([scenes[s]["mean_score"] for s in covered])), 4) if covered else None,
        "macro_score_ci95": [round(sc_lo, 4), round(sc_hi, 4)] if covered else None,
        "solved_scenes": int(sum(1 for s in covered if scenes[s]["successes"] > 0)),
        "provisional": bool(missing or thin),
        "missing_scenes": missing,
        "thin_scenes": thin,
        "min_episodes": int(min_episodes),
    }
    setup = rows[0]["setup"] if rows else None
    policy = rows[0]["policy"] if rows else None
    return {"setup": setup, "policy": policy, "macro": macro, "scenes": scenes}


def leaderboard_markdown(summary: dict) -> str:
    macro = summary["macro"]
    lines = [
        f"# {summary.get('setup') or 'run'}",
        "",
        f"policy: `{summary.get('policy')}`  episodes: {macro['n_episodes']}  "
        f"scenes: {macro['n_scenes']}/{macro['n_scenes_expected']}"
        + ("  **provisional**" if macro["provisional"] else ""),
        "",
        "| scene | n | success | rate | mean score | median | max | instruction |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for scene, s in summary["scenes"].items():
        lines.append(
            f"| {scene} | {s['n']} | {s['successes']} | {s['success_rate']:.2f} | "
            f"{s['mean_score']:.3f} | {s['median_score']:.3f} | {s['max_score']:.3f} | {s['instruction']} |"
        )
    if macro["macro_success_rate"] is not None:
        lo, hi = macro["macro_success_ci95"]
        slo, shi = macro["macro_score_ci95"]
        lines.append(
            f"| **macro** | {macro['n_episodes']} | {macro['solved_scenes']} solved | "
            f"**{macro['macro_success_rate']:.3f}** [{lo:.3f}, {hi:.3f}] | "
            f"**{macro['macro_mean_score']:.3f}** [{slo:.3f}, {shi:.3f}] | | | micro SR {macro['micro_success_rate']:.3f} |"
        )
    if macro["missing_scenes"]:
        lines += ["", f"missing scenes: {', '.join(macro['missing_scenes'])}"]
    if macro["thin_scenes"]:
        lines += ["", f"fewer than {macro['min_episodes']} episodes: {', '.join(macro['thin_scenes'])}"]
    return "\n".join(lines) + "\n"


def write_outputs(run_dir: str | os.PathLike, rows: list[dict], summary: dict) -> dict[str, Path]:
    import csv

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "episodes.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=EPISODE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    json_path = run_dir / "summary.json"
    json_path.write_text(json.dumps(summary, indent=2))
    md_path = run_dir / "leaderboard.md"
    md_path.write_text(leaderboard_markdown(summary))
    return {"episodes": csv_path, "summary": json_path, "leaderboard": md_path}
