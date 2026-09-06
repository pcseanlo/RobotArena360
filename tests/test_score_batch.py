"""Run-level aggregation (episodes -> summary / leaderboard) on synthetic rows."""

from __future__ import annotations

import json

from robotarena360.scoring import batch


def _row(scene, ep, score, success, policy="gr00t"):
    return {
        "setup": f"{policy}/test", "policy": policy, "config": "test", "scene": scene,
        "run": "20260905_000000", "ep": f"ep{ep:02d}", "instruction": f"do {scene}",
        "score": score, "peak_score": score, "final_score": score, "cleanliness": 1.0,
        "success": int(success), "success_step": 10 if success else "", "proxy_success": 0,
        "variant": "", "stage_peaks": "approach=1.000", "npz": f"{scene}/x_sim_stats.npz",
    }


def _rows():
    rows = []
    for ep, (sc, su) in enumerate([(1.0, 1), (1.0, 1), (0.2, 0), (0.4, 0)]):
        rows.append(_row("droid2", ep, sc, su))          # 50% success, mean 0.65
    for ep, (sc, su) in enumerate([(0.1, 0), (0.3, 0), (0.2, 0), (0.0, 0)]):
        rows.append(_row("droid7", ep, sc, su))          # 0%, mean 0.15
    rows.append(_row("droid8", 0, 1.0, 1))               # 100% but only one episode
    return rows


def test_summarize_per_scene_and_macro():
    summary = batch.summarize(_rows(), benchmark_scenes=["droid2", "droid7", "droid8", "droid820"],
                              min_episodes=4, bootstrap_samples=100)
    scenes, macro = summary["scenes"], summary["macro"]
    assert list(scenes) == ["droid2", "droid7", "droid8"]           # numeric scene order
    assert scenes["droid2"]["success_rate"] == 0.5 and scenes["droid2"]["mean_score"] == 0.65
    assert scenes["droid7"]["successes"] == 0
    assert macro["n_episodes"] == 9 and macro["n_scenes"] == 3 and macro["n_scenes_expected"] == 4
    assert macro["macro_success_rate"] == 0.5                        # mean(0.5, 0.0, 1.0)
    assert macro["micro_success_rate"] == round(3 / 9, 4)
    assert macro["macro_mean_score"] == round((0.65 + 0.15 + 1.0) / 3, 4)
    assert macro["solved_scenes"] == 2
    assert macro["missing_scenes"] == ["droid820"] and macro["thin_scenes"] == ["droid8"]
    assert macro["provisional"] is True
    lo, hi = macro["macro_success_ci95"]
    assert 0.0 <= lo <= macro["macro_success_rate"] <= hi <= 1.0
    lo, hi = macro["macro_score_ci95"]
    assert 0.0 <= lo <= macro["macro_mean_score"] <= hi <= 1.0


def test_summarize_is_deterministic_and_not_provisional_when_complete():
    rows = [r for r in _rows() if r["scene"] != "droid8"]
    a = batch.summarize(rows, benchmark_scenes=["droid2", "droid7"], min_episodes=4, bootstrap_samples=300)
    b = batch.summarize(rows, benchmark_scenes=["droid2", "droid7"], min_episodes=4, bootstrap_samples=300)
    assert a == b
    assert a["macro"]["provisional"] is False and a["macro"]["missing_scenes"] == []


def test_write_outputs_and_markdown(tmp_path):
    rows = _rows()
    summary = batch.summarize(rows, bootstrap_samples=50)
    paths = batch.write_outputs(tmp_path, rows, summary)
    assert paths["episodes"].read_text().splitlines()[0].split(",") == batch.EPISODE_COLUMNS
    assert json.loads(paths["summary"].read_text())["macro"]["n_episodes"] == 9
    md = paths["leaderboard"].read_text()
    assert "| droid2 | 4 | 2 | 0.50 |" in md and "**macro**" in md


def test_score_run_reuses_sidecars_without_task_specs(tmp_path):
    """A run whose scene has a _score.json sidecar is aggregated without loading any npz."""
    d = tmp_path / "droid999_20260905_000000_gr00t"
    d.mkdir()
    stem = d / "droid999_20260905_000000_franka_ep00_gr00t_success"
    (stem.parent / (stem.name + "_sim_stats.npz")).write_bytes(b"not read")
    (stem.parent / (stem.name + "_score.json")).write_text(json.dumps({
        "score": 1.0, "peak_score": 1.0, "final_score": 1.0, "cleanliness": 0.9,
        "success": True, "success_step": 12, "proxy_success": False, "variant": None,
        "stage_peaks": {"approach": 1.0, "lift": 1.0}, "instruction": "lift it",
    }))
    rows = batch.score_run(tmp_path, setup="gr00t/test")
    assert len(rows) == 1 and rows[0]["success"] == 1 and rows[0]["stage_peaks"] == "approach=1.000;lift=1.000"
    assert rows[0]["scene"] == "droid999" and rows[0]["ep"] == "ep00"
