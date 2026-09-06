"""The vendored scoring stack must reproduce the lab's v2 rubric results.

Golden values come from ``manip-eureka-droid/v2/out/newgripper20260818/episodes_v3_full.csv``
(scored by the original evalkit on run generic-home-1200-new-gripper-20260818). Six
episodes across three scenes and two policies, including three successes, are re-scored
here through :func:`robotarena360.scoring.score_episode` with scene metadata read from the
asset release layout. Skipped when the reference rollouts are not on this machine.
"""

from __future__ import annotations

import glob
import os

import pytest

REFERENCE_RUN = (
    "/home/pangchil/user_data/scene_gaussian_alignment/eval_improved_nyx_videos/"
    "generic-home-1200-new-gripper-20260818"
)
ASSETS = os.environ.get("ROBOTARENA360_ASSETS", "/home/pangchil/group_data/RobotArena360_assets")

# (episode folder, ep token, score, success, success_step) from episodes_v3_full.csv
GOLDEN = [
    ("gr00t-stock/gr00t/droid820_20260820_180741_gr00t_default", "ep00", 0.4157, 0, None),
    ("pi05-stock/pi05/droid820_20260819_005136_pi_official_droid_jointpos", "ep00", 0.0818, 0, None),
    ("gr00t-stock/gr00t/droid7_20260821_144547_gr00t_default", "ep00", 1.0, 1, 1171),
    ("pi05-stock/pi05/droid7_20260818_215218_pi_official_droid_jointpos", "ep00", 0.0798, 0, None),
    ("gr00t-stock/gr00t/droid2_20260820_142105_gr00t_default", "ep00", 1.0, 1, 1829),
    ("pi05-stock/pi05/droid2_20260821_081854_pi_official_droid_jointpos", "ep02", 1.0, 1, 553),
]

pytestmark = pytest.mark.skipif(
    not (os.path.isdir(REFERENCE_RUN) and os.path.isdir(ASSETS)),
    reason="reference rollouts / assets not available on this machine",
)


@pytest.fixture(autouse=True)
def _assets_env(monkeypatch):
    monkeypatch.setenv("ROBOTARENA360_ASSETS", ASSETS)


@pytest.mark.parametrize("folder,ep,score,success,success_step", GOLDEN)
def test_vendored_rubric_matches_reference(folder, ep, score, success, success_step):
    from robotarena360 import scoring

    candidates = [p for p in sorted(glob.glob(f"{REFERENCE_RUN}/{folder}/*_sim_stats.npz")) if f"_{ep}_" in p]
    assert candidates, f"missing reference npz for {folder} {ep}"
    result = scoring.score_episode(candidates[0])
    assert round(result.trajectory_score, 4) == pytest.approx(score, abs=1e-4)
    assert int(result.success) == success
    assert result.success_step == success_step
    assert result.policy in {"gr00t", "pi"}  # legacy folder suffixes still parse


def test_batch_reproduces_reference_macro_numbers():
    """Whole gr00t-stock cell: macro / micro success rate and mean score of the old leaderboard."""
    import json

    from robotarena360.scoring import batch

    lead_path = "/home/pangchil/user_data/manip-eureka-droid/v2/out/newgripper20260818/artifact_data.json"
    if not os.path.isfile(lead_path):
        pytest.skip("reference artifact_data.json not available")
    lead = next(r for r in json.load(open(lead_path))["lead"] if r["setup"] == "gr00t-stock")

    rows = batch.score_run(f"{REFERENCE_RUN}/gr00t-stock/gr00t", rescore=True, setup="gr00t-stock")
    summary = batch.summarize(rows, bootstrap_samples=200)
    macro = summary["macro"]
    assert macro["n_episodes"] == lead["n"]
    assert macro["n_scenes"] == lead["scenes"]
    assert macro["macro_success_rate"] == pytest.approx(lead["macro_sr"], abs=1e-4)
    assert macro["micro_success_rate"] == pytest.approx(lead["micro_sr"], abs=1e-4)
    assert macro["macro_mean_score"] == pytest.approx(lead["macro_score"], abs=1e-4)
    assert macro["solved_scenes"] == lead["solved"]


def test_visual_diagnostics_render_for_a_scene(tmp_path):
    """--video/--review/--gallery/--figures on a three-episode copy of droid7."""
    import shutil

    from robotarena360.scoring import viz

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not available")
    src = f"{REFERENCE_RUN}/gr00t-stock/gr00t"
    episodes = sorted(glob.glob(f"{src}/droid7_*"))[:2]
    run_dir = tmp_path / "gr00t"
    for folder in episodes:
        shutil.copytree(folder, run_dir / os.path.basename(folder))
    written = viz.render_run_visuals(run_dir, video=1, review=1, gallery=True, figures=1, stride=16)
    assert len(written["video"]) == 1 and written["video"][0].stat().st_size > 0
    assert len(written["review"]) == 1
    assert (run_dir / "viz" / "gallery.html").exists() and (run_dir / "viz" / "leaderboard.csv").exists()
    assert {p.name for p in written["figures"]} >= {"map.png", "sweep.png"}
