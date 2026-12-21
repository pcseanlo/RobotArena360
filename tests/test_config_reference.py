"""The default configuration must reproduce the reference run's evaluator command line.

Golden: the effective argv of run
``eval_improved_nyx_videos/generic-home-1200-new-gripper-20260818/gr00t-stock`` for
scene droid2, reconstructed from the frozen launcher chain
(submit_generic_home_1200_gain_comparison.sh -> run_improved_nyx_policy.sh ->
evaluate_all_nyxsplat.sh -> evaluate_with_nyxsplat.sh) with argparse last-wins applied to
the flags those scripts emitted more than once. See docs/REFERENCE_RUN.md.

Only the asset-path flags and the object settle are allowed to differ: the release layout replaces
``--scene_data_dir/--result/--scene_scale/--operation_surface_json/
--operation_surface_render_receiver_json`` with ``--scene-root`` (the evaluator derives the
same files from it) and adds ``--sysid-profile-json``. Flags the evaluator no longer has are
listed in ``RETIRED_FLAGS`` with the reason. The release ships the GPT6 layout-refiner poses, so it
also adds the reset-time object settle that layout was validated with (``GPT6_LAYOUT_FLAGS``).
"""

from __future__ import annotations

import os
import shlex

import pytest

from robotarena360 import config as ra_config

ASSETS = "/tmp/ra360_assets_for_test"
REC_DIR = "/tmp/ra360_rec_for_test"

REFERENCE_GR00T_STOCK_DROID2 = shlex.split(
    """
    --scene_data_dir /home/pangchil/user_data/scene_generation/data --rec --scene_name droid2
    --scene_type DROID
    --result /x/optimization_results/droid2/aligned_pose_refined.npy
    --scene_scale /x/optimization_results/droid2/aligned_pose_scene_scale_refined.npy
    --z_plane_offset 0.01
    --init-collision-clearance 0.005 --object-support-clearance 0.0005
    --init-collision-footprint-margin 0.015 --init-collision-surface-normal-z 0.75
    --operation-surface-collision-thickness 0.03 --operation-surface-contact-profile default
    --sim-timing-profile stable-1ms
    --object-collision-profile detailed --object-contact-profile default
    --object-collision-legacy-face-num 1000 --object-collision-decompose-error-threshold 0.05
    --object-collision-coacd-threshold 0.03 --object-mass-floor 0.03
    --gripper-collision-profile high-fidelity-eef --noslip-iterations 5
    --collision-crop-mode always --collision-crop-radius 1.10
    --collision-crop-z-min -0.15 --collision-crop-z-max 1.45 --collision-crop-sides 24
    --nyx-operation-surface-brightness 1.0 --nyx-operation-surface-z-offset 0.002
    --operation_surface_json /x/optimization_results/droid2/operation_surface_plane_fit.json
    --nyx-env-brightness 0.60 --nyx-spp 64 --nyx-key-light-type point --nyx-area-shape disc
    --nyx-point-intensity 24 --nyx-point-z-offset 4.75
    --nyx-shadow-temporal-history-main 0.25 --nyx-shadow-temporal-history-wrist 0.20
    --nyx-shadow-temporal-mode plane-reproject --nyx-foreground-matte coverage --nyx-matte-scale 2
    --nyx-tone-mapper Neutral --nyx-texture-brightness 1.20 --nyx-texture-saturation 1.00
    --nyx-texture-gamma 2.00 --nyx-robot-bright-material-scale 0.68
    --nyx-robot-bright-material-gamma 1.25 --nyx-robot-dark-material-scale 0.65
    --nyx-robot-dark-material-gamma 1.10 --nyx-robot-specular-scale 0.35
    --nyx-robot-shininess-scale 0.45 --nyx-raster-ambient-scale 0.55
    --nyx-raster-directional-scale 0.55 --nyx-denoise --nyx-robot-material-correction
    --nyx-point-shadow
    --rec-gripper-plot --model gr00t --sim-stats
    --splat_backend nyx --splat-ply-name gaussian_trimmed.ply
    --port 5556 --episodes 4 --object-material-mode auto
    --nyx-shadow-mode native-catcher --nyx-shadow-composite-strength 1.2
    --wrist-camera-profile cloak-droid-mean
    --arm-gain-profile stock --arm-action-delay-steps 2
    --max_steps 1200 --render-cadence action
    --weld-gripper-threshold 0.5
    --gr00t-gripper-mode stabilized-chunk --gr00t-gripper-open-threshold 0.5
    --gr00t-gripper-close-threshold 0.5 --gr00t-gripper-hold-steps 0
    --pi-droid-temporal-ensemble-steps 0 --use-weld
    --rec_dir /x/eval_improved_nyx_videos/generic-home-1200-new-gripper-20260818/gr00t-stock/gr00t
    --operation_surface_render_receiver_json /x/optimization_results/droid2/operation_surface_shadow_v2.json
    --operation-surface-physics-mode polygon
    """
)

# Legacy path flags replaced by --scene-root, plus flags the new runner adds explicitly
# whose values equal the evaluator defaults used by the reference run.
LEGACY_PATH_FLAGS = {
    "--scene_data_dir",
    "--result",
    "--scene_scale",
    "--operation_surface_json",
    "--operation_surface_render_receiver_json",
    "--rec_dir",
}
# Reference-run flags the evaluator no longer accepts. The GR00T gripper latch moved into
# Eden's env gripper term, which applies NVIDIA's per-action > 0.5 rule (main_gr00t.py) with
# no settings, so the reference run's GR00T gripper behaviour no longer reproduces.
RETIRED_FLAGS = {
    "--gr00t-gripper-mode",
    "--gr00t-gripper-open-threshold",
    "--gr00t-gripper-close-threshold",
    "--gr00t-gripper-hold-steps",
}
NEW_FLAGS_WITH_DEFAULT_EQUIVALENT = {
    "--scene-root": None,
    "--sysid-profile-json": None,
    "--host": "127.0.0.1",                 # evaluator default "localhost"
    "--droid-reset-profile": "generic-home",  # evaluator default, logged as source=built-in
    "--score-task": None,                  # in-process task scoring (added by this release)
    "--score-rubric-tag": None,
}


# The GPT6 layout run (layout_eval/generic-home-1200-gpt6-yaw45-20260913) settled the objects at
# every reset (upright hold 20 steps, 150 steps in all) and mounted the Robotiq at +45 deg yaw. The release adds hold-until-rest because
# its poses load above their resting height (see robotarena360/physics/object_settle.py).
GPT6_LAYOUT_FLAGS = {
    "--object-settle-on-reset": [],
    "--object-settle-mode": ["upright"],
    "--object-settle-hold-steps": ["20"],
    "--object-settle-steps": ["150"],
    "--object-settle-hold-until-rest": [],
    "--gripper-mount-yaw-deg": ["45"],  # the run's --gripper-mount-yaw-deg=45 (wrist camera follows)
}

# The benchmark runs 6 episodes per scene, as on the published leaderboard; the reference run used 4.
BENCHMARK_OVERRIDES = {"--episodes": ["6"]}


def _as_dict(argv: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    i = 0
    while i < len(argv):
        flag = argv[i]
        assert flag.startswith("--"), flag
        values: list[str] = []
        j = i + 1
        while j < len(argv) and not argv[j].startswith("--"):
            values.append(argv[j])
            j += 1
        out[flag] = values  # last wins, like argparse
        i = j
    return out


def _norm(values: list[str]) -> list:
    normed = []
    for v in values:
        try:
            normed.append(float(v))
        except ValueError:
            normed.append(v)
    return normed


@pytest.fixture(scope="module")
def fake_assets(tmp_path_factory) -> str:
    root = tmp_path_factory.mktemp("ra360_assets")
    (root / "droid2" / "metadata").mkdir(parents=True)
    (root / "_global" / "sysid").mkdir(parents=True)
    (root / "_global" / "sysid" / "shared_sysid_v2.json").write_text("{}")
    return str(root)


def test_default_config_reproduces_gr00t_stock_reference(fake_assets, monkeypatch):
    monkeypatch.setenv("ROBOTARENA360_ASSETS", fake_assets)
    cfg = ra_config.load_config(policy="gr00t")
    argv = ra_config.build_argv(cfg, "droid2", REC_DIR, fake_assets)

    got = _as_dict(argv)
    want = _as_dict(ra_config.dedupe_last_wins(REFERENCE_GR00T_STOCK_DROID2))

    for flag, values in want.items():
        if flag in RETIRED_FLAGS:
            assert flag not in got, f"retired {flag} is still emitted"
            continue
        if flag in LEGACY_PATH_FLAGS:
            continue
        assert flag in got, f"missing {flag}"
        values = BENCHMARK_OVERRIDES.get(flag, values)
        assert _norm(got[flag]) == _norm(values), f"{flag}: {got[flag]} != {values}"

    unexpected = set(got) - set(want) - set(NEW_FLAGS_WITH_DEFAULT_EQUIVALENT) - set(GPT6_LAYOUT_FLAGS)
    assert not unexpected, f"flags not in the reference run: {sorted(unexpected)}"
    for flag, values in GPT6_LAYOUT_FLAGS.items():
        assert got.get(flag) == values, f"{flag}: {got.get(flag)} != {values}"
    for flag, value in NEW_FLAGS_WITH_DEFAULT_EQUIVALENT.items():
        if value is not None:
            assert got[flag] == [value]

    assert got["--scene-root"] == [os.path.join(fake_assets, "droid2")]
    assert got["--sysid-profile-json"] == [os.path.join(fake_assets, "_global", "sysid", "shared_sysid_v2.json")]
    assert got["--rec_dir"] == [REC_DIR]


def test_policy_blocks_map_to_policy_flags(fake_assets, monkeypatch):
    monkeypatch.setenv("ROBOTARENA360_ASSETS", fake_assets)
    cases = {
        "pi05": {"--model": ["pi"], "--port": ["8020"], "--pi-droid-profile": ["official_droid_jointpos"]},
        "pi0_fast": {"--model": ["pi"], "--port": ["8030"], "--pi-droid-profile": ["pi0_fast_droid_jointpos"]},
        "molmoact2": {"--model": ["molmoact2"], "--port": ["8010"], "--molmoact2-continuous-gripper": []},
        "galaxea": {"--model": ["galaxea"], "--port": ["8040"], "--galaxea-gripper-mode": ["continuous-snap"],
                    "--galaxea-gripper-snap-threshold": ["0.8"], "--galaxea-debug": [], "--robot": ["franka"]},
        "rldx": {"--model": ["rldx"], "--port": ["5557"], "--rldx-setup": ["droid_eef_delta"],
                 "--rldx-action-scale": ["0.075"], "--droid-reset-profile": ["recorded"], "--robot": ["franka"]},
        "cosmos3": {"--model": ["cosmos3"], "--port": ["8050"], "--cosmos3-exterior2": ["mirror"],
                    "--cosmos3-exterior-order": ["left-first"], "--wrist-render-scale": ["2.0"], "--robot": ["franka"]},
    }
    for policy, expected in cases.items():
        cfg = ra_config.load_config(policy=policy)
        got = _as_dict(ra_config.build_argv(cfg, "droid2", REC_DIR, fake_assets))
        for flag, values in expected.items():
            assert flag in got, f"{policy}: missing {flag}"
            assert _norm(got[flag]) == _norm(values), f"{policy} {flag}: {got[flag]} != {values}"
        # every policy shares the physics/render defaults
        assert got["--arm-gain-profile"] == ["stock"]
        assert got["--nyx-shadow-mode"] == ["native-catcher"]


def test_overrides_and_bool_negation(fake_assets, monkeypatch):
    monkeypatch.setenv("ROBOTARENA360_ASSETS", fake_assets)
    cfg = ra_config.load_config(
        policy="gr00t",
        overrides=[
            "physics.arm_gain_profile=pi-sysid",
            "physics.use_weld=false",
            "nyx.denoise=false",
            "physics.object_collision_decimate=true",
            "physics.object_settle.on_reset=false",
            "run.episodes=1",
            "run.scenes=[droid820]",
        ],
    )
    assert cfg["run"]["scenes"] == ["droid820"]
    got = _as_dict(ra_config.build_argv(cfg, "droid820", REC_DIR, fake_assets))
    assert got["--arm-gain-profile"] == ["pi-sysid"]
    assert "--no-weld" in got and "--use-weld" not in got
    assert "--no-nyx-denoise" in got and "--nyx-denoise" not in got
    assert "--object-collision-decimate" in got
    assert "--no-object-settle-on-reset" in got and "--object-settle-on-reset" not in got
    assert got["--episodes"] == ["1"]


def test_visual_profile_switch(fake_assets, monkeypatch):
    monkeypatch.setenv("ROBOTARENA360_ASSETS", fake_assets)
    cfg = ra_config.load_config(policy="gr00t", overrides=["render.visual_profile=legacy_flat"])
    got = _as_dict(ra_config.build_argv(cfg, "droid2", REC_DIR, fake_assets))
    assert _norm(got["--nyx-env-brightness"]) == [1.0]
    assert got["--nyx-spp"] == ["32"]
    assert got["--nyx-point-intensity"] == ["30"]


def test_scenes_file_default_is_the_droid_benchmark_list(fake_assets, monkeypatch):
    monkeypatch.setenv("ROBOTARENA360_ASSETS", fake_assets)
    cfg = ra_config.load_config(policy="gr00t")
    scenes = cfg["run"]["scenes"]
    assert len(scenes) == 20
    assert "droid26" not in scenes and "droid138" not in scenes
    assert scenes[0] == "droid2" and scenes[-1] == "droid980"
