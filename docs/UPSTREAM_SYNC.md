# Upstream sync record

`robotarena360/evaluator.py` and the helper modules under `control/`, `physics/`, `render/` and
`surface/` are release copies of the lab's research code, with flat imports remapped to
`robotarena360.*`. This file records which upstream state the release matches, so the next sync
starts from a known base.

## Sources

| What | Where (lab-internal) |
|---|---|
| Evaluator | `scene_gaussian_alignment/world_lab_evaluate_with_scene.py` (`git@github.com:pcseanlo/scene_gaussian_alignment.git`) |
| Helpers and their tests | same folder, one file per module (`nyx_shadow_composite.py`, `asset_init_randomization.py`, ...) |
| Simulator | Eden submodule `Eden/`: `git@github.com:pcseanlo/Eden.git` `main` (public Eden + local fixes, see below) |

Compare a module after normalizing the imports, e.g. for the evaluator:

```bash
sed -E 's/from robotarena360\.(control|physics|render|surface)\.([a-z_]+) import/from \2 import/;
        s/robotarena360\.(control|physics|render|surface)\.([a-z_]+)/\2/g;
        s/from robotarena360\.options import/from evaluation_env_options import/' \
    robotarena360/evaluator.py | diff - <upstream>/world_lab_evaluate_with_scene.py
```

## Eden: public fork as a submodule (2026-11-19)

Eden moved from the lab's `Kashu7100/Eden` `robotarena360` branch (sync tip `9762f6b`) to the
public release, vendored as the submodule `Eden/`. The public repo has a squashed history, so
nothing merges across; changes are ported as patches.

| | Before | Now |
|---|---|---|
| Eden | `sync/robotarena360-main` `9762f6b` | `pcseanlo/Eden` `main` = public `main` (see the sync log below) |
| Python | 3.11 (README) / >=3.12 (Eden) | >=3.12, <3.14 |
| Genesis | `969c3bd1` / `ef568ba4` | 1.4.7 (released; `c27c6ca4` before 2026-11-20) |
| gs-nyx / gs-nyx-plugin | 0.1.9 / 0.1.10 | 0.1.9 / 0.1.10 (gs-nyx capped `< 0.1.10`) |
| Eden assets | `<eden checkout>/eden/assets` | `$EDEN_ASSETS_DIR` (default `~/.cache/eden/assets`) |

To sync: `git -C Eden fetch upstream` (`https://github.com/embodied-ai-nexus/Eden.git`), merge or
fast-forward `upstream/main` into the fork's `main`, push, bump the submodule, re-sync `Eden/.venv`, and
re-run the CPU policy smoke and a GPU episode. The fork carries no commits of its own at present.

Sync log:

* 2026-11-19, public `787410a`: the fork carried two Nyx fixes (the splat `multiplier` folded into the
  tint, since no released gs-nyx has `LightFieldAsset.multiplier`; and `gs-nyx < 0.1.10`, which
  gs-nyx-plugin 0.1.10 cannot load).
* 2026-11-20, public `eef7a5d`: upstream #25 merged both Nyx fixes, so the fork's `main` is public
  `main` again (the old commits are on the local branch `backup/nyx-fixes-pre-25`). Also brought in:
  #18 Genesis 1.4.7 (released) and Eden 0.1.1; #21 `collision_link_patterns` now takes effect (it wrote
  bits Genesis >= 1.4 never read, so every link collided; `collision_friction` is retired); #22
  `capture_reset_states` checks fixed bases (unused here). For the benchmark #21 is a physics change:
  `high-fidelity-eef` now really masks the Robotiq couplers. Verified on CPU (couplers built with
  contype/conaffinity 0, the other nine links 1) and in earlier runs' contact logs (a coupler touched an
  object in 6/32 sync-tip and 3/7 pre-#21 fork episodes). Benchmark fixes made alongside: the
  reachable-collider cache no longer compares the source mesh's absolute path and mtime, so the
  pre-cropped colliders shipped with the assets are reused instead of rebuilt over the asset files
  (runs had rewritten droid2/7/35); and the high-fidelity Robotiq pads are applied on every render path
  (gsplat, Nyx without material correction), not only with Nyx material correction.

Adapted here instead of in Eden (the benchmark had relied on the lab branch or older Eden):

* `CustomSceneOptions` / `CustomSplatOptions` moved into `robotarena360/options.py` (lab-branch only).
* open_pi_zero, molmoact and rldx_1 adapters (lab-branch only) are imported only if present;
  those models are refused otherwise. Every shipped policy but rldx runs on public Eden.
* Eden's GR00T, Cosmos3 and Galaxea clients no longer take camera / entity / gripper options in
  `configure()` (they read them from the env terms `build_action_obs_options` builds), so
  `build_policy` stops passing them. Eden's clients now refuse an env whose `env.dt` is not their
  15 Hz control period; `policy_clock_control_rate` makes MolmoAct2, Cosmos3, Galaxea and GR00T
  check the evaluator's policy clock instead (`PolicyClockPiPolicy` already did this for pi).
  MolmoAct2 and Cosmos3 move from the legacy 64 ms policy period to DROID's 1/15 s, the rate
  their checkpoints were trained at and the one Eden's clients require.
* `--cosmos3-exterior2 duplicate` (the evaluator default without the YAML) passes
  `duplicate_exterior_view=True`; the shipped config uses `mirror`.
* Camera `background_entities` became a `SplatComposite` overlay on the gsplat backend (Eden moved
  background compositing to camera overlays); Nyx cameras never composited a background.
* The DROID arm is built from `FrankaEmikaPandaNoHand`, and the Nyx material correction copies the
  file the robot class loads (fetched through Eden's asset store) instead of searching
  `<eden>/assets` and a machine-local path. Before Eden #1029 `FrankaResearch3` loaded this same
  hand-less Panda (`arms/franka_research3/fr3.xml`, identical bodies, joints, inertials and meshes);
  after it, only the Nyx material-correction path still used the Panda, by accident.
* Eden's asset store now ships the Robotiq 2F85 with one `pad_box` per finger pad (friction 1.2)
  instead of five spheres; the high-fidelity pad patch writes its box with explicit contact
  attributes (friction 0.65, the sphere pads' values), so the benchmark's pads are unchanged.
* `robotarena360/__init__.py` sets `SETUPTOOLS_USE_DISTUTILS=stdlib` on Python < 3.12 only.
* `openpi-client` is no longer a dependency (Eden ports the image tools the evaluator used).

## Last sync: 2026-10-29

Eden: `b50eb288` (`sync/robotarena360-main`: `robotarena360` with `main` merged in, Genesis
`ef568ba4`, `gs-nyx` 0.1.9, `gs-nyx-plugin` 0.1.10). Upstream files (not committed upstream;
sha256 prefix and modification date):

| File | sha256 | Modified |
|---|---|---|
| `world_lab_evaluate_with_scene.py` | `2b65aab4a34b5ed1` | 2026-10-19 |
| `nyx_shadow_composite.py` | `d2e85f5109c09c5d` | 2026-10-15 |
| `gaussian_depth_splat_renderer.py` | `f991820a20722302` | 2026-10-15 |
| `asset_init_randomization.py` | `4cc37520bbc75fbb` | 2026-10-12 |

Ported: the Eden adaptations (eden#1244 arm-term DOFs, RLDX `_history` / `pred_action_horizon` /
`exec_horizon`; eden#1246 `NyxSplatOptions` with `scaled_splat_ply`, area key light refused,
no `max_pt_depth`), gripper decisions moved into the env term (GalaxeaVLA, MolmoAct2, RLDX and
GR00T settings passed to `action_options`, `WeldFromGripperDecision`), GR00T's official
per-action rule with its 15-action horizon, 15 Hz period, flange tool frame and required wrist
camera, fatal `reset_server()`, the NaN-safe gripper plot, `build_hold_action`, and the
`relative=True` placement fix in `asset_init_randomization.py`.

Ported on 2026-11-20: the settle probe's reset path (`--object-settle-on-reset`, `-mode`,
`-hold-steps`, `-steps`) as `physics/object_settle.py`, on by default with the GPT6 run's settings
(`submit_generic_home_1200_gpt6_yaw45.sh`: upright, hold 20, 150 steps). The release carries the
GPT6 poses in `transformations.json` with z on the support plane instead of the candidates'
absolute resting z, so objects load up to ~16 cm above rest; `--object-settle-hold-until-rest`
(added here) keeps the hold going until they reach it. Also ported the same day, and on by default as
in that run: `--gripper-mount-yaw-deg` (45: the Robotiq weld turned one bolt position about the
`attachment` z axis, through Eden's `Droid(attach_quat=...)`) and `--wrist-mount-yaw-deg` (follows the
gripper unless set). Checked against the GPT6 run's droid2 rollout: identical wrist mount and identical
Robotiq link positions at the generic-home reset.

Added here, not upstream: `PolicyClockPiPolicy` and the pi DROID profile changes for Eden main's
`PiPolicy` (#1295), which upstream had not adopted at this sync; reading the splat as
`pcds["background"]` (Eden main's splat options have no `background` field); `scaled_splat_ply`'s
`cache_dir` / `$XDG_CACHE_HOME`; resolving the splat path through `resolve_eden_asset_path`.

Not ported (opt-in upstream features): `vlm_teleop`, DROID trajectory replay
(`world_lab_droid_replay.py`), object pose / scale / asset / collision overrides and the
settle probe's preview dump and video (`object_*_override.py`, `object_settle_probe.py`), `--async-policy`
(`async_policy.py`), `--gripper-mount-yaw-deg` / `--wrist-mount-yaw-deg`,
`--exterior-render-scale`.

Kept on purpose:

* `render/nyx_shadow_composite.py`: records the composited frame with `may_alias=True`
  (Eden's encoder reads frames on its own thread); upstream pauses `_recording` instead.
* `render/gaussian_depth_splat_renderer.py`: keeps the depth, alpha and normal buffers the
  `gaussian-depth` / `gaussian-gbuffer` shadow modes need; upstream's port renders RGB only.

## Release-only changes to preserve

Re-apply these when porting a newer upstream evaluator:

* `--scene-root`, `--splat-dir`, `--sysid-profile-json`, `--cache-dir` and the release asset
  layout they resolve (`metadata/`, `assets/`, `interactable_background_assets/`, `alignment/`,
  `scene_background/`, caches under `<rec_dir>/.cache/<scene>`), including
  `load_droid_recorded_initial_arm_q(..., scene_root=)` and
  `load_validated_shared_gain_profile(profile_json)`.
* `main(argv)`, which `ra360 run` calls once per scene in a fresh child process
  (`cli.run_evaluator`; like the upstream shell loop, never two scenes in one process).
* Profile names `stable-1ms` / `legacy-2p5ms` (`SIM_TIMING_PROFILES`) and `robot-default` /
  `cloak-droid-mean` (`WRIST_CAMERA_PROFILES`); the `stock` arm-gain default.
* `--score-task` / `--no-score-task` / `--score-rubric-tag` in-process task scoring.
* `prefer_software_video_codec()` and provisional recording paths renamed after stop.
* No `modern_kitchen` import (it fetched a WorldLabs splat at import time).
* No post-build `set_quat(quat_wxyz, relative=False)` on the objects (upstream still has the loop
  over `object_quats` after `env.build()`). On Genesis >= 1.4 `relative=False` is the solver frame,
  which for a free body sits on its centre of mass and principal axes, so it rotated every object
  by its own inertial alignment (droid2: tiger 12 deg, cup 10 deg, toy wheel 7 deg, bowl 3 deg tilt
  and 23 deg yaw), and `env.reset_state` captured that pose for every episode. Every run on Genesis
  1.4 (the 2026-10-29 `b50eb288` sync and later) started from those rotated poses; droid2's tiger fell
  on its side during the warmup. Eden's post_build already places objects in the authored frame.
  `tests/test_eden_adaptation.py` pins that only the fixed surfaces are posed with `relative=False`.
* The reset-time object settle (`physics/object_settle.py`, see above).
