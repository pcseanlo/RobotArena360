# Gaussian shadow modes

> **Release note.** This document is kept from the development tree. The receiver-fit
> tooling it mentions (`operation_surface_render_receiver_fit.py`, `nyx_bounce_probe.py`,
> `evaluate_pi_shadow_visual.sh`) is not part of the evaluation release: every scene ships its
> `operation_surface_shadow_v2.json` in the asset dataset. Shadow modes and their flags are
> selected through `render.shadow.*` in the YAML config (`--set render.shadow.mode=gaussian-gbuffer`).

The evaluator keeps the operation surface horizontal for stable physics and
uses a separate conservative lighting footprint for Nyx rendering.

## Generate a v2 receiver descriptor

```bash
python operation_surface_render_receiver_fit.py \
  --operation-surface-json optimization_results/SCENE/operation_surface_plane_fit.json \
  --scene-name SCENE \
  --result optimization_results/SCENE/aligned_pose.npy \
  --receiver-mode polygon
```

The v2 descriptor contains `footprints.physics`, `footprints.lighting`, robust
horizontal-plane height statistics, an estimated low-frequency table material,
and legacy `support_boxes` fallback geometry. Visible boundaries are fitted only
to the largest connected component of Gaussian support and simplified in metric
space. A smooth convex support hull is selected only when its overcoverage is
within 5% of the concave hull and it stays inside the one-cell support envelope;
otherwise the validated concave boundary or connected-occupancy fallback is used.

The default concavity ratio is `0.12`; this keeps the contour compact around
supported edge gaps without producing the jagged outline seen at very small
ratios. Boundary-connected empty regions are preserved before interior scan
holes are filled, so a narrow opening cannot authorize a large panel region in
the air. Contour tuning flags are `--receiver-contour-concavity-ratio`,
`--receiver-contour-convex-max-overcoverage`,
`--receiver-contour-simplify-tolerance`,
`--receiver-physics-boundary-padding`, and
`--receiver-lighting-boundary-inset`. `evaluate_pi_shadow_visual.sh` defaults
to 3 mm of physics padding, a 6 mm lighting inset, and a shared 15 mm receiver
lift. A 17 mm lift is an A/B candidate and is not promoted until passive-contact
and two-pixel visual-gap checks pass. Override the lift with
`OPERATION_SURFACE_Z_LIFT` and the padding with
`RECEIVER_PHYSICS_BOUNDARY_PADDING`; the existing 2 mm
`NYX_OPERATION_SURFACE_Z_OFFSET` remains a render-only separation.
`RECEIVER_CONTOUR_CONCAVITY_RATIO` overrides compactness in both the evaluator
and viewer. The viewer now prefers `gaussian_trimmed.ply`, matching evaluation,
and falls back to `gaussian.ply` only when no trimmed splat exists.

The physics footprint keeps the fitted top surface unchanged but is extruded
30 mm downward by default to resist shallow penetration during pushing. DROID
objects and the operation surface now both use Genesis's default contact
profile. Strong contact is scoped to the Robotiq pad geometries, preventing the
same stiff parameters from injecting energy into every object-to-table pair.
Reproduce the old baselines with `OBJECT_CONTACT_PROFILE=droid-stiff` or
`OPERATION_SURFACE_CONTACT_PROFILE=droid-stiff`.

Production collision uses the previously faster detailed 5%/0.03 profile.
`OBJECT_COLLISION_PROFILE=auto` and `legacy` retain the coarse topology-aware
profile for diagnostic A/B, but are no longer launcher defaults: its droid41
rebuild more than doubled end-to-end run time.
`OBJECT_DYNAMICS_PROFILE=all` is the production default: every reconstructed
object, including distractors and receptacles, remains an explicit dynamic
rigid body. Stability must come from contact and collision settings rather than
freezing or omitting objects; the evaluator has no language-driven fixed-object
path.
`OBJECT_COLLISION_DECIMATE=0|1` remains an explicit A/B override. Resting support clearance is only
0.5 mm (`OBJECT_SUPPORT_CLEARANCE=0.0005`), while the separate 5 mm penetration
clearance remains available for objects that actually intersect background
geometry. The collision, contact, and dynamics profiles plus quality metrics
are embedded in simulation stats and written beside passive diagnostic results.

`OPERATION_SURFACE_PHYSICS_MODE` selects `auto`, `polygon`, `legacy`, or `off`.
`physics.sim_timing_profile: legacy-2p5ms` reproduces the old 5 ms / 2-substep timing for
diagnostics only; production keeps 4 ms / 4 substeps / decimation 16. Run
`run_physics_stability_ab.sh` for the five-second `droid41`, `droid950`, and
`droid8` matrix. Each run emits per-physics-step NPZ data plus a JSON summary of
motion, mass/inertia proxy, fitted-surface force, background force, penetration,
and simultaneous support. When the summary recommends masking, rerun with
`--background-operation-surface-mask` to remove only covered upward background
faces while preserving walls and the rest of the scene collider.

## Evaluate modes

- `--nyx-shadow-mode off`: clean Gaussian baseline; no render proxy.
- `--nyx-shadow-mode legacy-visible`: original cropped-texture proxy.
- `--nyx-shadow-mode native-catcher`: recommended path. Nyx renders its native
  shadow on the smooth low-frequency proxy, but the compositor transfers only
  that shadow visibility to a direct Gaussian-only background. The proxy color
  and geometry never appear in the final image.
- `--nyx-shadow-mode plane-catcher`: stable-plane receiver points, a shared
  foreground-only light-depth map, bounce-lighting proxy, and proxy-free clean
  Gaussian render. Main and wrist cameras query the same world-space shadow
  field. No simulation entity is moved to create the clean image.
- `--nyx-shadow-mode gaussian-depth`: a persistent operation-surface Gaussian
  subset supplies alpha/depth receiver points to the same light-space engine.
  If the required clean/background or geometry buffer render fails, evaluation
  stops before saving a proxy-visible result.
- `--nyx-shadow-mode gaussian-gbuffer`: opt-in deterministic G-buffer shadows
  (see below). Every other mode and default is unchanged by it.

### gaussian-gbuffer

`gaussian-gbuffer` never reads shadow from the path-traced proxy, so Monte
Carlo noise cannot flicker. Per frame it:

1. Renders the full-scene 2DGS G-buffer (median depth, normal, alpha) for the
   camera and unprojects it to world receiver points. Transparent, border, and
   depth-discontinuity pixels are rejected; the main camera's static G-buffer
   is cached by pose. Receivers are no longer restricted to the fitted table
   polygon: table, floor, and baked background objects all receive shadow
   within `--nyx-shadow-receiver-radius` of the footprint origin, and
   `--nyx-shadow-outside-footprint-weight` can fade shadow outside the polygon.
2. Renders the shared foreground-only Genesis light-depth map from the key
   light. With `--nyx-shadow-frustum-fit episode` (default) the light camera is
   re-aimed after every reset and its FOV narrowed to the lighting footprint
   plus the padded AABBs of foreground links near the table, which gives a far
   denser shadow map than the fixed 90 degree view. `adaptive` may additionally
   grow the frustum mid-episode (and drops temporal history when it does);
   `fixed` keeps the old 90 degree camera.
3. Runs the torch kernel in `gaussian_shadow_gbuffer.py`: normal offset plus
   slope-scaled bias (`--nyx-shadow-bias-constant`, `--nyx-shadow-bias-slope`,
   `--nyx-shadow-normal-offset`), a PCSS blocker search whose penumbra grows
   with occluder height from `--nyx-shadow-light-radius`, bilinear
   compare-then-weight PCF over a rotated Vogel disk with a world-space radius
   (`--nyx-shadow-filter-radius`, `--nyx-shadow-filter-radius-max`,
   `--nyx-shadow-pcf-samples`), an N.L smoothstep gate (`--nyx-shadow-nl-gate`)
   so surfaces facing away from the light are not darkened twice, and an
   optional contact-occlusion term (`--nyx-shadow-contact-ao`). Per-pixel tap
   rotation is a hash of the pixel coordinate, so a static camera yields a
   bit-identical factor each frame. Receiver normals come from the rasterized
   Gaussian normal buffer and are box-filtered over `--nyx-shadow-normal-smooth`
   pixels (default 4) before the gate and bias: raw per-pixel normals on cloth
   are noisy enough to slice a shadow into fold-aligned streaks. Depth
   discontinuities stay receivers but take their factor from trustworthy
   neighbours, and receivers inside any foreground body's AABB padded by
   `--nyx-shadow-foreground-pad` (default 1 cm) are never shadowed, because the
   splat holds baked copies of the objects at the same poses. The minimum PCF
   radius defaults to 3 mm; larger values read as a uniform contact outline.
   Shadow contrast is calibrated per frame (`--nyx-shadow-strength-mode
   nyx-match`, default): the mode measures how much Nyx's own ray-traced key
   light darkens the hidden proxy inside the computed shadow (on droid8 about
   15%) and applies `strength * (1 - ratio)`, so the table shadow matches the
   key/ambient balance that lights the robot and objects instead of going
   black at strength 1.2. `manual` applies the strength directly.
4. Applies the existing plane-reproject temporal filter with the G-buffer world
   points and composites through the unchanged matte/blend path. Because the
   inputs are deterministic, the mode defaults to history 0.15 (main) / 0.10
   (wrist) when the history flags are left at their generic defaults.

Nyx's own shadow on the hidden proxy still lights the robot and objects, but
never reaches the final image, so there is no double darkening on the table.
The end-of-run `[render] shadow runtime` line adds `flicker_raw` and
`flicker_post` (mean |delta factor| per receiver pixel between consecutive
frames from an unchanged camera pose, before and after temporal filtering),
`frames_static`, `light_fov`, and `refits`. `--nyx-shadow-debug-dir DIR` writes
`light_depth`, `factor_raw`, `factor_post`, `valid`, and `n_dot_l` PNGs plus a
stats JSON every `--nyx-shadow-debug-every` frames; use them to check for acne
(speckle on the lit table) or peter-panning (a gap under object bases) and tune
the bias flags.

Launcher usage:

```bash
SHADOW_MODE=gaussian-gbuffer bash evaluate_pi_shadow_visual.sh droid8
```

In this mode the launcher defaults to a 1024 px light map and history
0.15/0.10; `NYX_SHADOW_LIGHT_RADIUS`, `NYX_SHADOW_BIAS_CONSTANT`,
`NYX_SHADOW_BIAS_SLOPE`, `NYX_SHADOW_FILTER_RADIUS`, `NYX_SHADOW_PCF_SAMPLES`,
`NYX_SHADOW_FRUSTUM_FIT`, `NYX_SHADOW_CONTACT_AO`, and `NYX_SHADOW_DEBUG_DIR`
override the kernel. Compare against `native-catcher` on the same scene and
step count using the rollout videos (contact sharpness, penumbra softening with
height, no trailing on fast gripper motion, main/wrist consistency) and the
flicker numbers. Unit coverage lives in `test_gaussian_shadow_gbuffer.py`
(synthetic sphere-over-plane) and `test_nyx_shadow_composite.py`.

Pass the v2 descriptor through `--operation_surface_render_receiver_json`.
The fixed main camera caches its Gaussian-only background by default; use
`--no-nyx-shadow-cache-main-background` for diagnostics. The wrist camera is
always rendered from its current attached pose.

`evaluate_pi_shadow_visual.sh` defaults to `native-catcher`, the `photoreal`
visual profile, and composite shadow strength `1.2`. Its foreground-brightness
preset uses environment brightness 0.60, point intensity 24, texture brightness
1.20, and robot bright/dark material scales 0.68/0.65. Override the strength with
`NYX_SHADOW_COMPOSITE_STRENGTH` or a trailing
`--nyx-shadow-composite-strength` argument. Native shadows use 0.20 fixed-camera
and 0.35 wrist-camera history weights to suppress intermittent shimmer without
long shadow trails; override them with `NYX_SHADOW_TEMPORAL_HISTORY_MAIN` and
`NYX_SHADOW_TEMPORAL_HISTORY_WRIST`. The current defaults are 0.25 for the fixed
camera and 0.20 for the wrist camera. History is reprojected through the fitted
receiver plane, rejected on camera cuts/disocclusions, and locally clamped to
avoid trails. The profile uses 64 spp with denoising, lowers Nyx foreground
illumination, uses the trimmed splat cloud when available, and composites the
foreground with a 2x supersampled geometric coverage matte. Use
`NYX_FOREGROUND_MATTE=hard` for integer segmentation or `spill-reject` plus
`NYX_COMPOSITE_FOREGROUND_FEATHER=1` to reproduce the old RGB heuristic.
`NYX_KEY_LIGHT_TYPE=point` remains the validated default; `area` enables the SDK
area-light A/B without changing the fallback. Set `render.visual_profile: legacy_flat` (formerly `VISUAL_PROFILE=current`) to recover the previous
lighting values, or `SPLAT_PLY_NAME=gaussian.ply` to disable trimmed splats.
Native-catcher shadow extraction extrapolates receiver luminance at polygon
boundaries and fades visibility to neutral there, so the footprint cannot
introduce a table-brightness step. The fade uses the projected table polygon,
not receiver segmentation holes, preserving contact shadows beside objects.
For under-covered tables, refit with
`RECEIVER_EROSION_CELLS=0` and a smaller
`RECEIVER_LIGHTING_BOUNDARY_INSET`, while retaining reference-mask clipping.

At evaluation end, the evaluator reports average shadow-render time per camera
and whether plane or Gaussian-depth receiver geometry was requested. The old
receiver-luminance estimate is retained only for the explicit legacy/debug path.

## Table-bounce probe and fallback

Render the same fixed robot pose once with a neutral proxy and once with a
saturated proxy, then measure only robot/object pixels:

```bash
python nyx_bounce_probe.py \
  --neutral neutral.png \
  --colored colored.png \
  --foreground-mask robot_mask.npy \
  --output bounce_metrics.json
```

Nyx uses path depth 2 by default, which permits a secondary bounce. If the
probe reports `supported: false`, enable the conservative four-spot fallback
with `--nyx-table-bounce-fallback-intensity VALUE`. Keep it at zero when native
bounce is effective. Pass the probe output back to evaluations with
`--nyx-bounce-test-result-json bounce_metrics.json` so the capability result is
recorded alongside the shadow mode and runtime.

## Recommended A/B set

Use identical poses, lighting, and camera settings for `droid8`, `droid820`,
`droid45`, and `droid108`. Compare all four modes for receiver seams, spill,
contact gap, main/wrist consistency, temporal flicker, and reported runtime.
