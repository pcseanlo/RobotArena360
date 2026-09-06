# Rendering and physics settings

What the `render`, `nyx` and `physics` sections of the YAML config control, and which
values the benchmark ships with. Every leaf maps to one evaluator flag (`render.shadow.mode`
-> `--nyx-shadow-mode`, `physics.noslip_iterations` -> `--noslip-iterations`); `ra360
show-config --policy <name>` prints the merged result.

## Renderer stack

Rigid meshes (robot, objects, the operation-surface receiver) are path traced by Nyx
(`gs-nyx` + `gs-nyx-plugin`). The Gaussian-splat background is rendered by Nyx as a light
field, and a second, gsplat-based render of the same splat supplies the clean background the
shadow compositor pastes the receiver region from.

The `gs-nyx` version is pinned in Eden's `pyproject.toml` (`gs-nyx==0.1.3`,
`gs-nyx-plugin==0.1.5`). Renderer releases change mesh shading: 0.1.4 renders the same scene
with markedly stronger camera-facing highlights on glossy and light objects, which shifts the
foreground look away from the reference run. Keep the pin unless the reference videos are
re-baselined.

## Visual profile (`render.visual_profile`)

`configs/visual/<profile>.yaml` holds the Nyx lighting and material corrections. Keys map to
`--nyx-<key>` flags.

| Key | photoreal (benchmark) | Meaning |
|---|---|---|
| `key_light_type`, `point_intensity`, `point_z_offset`, `point_shadow` | point, 24, 4.75 m, true | One point light above the scene collider; the only light source |
| `env_brightness` | 0.60 | Constant gray environment dome used as ambient fill |
| `spp`, `denoise`, `tone_mapper` | 64, true, Neutral | Path-tracer samples, denoiser, output tone mapping |
| `texture_brightness`, `texture_saturation`, `texture_gamma` | 1.20, 1.00, 2.00 | Corrections applied to object textures (cached under `<run>/.cache/<scene>/nyx_gltf_texture_cache`) |
| `robot_*_material_*`, `robot_specular_scale`, `robot_shininess_scale` | see file | Robot material correction |
| `raster_ambient_scale`, `raster_directional_scale` | 0.55 / 0.55 | Genesis rasterizer lights only; Nyx ignores them |

`legacy_flat` is the older, flatter look (dome 1.0, weaker highlights).

One point light is configured, but the Nyx plugin collects lights from every Nyx camera, so
the scene contains one copy per camera (two for a single exterior camera, three with the
cosmos3 mirrored exterior). The reference run was rendered this way; do not de-duplicate
without re-baselining.

## Shadow mode (`render.shadow.mode`)

The operation surface exists twice: a physics collider and a render receiver. In Nyx the
receiver is a visible proxy, so the compositor replaces it in the final image.

| Mode | What it does |
|---|---|
| `native-catcher` | **Benchmark default.** Nyx renders its own shadow on the proxy; the compositor transfers only that shadow visibility onto the clean splat background. Proxy color and geometry never appear. |
| `plane-catcher` | Receiver points from the fitted plane, shadows from a foreground-only light-depth map, clean splat background. |
| `gaussian-depth` | Receiver points from a persistent Gaussian subset of the operation surface (depth/alpha buffers). |
| `gaussian-gbuffer` | Deterministic G-buffer shadows from depth, alpha and normal buffers. With the gsplat clean-background renderer the normal is depth-derived and there is no distortion buffer, so this mode is approximate. |
| `off` | Clean Gaussian baseline, no receiver proxy. |

`render.shadow.composite_strength`, `temporal_history_main/wrist` and `temporal_mode`
tune the transfer; the benchmark values are in `benchmark_default.yaml`. Recorded videos
contain the composited frames the policy sees.

## Physics (`physics`)

| Key | Benchmark | Meaning |
|---|---|---|
| `sim_timing_profile` | `stable-1ms` | 4 ms step, 4 substeps (1 ms effective), decimation 5: 50 Hz plant. `legacy-2p5ms` is the older timing. |
| `arm_gain_profile` | `stock` | Franka joint gains; `pi-sysid` / `non-pi-sysid` / `shared-sysid-v2` are identified sets |
| `arm_action_delay_steps` | 2 | 40 ms receiver FIFO at 50 Hz |
| `droid_reset_profile` | `generic-home` | Initial arm pose; `recorded` replays the episode's logged joints |
| `use_weld`, `weld_gripper_threshold` | true, 0.5 | Weld a grasped object to the gripper above this closedness |
| `noslip_iterations` | 5 | Extra solver iterations against tangential slip |
| `gripper_collision_profile` | `high-fidelity-eef` | Which gripper geoms collide |
| `object_collision_profile` | `detailed` | Convex decomposition of reconstructed objects (`auto`, `legacy` for A/B) |
| `object_mass_floor`, `object_material_mode` | 0.03 kg, `auto` | Mass floor and per-object material lookup |
| `object_support_clearance` | 0.5 mm | Resting gap above the table |
| `init_collision.*` | see file | Clearance and footprint margin used to escape background penetration at placement |
| `collision_crop.*` | see file | Cylinder crop of the background collider around the workspace |
| `operation_surface.*` | see file | Thickness, contact profile and physics mode of the table collider |

Stability notes that still apply to this evaluator:

- Objects that tremble or drift at rest are almost always a timestep or contact-geometry
  problem, not a damping problem. Keep `stable-1ms`; do not raise decimation to hide it.
- Use `object_support_clearance` (resting gap) and `init_collision.clearance` (escape gap)
  for their separate purposes; a large resting gap drops objects onto the table during warmup.
- Keep object and operation-surface contact profiles at `default`; the Robotiq preset
  already stiffens only the pad geoms, and stiffening whole objects ejects light meshes.
- `--physics-diagnostic-steps 1250` runs a passive five-second settle and writes a JSON
  summary; post-warmup translation and rotation p95 should stay below 0.5 mm and 0.5 deg.

## Recording

`recording.rec` records the main and wrist cameras at the policy action rate, encoded with
`libx264` (the NVIDIA hardware encoder is avoided because its probe races the renderer).
Files land in the episode folder as `*_main.mp4` and `*_wrist.mp4`.
