> **RobotArena360 note.** This specification is the lab's `manip-eureka-droid/v2` SPEC, kept
> verbatim. The code lives in `robotarena360/scoring/` (was `evalkit/`) and the task specs in
> `robotarena360/task_specs/` (was `tasks/`). Data roots referenced below map to the asset
> release layout: `<DROID_DATA_ROOT>/<scene>/` is `<assets>/<scene>/metadata/`,
> `optimization_results/<scene>/` is `<assets>/<scene>/alignment/`, `task_mapping.json` is
> `<assets>/_global/task_mapping.json`, and the rollout root is the `ra360` run directory.
> Episode folders are now `<scene>_<ts>_<model>[_<pi profile>]` and several `epNN` episodes
> share one run timestamp.

# SPEC — DROID trajectory evaluation

The contract between the recorded simulator state and the per-task evaluation functions.
Everything here is verified against the data; changing a stated fact requires re-verifying
it, not just editing this file.

---

## 1. Inputs

### 1.1 Rollouts

Root: `/home/pangchil/user_data/scene_gaussian_alignment/eval_videos_nyxsplat`

```
<scene>_<YYYYmmdd>_<HHMMSS>_<policy>/
    <scene>_<date>_<time>_franka_ep00_<tag>_sim_stats.npz
    ..._main.mp4              per-scene size (see 1.6); frame count varies by drop (see 5)
    ..._wrist.mp4             same frame count as _main
    ..._gripper_composite.mp4 same frame count as _main
```

190 episodes: 21 scenes x 3 policies (`pi_official_droid_jointpos`, `gr00t_default`,
`molmoact2_default`) x 3 seeds. Two extra `cosmos3` episodes exist and carry a 24th npz
key (`collision_profile_json`); the loader ignores unknown keys.

> The `_fail` token in every filename is a **placeholder, not a label**. There is no
> ground-truth success anywhere in this dataset. That is the reason this repo exists.

### 1.2 npz schema

23 keys, identical across all 190 files. `T = 2000`, `env_dt = 0.065 s` (130 s of sim).
Written by `SimulationStatsRecorder.record()` in
`/home/pangchil/user_data/scene_gaussian_alignment/world_lab_evaluate_with_scene.py:601`.

| key | shape | dtype | meaning |
|---|---|---|---|
| `step` | `(T,)` | i32 | simulator step index |
| `time_s` | `(T,)` | f32 | `(step - 5) * dt` — **steps 0..4 are warm-up, `time_s < 0`** |
| `env_dt` | `(T,)` | f32 | constant 0.065 |
| `arm_dof_names` | `(7,)` | str | `joint1..joint7` |
| `arm_joint_qpos` / `qvel` | `(T,7)` | f32 | |
| `gripper_dof_names` | `(2,)` | str | `left_driver_joint`, `right_driver_joint` |
| `gripper_qpos` / `qvel` | `(T,2)` | f32 | |
| `robot_link_names` | `(9,)` | str | `link0..link7`, `attachment` |
| `robot_link_pos` / `_quat_wxyz` | `(T,9,3)` / `(T,9,4)` | f32 | |
| `gripper_link_names` | `(12,)` | str | incl. `left_pad`, `right_pad` |
| `gripper_link_pos` / `_quat_wxyz` | `(T,12,3)` / `(T,12,4)` | f32 | |
| `ee_link_name` | scalar | str | `attachment` |
| `ee_pos` / `ee_quat_wxyz` | `(T,3)` / `(T,4)` | f32 | |
| `gripper_closedness` | `(T,)` | f32 | 0.0 fully open → ~1.03 fully closed |
| `object_names` | `(N,)` | str | `obj_image_%04d_segmented` |
| `object_pos` / `object_quat_wxyz` | `(T,N,3)` / `(T,N,4)` | f32 | **link-0 origin** |
| `object_bbox_world` | `(T,N,2,3)` | f32 | world **axis-aligned** `[min, max]` |

**Quaternions are `wxyz`.** Coordinate frame is **x-forward, y-left, z-up**.

### 1.3 Facts that will silently corrupt scores if ignored

1. **`object_pos` is the link-0 origin, not the centroid.** It happens to sit within ~6 mm
   of the bbox centre for these assets, but always use `bbox_center()` for geometry.
2. **`object_bbox_world` is axis-aligned in *world* frame**, recomputed each step, so it
   **inflates as the object rotates**. A tilted elongated object reports a larger footprint
   than it has. Never use bbox extent as a rotation-invariant size — use the metadata
   `width/height/length` for that.
3. **Steps 0..4 are warm-up** (`time_s < 0`). Ignore them when establishing rest state; use
   step 5 or `time_s >= 0` as t0.
4. **There are no contact or penetration keys in this batch.** The recorder gained
   `robot_object_contact_count`, `..._force_sum_n`, `..._max_penetration_m` *after* these
   rollouts were produced. Grasp must be inferred kinematically (§3.2).
5. **Neither `ee_pos` nor the pad midpoint is the grasp point.** The `left_pad`/`right_pad`
   link *origins* sit at the knuckle, ~10 cm short of where the fingers actually close. The
   tool centre point is the midpoint of **`left_follower` and `right_follower`**, exposed as
   `Episode.tcp`.

   Calibrated against 41 confirmed rigid grasps across 13 scenes (object held with a
   constant EE-frame offset, stable to <1 mm, while raised >3 cm):

   | candidate | median distance to held object, in object radii | fraction within 1.5 r |
   |---|---|---|
   | `ee_pos` | 2.34 | 10% |
   | pad-origin midpoint | 2.03 | 12% |
   | **follower midpoint (`tcp`)** | **0.82** | **98%** |

   Using the pad midpoint makes `grasp` fail on genuine grasps: it was capping `prox` at
   0.21 while an object rose 14 cm in the gripper.
6. **`gripper_closedness` is a faithful aperture proxy** — correlation with negated pad
   separation is 0.9998. Pad separation itself is *not* an object-width estimate: it ranges
   0.089 m (closed) to 0.179 m (open) because it measures link origins, not pad faces.

### 1.4 Scene metadata

**Instruction** — `/home/pangchil/user_data/scene_gaussian_alignment/task_mapping.json`
(canonical, 22 entries), falling back to
`/home/pangchil/group_data/generated_data/data/DROID/<scene>/lang.txt`. The mapping is a
superset of the scorable set: `droid26` has an instruction but no rollouts, and `droid32`
appears only in `lang.txt`.

**Objects** — `/home/pangchil/group_data/generated_data/data/DROID/<scene>/masks/physical_properties.json`,
a list of `{object_name, count, width, height, length, mass, friction, surface}`.
**Object index `i` in the npz is exactly row `i` of this list.** Row counts are not always
equal to `N`: `droid980` has 7 rows but 5 spawned objects. The loader therefore asserts
`N <= len(rows)` and raises on violation rather than mis-binding. Duplicate labels occur
(`droid41`: two `white cup`; `droid1142`: two `white post`) — a task spec must
disambiguate those by index.

`width/height/length` are coarse LLM-authored priors (e.g. `droid1034`'s "yellow block" is
listed as 0.1 m cube but its bbox is 0.038 m). **Prefer the t0 bbox for thresholds**; treat
metadata dimensions as a sanity cross-check only.

**Operation surface** — `optimization_results/<scene>/operation_surface_plane_fit.json`,
key `selected`: `center`, `size`, `quat_wxyz`, `basis_u`, `basis_v`, `extents`,
`plane_normal`.

`plane_normal == [0,0,1]` for all 21 scenes, but the **in-plane basis is not always
axis-aligned**: `droid8`, `droid820` and `droid980` have tables yawed by roughly 78–100
degrees. The footprint is therefore a rectangle in the surface's own `(u, v)` basis, not
in world XY, and must be tested with `Surface.clearance_xy` rather than a min/max box.
`Surface.bounds_xy` returns the world-axis-aligned *envelope* of that rectangle and exists
only for direction words, which are robot-frame regardless of table yaw.

```
table_top_z = center[2] + size[2] / 2
footprint   = { p : |(p - center) . u| <= eu/2  and  |(p - center) . v| <= ev/2 }
```

Verified: `table_top_z` equals the median resting bbox min-z at t0 to within 0.2 mm in
17/21 scenes. The four exceptions (`droid34`, `droid37`, `droid41`, `droid35`) have objects
resting on mats, boxes or plates rather than directly on the fitted plane.

> **Consequence:** lift is measured against **per-object resting z captured at t0**, never
> against `table_top_z`. `table_top_z` is used only for region/on-surface tests.

### 1.6 Camera (for drawing goals onto frames)

```
<DROID_DATA_ROOT>/<scene>/intrinsics.npy   (3,3) float32  pinhole K
<DROID_DATA_ROOT>/<scene>/extrinsics.npy   (4,4) float32  world -> camera
```

Three facts, each verified across all 21 scenes, make world geometry projectable directly
onto the rendered frames:

1. **The extrinsic maps the simulator's own world frame** (x-forward, y-left, z-up) to the
   camera, in the standard OpenCV convention. No axis flips, no inverse, no separate
   alignment transform. Checked by projecting `droid34`'s t0 object centres: they land
   within ~10 px of where those objects are visible in the render.
2. **Render size equals `2 * (cx, cy)` — per scene, not globally.** Scenes render at
   636x344, 638x361, 640x370, 643x353 and 651x352. All 21 match their own intrinsics
   exactly, so nothing needs rescaling *provided the right scene's camera is used*.
3. The camera is **static** for the whole episode.

`Camera.check()` asserts (2) and raises `CameraUnavailable` on mismatch.

> **Consequence:** an overlay is either drawn from the scene's own verified camera or not
> drawn at all. A silently offset overlay is worse than no picture, because it invites a
> reviewer to reject a correct success condition.

---

## 2. Scoring semantics

### 2.1 Stages and the two channels

A task is a list of `Stage`s. Each stage owns a **weight** `w_k`, a list of
**prerequisite** stage names, and **two** curves in `[0,1]^T`:

| channel | field | built from | decides |
|---|---|---|---|
| **strict** | `curve` | thresholded predicates (§3), conjoined with a product | gating and **success** |
| **soft** | `soft` | residual closures (§3.1), conjoined with a soft minimum | the **score** |

The split exists because the two jobs conflict. Success has to be a crisp, reviewable
verdict at a fixed tolerance; a score has to vary smoothly with how far along a policy
got. Trying to serve both from one curve produced a staircase — measured over the 192
episodes of this batch, 62% of scores landed within 0.01 of a stage-weight lattice value,
the 0.50-weight terminal stage was never partially satisfied in 158 episodes, and the score
could move 0.45 in a single 65 ms step.

Because success reads the strict channel and nothing else, **softening the score cannot
move a verdict**. `evalkit check` enforces the one coupling that matters: if the soft
terminal claims the goal complete (≥ 0.95) the strict terminal must agree (≥ 0.9).

### 2.2 Gating

Later stages must not score without earlier ones having actually happened:

```
strict:  gate_k(t) = running_max_t( min_{j in prereq(k)} gated_j(t) )
soft:    gate_k(t) = floor + (1 - floor) * running_max_t( min_{j in prereq(k)} soft_j(t) )
```

`running_max` makes the gate **latching**: once the prerequisite has been satisfied it
stays satisfied, so a momentary loss of the grasp does not retroactively erase transport
progress. A stage with no prerequisites has `gate_k ≡ 1`.

The soft gate is **floored** (`SOFT_GATE_FLOOR = 0.25`) because a hard gate zeroed the
terminal stage outright in 125 of 192 episodes, discarding all partial credit for a
placement that nearly worked but never established a clean grasp. The strict gate keeps
its hard zero.

### 2.3 Score

```
score(t)          = max( sum_k w_k * smooth(soft_k(t), 17) * gate_k(t),   # sum_k w_k == 1
                         gated_terminal(t) )                              # goal subsumes route
trajectory_score  = 1.0 if success else max_t trailing_min(score, n_steps)
peak_score        = max_t score(t)                   # the pre-persistence value
final_score       = score(T-1)                       # diagnostic, reported alongside
```

`trajectory_score ∈ [0,1]`, and **success ⇒ trajectory_score = 1.0 exactly** — a solved
task carries no structural haircut for optional stages (`lift`) the policy legitimately
skipped; successful episodes are ranked by `cleanliness` (§2.5), not by residual score
noise. The `sum_k w_k == 1` constraint is *enforced* (`TaskSpec` rejects any other total),
so the weighted sum is a convex combination by construction. Five deliberate choices:

- **The strict terminal floors the weighted sum.** Holding the goal is the task done no
  matter which optional stages were skipped on the way — a push to the goal scores like a
  carry. `trailing_min` still demands persistence, so a one-frame fly-through cannot cash
  the floor in.
- **The success clamp.** The terminal condition held for the full window *is* the
  definition of done; the score states it exactly instead of leaving successes scattered
  over 0.84–0.99 by route differences.

- **`trailing_min` before the max.** `hold(x >= tau, n)` is true exactly when
  `trailing_min(x, n) >= tau`, so this is the continuous relaxation of the success operator
  in §2.4 — score and success become the same test applied to the two channels. Plain
  `max_t` hands a single-frame pass through the goal its full credit.
- **Smoothing the soft channel only.** `object_bbox` can shift centimetres between
  consecutive steps, which moves a bare `lift` term by 1.0 in one step. That is a defect in
  the measurement, not progress, so the *progress estimate* is smoothed; the strict channel
  stays exact.
- **Reach stages are cheap** (0.08 between `approach` and `engage`, down from 0.15).
  `approach` is satisfied in 89% of episodes including outright failures, so weight spent
  there is a constant offset rather than a signal.

### 2.4 Success

Success is a **held** condition on the **strict** terminal stage, not a single frame:

```
success = any_t hold(gated_terminal >= tau, n_steps)
```

with `tau = 0.9` and `n_steps = 30` (≈ 2 s) by default. The hold requirement is what stops
an object that merely passes through the goal region from counting.

### 2.4.1 What the score cannot resolve

In 52 of 192 episodes no task object moves more than 2 cm. The reach sub-goal genuinely
completes and there is genuinely no further progress to measure, so these cluster just
above the reach weight however the curves are shaped. This floor is a property of the
rollouts, not of the shaping, and should not be tuned away; `soft_reach` orders them
internally by best-achieved TCP gap.

### 2.5 No penalties

The scalar is **pure progress**. Side effects are computed and reported as diagnostics but
are **never subtracted**:

- `disturbed_objects` — non-target objects displaced > 2 cm
- `off_surface` — target's XY leaves the footprint, or its z falls below `table_top_z - 5 cm`
- `arm_thrash` — 95th-percentile `|qvel|`

These are folded into a single continuous `cleanliness ∈ [0,1]` and reported **beside** the
score as an independent axis. Multiplying it in would make a clean failure and a
destructive success numerically comparable, which is the confusion the split avoids; it is
there to break ties, not to rank progress.

---

## 3. Primitives

Every primitive is a pure function of an `Episode` + `SceneMeta` returning `(T,)` float in
`[0,1]`, fully vectorized over time. Soft edges come from `curves.csig` (a clipped smooth
step) so that curves are informative rather than binary.

| primitive | definition |
|---|---|
| `approach(actor)` | TCP → actor bbox-centre distance, `csig` from `far` to `near` |
| `grasp(actor)` | product of three signals — see §3.2 |
| `lift(actor, dz)` | `(bbox_min_z - resting_z) / dz`, saturating |
| `transport_xy(actor, target)` | horizontal distance between actor and target centres, `csig` |
| `inside(actor, recv)` | actor centre within recv XY footprint **and** actor bbox bottom below recv rim top |
| `on_top(actor, support)` | XY overlap fraction **and** actor bottom within a band of support top |
| `on_surface(actor)` | actor bbox bottom within a band of its own `rest_bottom` (the fitted plane carries a per-batch bias — see §3.3) |
| `in_region(actor, region)` | signed distance into an axis-aligned half-space or box on the plane |
| `near(a, b, d)` | centre distance under `d`, soft |
| `tilted(actor, deg)` | angle between the actor's body +z and world +z |
| `above(actor, tgt)` | actor **centre** over tgt's mouth **and** actor bottom clear of tgt's rim |
| `mouth_over(actor, tgt)` | actor's **mouth point** (centre + half resting height along body z, t0-sign-corrected) over tgt's mouth, same rim clearance — where the contents would land, not where the body is |
| `released()` | `1 - closedness`, soft |
| `settled(actor, n)` | finite-difference speed below `eps` for `n` consecutive steps |

### 3.0 Residual closures — the soft channel

Every `soft_*` primitive is built the same way: express the work left to do as a **metric
residual** in metres, zero once the sub-goal is met, then close it:

```
closure(residual) = clip(1 - residual / scale, 0, 1)
```

Four rules, each of which was learned by getting it wrong and catching it at the frame gate:

1. **The residual must vanish exactly where the strict predicate saturates, not earlier.**
   A residual that bottoms out sooner encodes an *easier* goal. `soft_in_half` vanishing at
   the table midline rather than 3 cm past it scored `droid4/gr00t` 1.000 against a strict
   terminal peak of 0.41.
2. **Approach and goal terms normalize differently.** Approach stages (`soft_reach`,
   `soft_transport`) divide by the residual at `t0` — progress along a journey. Goal stages
   divide by a fixed shell (`GOAL_RAMP = 0.08 m`, `CONTAIN_RAMP = 0.06 m`), because a goal
   term must answer "is the condition met", not "how far have we come". Using a `t0`
   normalizer on a goal term re-earns credit `transport` already paid: a duck 2 cm *outside*
   the pot mouth read 0.92 on `inside` (`droid291`, strict `inside` = 0.000).
3. **Never sum residuals of different scales into one closure.** Normalized against a 20 cm
   approach, the final 1.5 cm of sinking into a bowl is worth 6% of the curve. Each
   sub-residual gets its own scale, then they are combined.
4. **Use a product, not a soft minimum, when a sub-term is trivially satisfied.** Anything
   resting on the table beside a taller bowl is already "below the rim", so that term sits
   at 1.0 from `t0`; a soft minimum lets it prop the whole curve up. `soft_inside` read
   0.836 for `droid2/gr00t`, whose object never entered the bowl.

`soft_and` (a weighted power mean, `p = -2`) is the default conjunction elsewhere: a product
of four terms at 0.7 gives 0.24, indistinguishable from failure and with a vanishing
gradient, where the soft minimum reads 0.7 — "close on every count" — while remaining
zero-absorbing.

### 3.1 `inside` — real containment, not hovering

```
inside = xy_within(actor_center, recv_footprint) * below(actor_bottom, recv_rim_top)
```

`recv_rim_top` is the receptacle's bbox max-z. Requiring the actor's **bottom** to be below
the rim is what distinguishes "in the bowl" from "held 10 cm above the bowl", which the XY
test alone cannot do. Note §1.3.2: a tilted actor's AABB inflates, so `xy_within` uses the
bbox **centre**, not its corners.

### 3.2 `grasp` — the weakest primitive

With no contact data, grasp is the product of three necessary conditions:

```
grasp = proximity * closed * consistency
  proximity   : TCP within (object half-diagonal + margin) of the actor centre
  closed      : csig(gripper_closedness, 0.08 -> 0.20)   # "not fully open"
  consistency : 1 - moved * (1 - follows), where `moved` is how far the TCP travelled
                over a 15-step window and `follows` combines the cosine similarity of
                the TCP and actor displacements with their magnitude ratio
```

`consistency` is deliberately one-sided: it is 1 while the gripper is stationary (no
evidence either way) and only penalizes the case where the gripper travels but the object
does not follow. A two-sided version would erase a stationary held object.

`closed` asks only that the gripper is not fully open (`GRIP_LO = 0.08`,
`GRIP_HI = 0.20`), because a wide actor physically holds the fingers apart: droid7's
13.6 cm cup pins closedness at 0.232 for the whole grasp, and the earlier
`0.15 → 0.45` band scored a wrist-verified pick-up (stock0804/galaxea, 10.8 cm rise,
TCP tracking throughout) as `held = 0.18`. The push/drag discrimination this term never
provided lives in `proximity * consistency` and in the review gate. `droid7` sweeps the
floor (`0.02–0.25`).

This **cannot distinguish a grasp from a push or a drag** — an object shoved across the
table co-moves with the gripper just as well as a held one. That is why every
grasp-bearing stage is subject to wrist-camera review (§5).

### 3.3 `on_surface` — anchored to the actor's rest height, not the fitted plane

`on_surface` tests `bottom(actor) − rest_bottom(actor)` against a `±tol` band
(`tol = 0.012`), exactly parallel to `lift`. It deliberately does **not** use
`surface.top_z`: the plane fit carries a per-batch vertical bias. In the stock0804 batch
(improved-nyx / zero-delay sim) objects rest **9–36 mm above the fitted plane in 14 of 21
scenes** (old batch: ≈ 0 mm), so a `top_z`-anchored band was capped below 1.0 at `t0`,
before the robot moved — droid41's tape, relocated 36 cm right and fully settled, could
never score above 0.634 and both otherwise-perfect episodes were denied success.

Known limitation, accepted: an instruction that moves an actor from a *raised* start
(a mat, a box) down onto the table would need an explicit anchor, since `rest_bottom`
remembers the raised height. No task in this suite does that; `place_near_region` already
handles the converse case with `require_surface=False`.

One file per scene, `tasks/<scene>.py`, exporting `TASK: TaskSpec`. It declares the object
resolution (by **index**, with the lexical justification recorded, because the instruction
wording rarely matches the label — `"green brick"` → `green cylinder`, `"the bowl"` →
`black bowl`), the stage list with weights, and the terminal stage.

Thresholds are derived from the actor's own t0 bbox rather than absolute constants, so a
spec transfers to a rescaled scene.

### 4.1 Spatial relations — the binding conventions

Every spatial word in an instruction resolves through this section. These are **project
decisions, not derivations**: they are what the scores in this repo mean, and a spec that
silently uses a different reading is a bug even if it looks reasonable.

#### 4.1.1 The frame is the robot's, and direction words are literal

The world frame is **x-forward, y-left, z-up** (§1.2). Direction words are taken *literally
in that frame* — not from the camera's point of view, not from the table's own axes, not
from the viewer of the video.

| word | unit vector | `evalkit.primitives.DIRECTIONS` |
|---|---|---|
| **`left`** | **`+y`** | `[0, 1, 0]` |
| **`right`** | **`-y`** | `[0, -1, 0]` |
| `forward` (away from the robot) | `+x` | `[1, 0, 0]` |
| `back` (toward the robot) | `-x` | `[-1, 0, 0]` |
| `up` | `+z` | `[0, 0, 1]` |
| `down` | `-z` | `[0, 0, -1]` |

> **The one that bites: `left` is `+y`, `right` is `-y`.** The main camera looks back
> toward the robot, so **on screen, "right" appears on the left of the frame**. Never
> re-derive a direction by eyeballing a video frame; check the sign against
> `DIRECTIONS`, and let the `overlay_*` figure (Step 6 of the skill) confirm the shaded
> half-plane sits where the instruction means.

Scenes affected: `droid4` (right), `droid17` (left), `droid37` (left), `droid41` (right),
`droid45` (right).

#### 4.1.2 Direction words ignore table yaw; footprint tests do not

Direction words are **robot-frame regardless of how the table is rotated**. `in_half`
therefore splits the surface's **world-axis-aligned envelope** (`Surface.bounds_xy`),
picking the dominant axis of the direction vector and its sign.

Containment tests are the opposite: "is it still on the table" is a property of the table,
so `within_footprint` / `on_surface` use `Surface.clearance_xy` in the surface's own
`(u, v)` basis (§1.4). `droid8`, `droid820`, `droid980` are yawed ~78–100°, and mixing
these two up puts the goal line across the wrong edge.

> Rule: **direction ⇒ `bounds_xy` (world envelope). Containment ⇒ `clearance_xy` (u,v
> rectangle).** Never the other way round.

#### 4.1.3 Relative vs absolute readings — a directional instruction is a disjunction

English mixes two incompatible meanings of the same phrase:

| reading | means | primitive | anchor |
|---|---|---|---|
| **relative** | "move it 15 cm further left *than it was*" | `moved_toward(actor, dir, d)` | the actor's **t0 centre** (`rest_center`) |
| **absolute** | "put it on the left *side of the table*" | `in_half(actor, dir, frac)` | the **table's midline**, offset by `frac` of the half-width |

Wording rarely disambiguates, and both are legitimate solutions a human would accept, so
the `relocate` archetype scores **`any_of(moved_toward, in_half)`** and takes whichever the
episode satisfies. An object already sitting far left satisfies the absolute reading at t0
and must still be *moved*; an object dragged 20 cm left but still right of centre satisfies
the relative one. Both count.

Per-scene tuning is the `half_fraction`, chosen from where the actor starts:
`droid4` 0.15 (starts near the midline), `droid37` 0.25, `droid41` 0.10.
`droid17` is the exception that uses `in_half` **alone** — its wording ("put it on the left
**side of the table**", starting at y = −0.215) is unambiguously absolute.

#### 4.1.4 Vague magnitudes are judgement calls, and must carry a `SWEEP`

"To the left", "close to", "slightly" fix no number. Standing rule (§ skill Step 3.6): pick
a **generous** value — a policy that visibly does the right thing must not fail on a
centimetre — and expose the choice as `build(value)` + `SWEEP` so the sweep panel shows
whether the verdict is robust.

| word | value in this suite | scenes |
|---|---|---|
| "to the left/right" (bare) | **0.15 m** displacement | `droid4`, `droid37`, `droid41` |
| "slightly" | **0.06 m** | `droid45` |
| "close to" / "near" | **0.15 m** centre distance | `droid34` |
| fraction into a named half | **0.20** | `droid17` |

This generosity **stops at the goal itself**: `settled`, containment depth, and the 2 s
hold are not judgement calls and are never loosened (§2.4).

#### 4.1.5 The topological relations

These are not directions; they are contact/containment predicates with fixed meanings.

| phrase | primitive | what makes it true | the failure it exists to prevent |
|---|---|---|---|
| "in / into X" | `inside(a, X)` | centre within X's XY footprint **and** actor **bottom** below X's rim top | "held 10 cm above the bowl" reading as inside |
| "on / on top of X" | `on_top(a, X, min_overlap)` | XY overlap fraction **and** bottom within a band of X's top | hovering, and adjacency counted as stacked |
| "stack A on B" | `stack_pair` | on-top **or** nested (`droid302`'s bowls nest) | a physically correct nest scored as failure |
| "on the table" | `on_surface(a)` | bottom within a band of its own `rest_bottom` (§3.3) | the fitted plane's per-batch bias failing a settled placement |
| "close to / near X" | `near(a, X, d)` | horizontal centre distance under `d` | — |
| "close to <background thing>" | `near_region(a, x_range, y_range, d)` | horizontal distance to a **static world rectangle** | a referent that is scene geometry, not an object |
| "pour into X" | `above(a, X)` then `mouth_over(a, X) & tilted(a, deg)` | carried over X still level, **then** tilted with the mouth aimed into X, in that order | a cup knocked over early and merely carried past (§ skill Step 7); a cup tilted with its opening facing *away* from X while its centre hovers over it |

Two standing cautions, both from §1.3.2: the actor's AABB **inflates as it rotates**, so
every XY containment test uses the bbox **centre**, never its corners; and vertical
relations are measured against **per-object resting z at t0** (`rest_bottom`), never
`table_top_z`, because 4 scenes rest objects on mats, boxes or plates.

#### 4.1.6 A spatial referent need not be an object

`droid34`'s "sheet" is a white cloth over the −y side of the table: visible in every frame,
present in no object list. Such a referent is entered as a **static world rectangle** and
scored with `near_region`, its extent read off two independent signals — what the fitted
operation surface does *not* cover, and where objects that are not on the bare table rest.
The rule is: **look at a frame before concluding a referent does not exist.** (Contrast
`droid26`'s marker, which genuinely is absent — that scene gets no spec at all.)

### 4.2 Multi-variant instructions — when one instruction has several right answers

An instruction that admits several correct executions must **never** be collapsed to one
guess. Three distinct mechanisms, and picking the wrong one is a scoring error:

| the ambiguity | mechanism | semantics | scenes |
|---|---|---|---|
| **which object / which pairing** — irreducibly ambiguous | `TaskGroup(variants=...)` | score every reading, **keep the best** | `droid108`, `droid302`, `droid980` |
| **plural referent** — all of them are meant | `place_all_in` / `mean_of` | goal = **fraction** of sub-goals met, one equal step each; success only when **all** hold | `droid820` |
| **two readings of the same goal** — either satisfies it | `any_of(...)` inside one stage | soft max within a single curve | every `relocate` scene (§4.1.3) |

**`TaskGroup` selection rule.** `evaluate()` scores all variants and takes
`max` by `(success, trajectory_score)` — an outright success outranks a higher progress
score. The winning reading is reported as `Result.variant`, so a report always says *which*
answer was credited. All variants must declare the same `scene`; `objects` is the merge
across variants, and `proxy_success` is true if any variant is a proxy.

Variant counts are combinatorial and that is intended: `droid980`'s "stack 3 cups together"
enumerates all **6 permutations** of which cup is bottom/middle/top; `droid108` and
`droid302` enumerate both orderings of two.

> **The failure this prevents, and the failure it can cause.** `droid820` was first scored
> as a four-way `TaskGroup` over "which block is the lego" — that awarded a **full success
> for placing one brick of three**. The correct reading is a conjunction: the rubik's cube
> is not lego, the other three all are. So: **decide plural vs ambiguous before reaching
> for `TaskGroup`.** `max` over candidates is right only when exactly one candidate is
> genuinely the referent and the state cannot tell you which.

Anything that resolves the ambiguity **kills the variant**. Prefer, in order: the
`_target` filename suffix (`droid37`'s object 1); t0 geometry that makes a reading vacuous
(`droid34`'s metal bowl is *already* on the sheet, so it cannot be "the cup"); size
(`droid302`'s 14.4 cm vs 10.9 cm bowls); a confirmed user decision (`droid820`). Only
enumerate what survives.

### 4.3 Archetypes

| archetype | scenes |
|---|---|
| place-in-receptacle | `droid1034 droid2 droid138 droid291 droid35 droid820` |
| stack | `droid108 droid302 droid69 droid980` |
| pick-up only | `droid7 droid8` |
| directional relocate | `droid17 droid4 droid37 droid41 droid45` |
| place-on / place-near | `droid34` |
| pour | `droid1142 droid950` |
| tool-use scrub | `droid28` |

**Pour has no contents.** Neither `droid1142`'s "circular tokens" nor `droid950`'s
"something granular" exists as a simulated entity — the object lists contain only the cup,
the bowl and rigid distractors. Pour success is therefore necessarily a kinematic proxy
(source carried over the receptacle, then tilted past a threshold), and must be labelled as
such wherever it is reported.

---

## 5. Acceptance gate

A task spec is not accepted until it has been checked against pixels. **A render spans the
whole trajectory at a uniform rate**, so frame `f` shows step `round(f * T / n_frames)` and
probes are frame-accurate. Frame index equals step index only where a drop recorded one
frame per step (2000 frames, 2000 steps) — `stock-zero-delay-20260804` renders 624 frames
for ~2000 steps, so always go through `evalkit.camera.frame_map` rather than indexing the
video by step.

Applied in full to the scenes where state alone is ambiguous — every grasp-bearing stage,
every `inside`/`on_top` stage, and all of `droid28`, `droid1142`, `droid950`:

1. Score all ~9 episodes of the scene; rank them.
2. Probe episodes: **best, median, worst**.
3. Probe steps: first crossing of each stage's gate, plus `t=5`, `t=1999`, plus a uniform
   12-frame strip.
4. `ffmpeg` extracts those frames from `_main.mp4` and `_wrist.mp4`; `review.py` tiles them
   with step number and per-stage values burned in.
5. Read the sheets; answer the per-stage checklist (*at the step `grasp` fired, is the
   gripper holding the object or pushing it?*).
6. **Two-sided:** stages must fire correctly on the best episode (no false negatives) **and**
   the worst episode's peak-score frames must not look like success (no false positives).
7. Escalate to all 9 episodes if any check fails, if score spread < 0.1, or if two policies tie.
8. Any threshold edit re-runs the gate. Verdict lands in `tasks/<scene>.review.md`.

Remaining scenes get state-only checks: every episode loads and scores; scores are not
all-identical within a scene; zero-motion episodes score ~0.
