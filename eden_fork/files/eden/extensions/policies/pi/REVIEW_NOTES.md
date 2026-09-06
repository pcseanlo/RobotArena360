# Pi Policy Review Notes

Summary of the DROID fix, LIBERO axis-angle fix, and the new adapter layer.
All edits are contained under `eden/extensions/policies/pi/`.

## Files changed

1. **NEW** `eden/extensions/policies/pi/adapters.py`
2. **MODIFIED** `eden/extensions/policies/pi/setups.py`
3. (previous change, still in place) `eden/extensions/policies/pi/custom_terms/observations.py`
   — all pi obs terms renamed with `pi_` prefix to avoid a registry collision
   with `open_pi_zero`'s `ee_pose_in_base`.

Nothing under `eden/managers/` or `eden/envs/` was touched.

---

## 1. `adapters.py` (new)

Transport-agnostic adapter classes that convert a raw numpy action array into
Eden's `{controller_name: torch.Tensor}` dict. The adapter is the symmetric
counterpart to the per-setup state packer: the packer serializes Eden state
for the server; the adapter deserializes the server's action back into Eden.

### `EEDeltaAdapter` — widowx_bridge, google_robot, libero

Input: 7-D `[dx, dy, dz, drx, dry, drz, gripper]`.

Parameters:
- `rotation`: `"euler"` or `"axis_angle"`. Libero uses `"axis_angle"` (robosuite
  OSC_POSE convention) and we convert to Euler so `DifferentialIKController`
  can consume it unchanged. Widowx/Google use `"euler"`.
- `gripper_mode`: `"binarize"`, `"sticky"`, `"passthrough"`.
  - `binarize` → threshold at 0.5, emit ±1 (widowx, libero).
  - `sticky` → fractal/google-robot 10-step latch.
- `gripper_sign_flip`: True for all current setups (server: `>0.5=open`;
  Eden `BinaryJointController`: `>0=close`).

**Review check:** The sticky-gripper state machine in
`EEDeltaAdapter._compute_gripper` preserves the behavior you had in
`GoogleRobotSetup._compute_gripper_value` — same `_prev_gripper = 1.0` init,
same `abs(relative) > 0.5` latch, same `>= sticky_repeats` release. I did
change the clear-condition from `== sticky_repeats` to `>= sticky_repeats`
for robustness; this should be equivalent in practice but please verify if
you care about bit-exact reproduction.

### `JointVelocityAdapter` — droid

Input: `(n_arm + 1,)` = 7 joint velocities in `[-1, 1]` + 1 gripper scalar.

Behavior:
- Clips velocities to `[-clip, clip]`.
- **Integrates velocities to joint-position targets client-side**:
  `target_pos = current_pos + dt * max_velocity * clip(v)`.
- Binarizes gripper: `raw > threshold → close_value`, else `open_value`.
- Emits `target_pos` as the arm controller output and a broadcast gripper
  vector as the gripper controller output.

**Why client-side integration?** Eden doesn't ship a `JointVelocityController`
action term. Adding one would mean editing `eden/managers/terms/actions/joint_actions.py`
— flagged in Section 4 below as a recommended follow-up.

**Defaults to review:**
- `max_velocity=2.0` rad/s — a conservative Franka ceiling. Real DROID drivers
  un-normalize per-joint using their own calibration; for sim-in-the-loop
  this scalar is a reasonable starting point but you may want per-joint
  values for tighter tracking.
- `dt` resolved from `env.dt` at call time (≈ `decimation * sim_dt`). If your
  sim's decimation differs from the DROID control frequency (15 Hz), the
  integrated deltas will be the wrong size — easy to override via
  `JointVelocityAdapter(dt=1/15)` on a subclass.
- `gripper_close_pos` from `action_options(...)` still scales the gripper
  target inside `ImplicitPDController`, so the adapter can emit `{0.0, 1.0}`
  without knowing the joint range.

**Known limitation (documented in the adapter docstring):** integration errors
accumulate over long horizons. For `exec_horizon=4` @ ~15 Hz this should be
negligible but if you see drift, move to a proper velocity controller.

### `BimanualJointPositionAdapter` — aloha

Input: 14-D joint positions. Splits 7-7 into `left_arm_controller` /
`right_arm_controller`. No format changes from the previous implementation —
just extracted into a reusable class.

---

## 2. `setups.py` — migration + fixes

### Shape change in `SetupBase`

Removed the abstract `unpack_actions` from `SetupBase` and the abstract
`_compute_gripper_value` from `_EEDeltaBase`. The base now holds an `adapter`
attribute and `unpack_actions` delegates to it:

```python
def unpack_actions(self, raw_action):
    return self.adapter(raw_action, env=self.policy.env)
```

`reset()` delegates to `adapter.reset()`. Subclasses that want custom
unpacking can still override — the delegation is a default, not a lock-in.

### Per-setup changes

- `WidowxBridgeSetup` / `GoogleRobotSetup` — behavior unchanged, now configured
  via one-line `EEDeltaAdapter(...)` construction. Sticky-gripper constants
  preserved.
- `LiberoSetup` — **bug fix**: action rotation is now treated as axis-angle
  and converted to Euler before being fed to `DifferentialIKController`
  (previously it was fed as-is, which is only approximately correct for
  small rotations).
- `DroidSetup` — **bug fix**: velocities no longer go straight into
  `ImplicitPDController` as position targets. Gripper is now binarized and
  broadcast to `gripper_n_dofs`. Arm actions are clipped to `[-1, 1]`.
- `AlohaSetup` — no behavioral change, adapter-extracted only.

### `DroidSetup` config surface

Added class attributes so users can override per subclass without touching
adapter internals:
- `entity_name: str = "robot"`
- `arm_dofs_name: list[str] = [joint1..joint7]`
- `max_velocity: float = 2.0`
- `velocity_clip: float = 1.0`

The adapter's gripper broadcast dimension still reads from
`PiPolicy.gripper_n_dofs` (default 2), matching the previous surface.

---

## 3. Things I intentionally did **not** change

- `PiPolicy` class in `policy.py` — still a thin dispatcher; no new class
  attributes needed because adapter config lives on the setup.
- `OpenPiZeroPolicy` — unchanged. It uses a very similar EE-delta pattern
  and could migrate to `EEDeltaAdapter`, but that's out of scope here.
- Registry naming — already fixed in the earlier `pi_` prefix pass.
- Core action terms (`eden/managers/terms/actions/*`).

---

## 4. Follow-ups to consider

1. **Add `JointVelocityController` to Eden core** (`joint_actions.py`). The
   code for it is small — it subclasses `_JointPDControllerBase` and calls
   `self.entity.control_dofs_vel(self._processed_action, ...)` in
   `apply_actions`. Once available, `JointVelocityAdapter` can drop the
   integration path and emit raw velocities. The `# TODO` on line 481 of
   `joint_actions.py` already tracks this.

2. **Per-joint `max_velocity` for DROID.** The adapter already accepts a
   list; the default is a scalar 2.0. If you have DROID calibration data,
   pass e.g. `max_velocity=[2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61]`
   (Franka official limits).

3. **Aloha multi-camera support.** The reference pi0 Aloha policy expects
   up to 4 cameras (`cam_high`, `cam_low`, `cam_left_wrist`,
   `cam_right_wrist`). Current setup sends `cam_high` + optional
   `cam_left_wrist`. Missing cameras should still work because the server
   masks them, but adding the other two will give the model more signal.

## 5. 2026-04-26 follow-up: velocity controller migration

Follow-up #1 below is now closed.

`eden/managers/terms/actions/joint_actions.py` ships
`ImplicitVelocityController` (and `ExplicitVelocityController`).
`JointVelocityAdapter` gained a `mode` switch:

* `mode="velocity"` (new default) — emits un-normalized rad/s velocities
  directly, consumed by `ImplicitVelocityController`. Matches the real
  DROID driver, removes integration drift, and lets the same pi0-DROID
  checkpoint run against any Eden arm with a usable velocity actuator.
* `mode="position_integrate"` — original
  `target_pos = cur_pos + dt * v_scaled` path retained for arms without
  velocity control.

`DroidSetup.arm_controller_kind` (class attr, default `"velocity"`)
selects which adapter mode + Eden controller pair is used.
`DroidSetup.action_options()` accepts an `arm_controller_kind=` override
for one-off configurations.

The `dt` / decimation caveat from Section 1 is **not** obsolete in the default
mode — only its *form* changed. `position_integrate` gets the wrong per-step
delta when `env.dt != 1/15`; `velocity` gets the wrong *hold duration*, which is
the same error. A rad/s command held for one 20 ms control step covers 3.33x
less arc than one held for the 66.7 ms DROID period, so driving this adapter
directly from a bare 50 Hz env makes the arm crawl.

Rate is the **caller's** responsibility: the adapter passes rad/s through
unscaled by design, and nothing here inspects `env.dt` in `velocity` mode.
The `scene_gaussian_alignment` evaluator handles it correctly by running a
50 Hz plant with an independent 15.625 Hz policy clock (`PolicyActionClock`,
`action_period_s=0.064`) that holds each action across ~3.2 control steps, and
gates camera renders to action deadlines so the visual cadence matches training
too. Any new driver must do the equivalent.

## 6. 2026-08-04 follow-up: velocity tracking is gain-dependent

In `velocity` mode the Genesis velocity gain **is** the entity's `kd`
(Eden `set_dofs_kd` -> Genesis `set_dofs_kv`), so the arm's PD gains — fit for
*position* control — decide how well commanded rad/s are achieved.

Real DROID achieves only `k_real ~ 0.66-0.94` of commanded velocity (mean ~0.82),
fit from raw DROID RLDS.

Two sim measurements, which disagree — the second is the one to trust:

* **Open-loop probe** (`scene_gaussian_alignment/measure_velocity_tracking_gain.py`)
  gave `k_sim ~ 0.66-0.90`, suggesting sim matched the real robot. This is
  **misleading**: it commands from rest and averages over a single 64 ms hold, so
  the acceleration transient is baked into the ratio.
* **Closed-loop, from rollout telemetry** (`arm_joint_qvel` regressed on
  `arm_policy_target` in `*_sim_stats.npz`) gives `0.988-0.992` across every gain
  profile — Genesis tracks commanded velocity essentially **deadbeat**.

So the sim over-travels ~20% per commanded rad/s relative to the real robot, and
the effect is nearly independent of the gain profile (kd only shapes the
transient, not the steady state). If that gap needs closing, a per-joint
`action_scale` of roughly `k_real` (~0.66-0.94) is the lever — `action_scale`
accepts a 7-vector for exactly this. It has **not** been validated against task
outcomes yet, so it stays at `1.0` by default.

---

4. **Smoke test path.** Once you've got a live pi0 server:
   - `python -c "from eden.extensions.policies.pi.setups import SETUP_REGISTRY; print(sorted(SETUP_REGISTRY))"`
     should print `['aloha', 'droid', 'google_robot', 'libero', 'widowx_bridge']`.
   - For droid, spot-check that `unpack_actions` returns a sensible joint
     target by feeding a zero-velocity action and confirming the arm
     controller output equals the current joint positions (integration of 0
     over any `dt` is 0 — a good invariant test).
   - For libero, feed `raw_action = [0, 0, 0, 0, 0, math.pi, 0]` and
     confirm the adapter emits `rpy ≈ [0, 0, π]` (axis-angle `(0,0,π)`
     → Euler-z `π`).
