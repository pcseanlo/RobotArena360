# Eden Simulation Stability Notes

These notes are for suppressing passive object trembling or vibration in Eden/Genesis scenes, especially when objects should sit still on a plane or operation-surface collider.

There is not one single "global damping factor" for the whole simulation. Stability usually comes from timestep, contact solver, contact friction, object mass, and collision geometry settings working together.

## Reconstructed object collision profile

Production evaluation uses `--object-collision-profile detailed`, restoring the
faster 5%/0.03 path. `auto` still inspects each source GLB without relying on
scene names, and `legacy` remains available for controlled coarse-collision A/B
runs. The coarse profile is not the production default because its droid41
rebuild was slower and it changed concave collision shapes.

This matters for objects such as rolls of tape: a fragmented annular scan can
produce many uneven convex contact faces, converting a small vertical impact
into rolling and sideways motion. The primary stability correction is default
object/table contact; Robotiq stiffness is restricted to its pad geoms.

All reconstructed objects are always dynamic. No distractor or receptacle is
stabilized by setting a fixed base or omitting its rigid entity, and the
evaluator has no language-driven fixed-object path.

Object placement distinguishes two clearances:

- `--object-support-clearance 0.0005` is the resting gap above a table.
- `--init-collision-clearance 0.005` is used to escape real background penetration.

Using the larger obstacle clearance as a resting gap makes objects fall onto
the table during warmup and can destabilize round or narrow-bottomed objects.

## `sim_dt`

`sim_dt` is the physics timestep. In `world_lab_evaluate_with_scene.py`, this is often set to `0.005` seconds.

Effects:

- Smaller `sim_dt` makes contacts more stable and can reduce vibration.
- Larger `sim_dt` is faster, but objects can jitter, bounce, or tunnel.
- For trembling objects, try `0.002` or `0.003`.

## `sim_substeps`

`sim_substeps` splits each physics step into smaller internal solver steps.

The effective rigid timestep is:

```text
effective_dt = sim_dt / sim_substeps
```

Examples:

```text
sim_dt=0.005, sim_substeps=1 -> effective_dt=0.005
sim_dt=0.005, sim_substeps=2 -> effective_dt=0.0025
```

Effects:

- Higher substeps usually help contact stability a lot.
- Keeping `decimation` unchanged preserves the policy/control frequency.
- More substeps cost more compute.

This is usually the first thing to try: `sim_substeps=2`.

## `decimation`

`decimation` controls how often the policy acts relative to physics.

```text
control_dt = sim_dt * decimation
control_hz = 1 / control_dt
```

Effects:

- Changing `decimation` changes the policy command rate.
- It does not directly damp object trembling.
- If the goal is only more stable physics, adjust `sim_substeps` first rather than `decimation`.

## `noslip_iterations`

`noslip_iterations` enables a post-processing solver to suppress contact slip and drift. Eden's default is `0`.

Effects:

- Higher values reduce tiny contact sliding and creeping.
- This is very relevant for objects resting on planes or operation surfaces.
- Eden's comments recommend `5` for manipulation tasks when slip or drift is a problem.

Good first value:

```text
noslip_iterations=5
```

## Solver Iterations And Tolerances

These settings control how hard the contact and constraint solver works to converge.

### `iterations`

Main contact/constraint solver iterations. Eden's default is `50`.

Effects:

- More iterations let the solver converge better.
- This can reduce jitter from unresolved contacts.
- More iterations cost more compute.

Try:

```text
iterations=100
```

### `tolerance`

Main solver convergence tolerance. Eden's default is `1e-5`.

Effects:

- Smaller tolerance asks the solver to solve more accurately.
- It can improve contact stability.
- Too small may cost time without visible benefit.

Try:

```text
tolerance=1e-6
```

### `ls_iterations`

Line-search iterations for the solver. Eden's default is `50`.

Effects:

- More line-search iterations can help hard contact cases converge.
- This is useful when objects tremble because contact impulses oscillate.

Try:

```text
ls_iterations=100
```

### `ls_tolerance`

Line-search tolerance. Eden's default is `1e-2`.

Effects:

- Smaller values can make line search more precise.
- This may help jittery contacts, but it is usually less important than timestep, substeps, and no-slip.

Try:

```text
ls_tolerance=1e-3
```

## `use_hibernation`

`use_hibernation` lets settled rigid bodies go to sleep. Eden's default is `False`.

Effects:

- Can suppress small residual motion after objects come to rest.
- Useful for passive tabletop props.
- Possible downside: objects may resist waking up if thresholds are imperfect, though this is usually fine for passive objects.

Good value for passive-object trembling:

```text
use_hibernation=True
```

## `settle_steps`

`settle_steps` is not an Eden built-in in the current script. It means stepping the simulation for a short time before starting the policy rollout.

Effects:

- Lets objects drop into stable contact with the surface.
- Helps if objects start slightly intersecting or floating above the surface.
- After settling, save the settled scene as the reset state so future resets start from a stable configuration.

Good first values:

```text
settle_steps=50
settle_steps=100
```

## `global_sol_params`

Eden exposes:

```python
env.set_global_sol_params(...)
```

The parameter array has 7 values:

```text
(timeconst, dampratio, dmin, dmax, width, mid, power)
```

This is MuJoCo-style constraint softness and contact behavior.

High-level effects:

- `timeconst`: larger usually means softer and slower contact correction; too small can jitter.
- `dampratio`: larger adds more damping to constraint response.
- `dmin`, `dmax`, `width`, `mid`, `power`: shape how contact impedance changes with penetration and distance.

This is more experimental than timestep and solver settings. Touch it only after trying `sim_substeps`, `noslip_iterations`, `use_hibernation`, and solver iterations first.

Experimental starting point:

```text
0.02,2.0,0.001,0.5,0.001,0.5,2
```

## Object `mass`

Scene objects may default to `0.1` if no mass is provided.

Effects:

- Very light objects are easier to jitter.
- Very heavy objects can create large contact impulses.
- Bad mass relative to object size is a common cause of trembling.

For tabletop props, avoid extremely tiny masses like `0.001`. Values in the rough range `0.05` to `1.0` are often more reasonable, depending on object size.

## Object `friction`

Scene objects may default to `0.5` if no friction is provided.

Effects:

- Too low: objects slide or drift.
- Too high: contact can stick-slip and jitter.
- Eden notes that stable friction should be in the range `[1e-2, 5.0]`.

For resting objects, `0.5` to `1.0` is usually reasonable. If trembling looks like stick-slip, try lowering high friction values.

## `sdf_cell_size`

The large scene collider uses `RigidMaterialOptions(sdf_cell_size=...)`. In the evaluation script the default CLI value is `0.05`.

Effects:

- Smaller values produce finer collision fields and more accurate contact, but cost more memory and compute.
- Larger values produce rougher collision fields and can make contact surfaces uneven.
- If objects tremble because they are resting on a noisy GLB collision surface, this can matter.

For the current scene setup, clean fitted `operation_surface` boxes should ideally be the main resting collider, not the rough background GLB collider.

## Recommended Tuning Order

Try these in order:

1. Set `sim_substeps=2`.
2. Set `noslip_iterations=5`.
3. Set `use_hibernation=True`.
4. Add `settle_steps=50`.
5. Increase solver work with `iterations=100` and `ls_iterations=100`.
6. Experiment with `global_sol_params` only after the above.

The biggest likely win is reducing the effective rigid timestep and enabling no-slip contact correction.

## DROID evaluator profiles

The current Franka evaluator already uses `sim_dt=0.004`, four substeps, and
decimation 16, giving a 1 ms effective rigid timestep and a 64 ms control step.
Do not change policy decimation to address passive shaking.

For the fitted table and reconstructed objects, keep both contact profiles at
`default`. The Robotiq preset already stiffens only `.*pad` collision geoms.
Applying `droid-stiff` to an object affects every contact partner, including the
table, and can eject light decomposed meshes; it exists only for A/B diagnosis.

Use `--physics-diagnostic-steps 1250` for a five-second current-timing passive
run. The JSON summary passes only when post-warmup translation and rotation p95
are below 0.5 mm and 0.5 degrees, values stay finite, and fitted/background
support do not both exceed 0.05 N. If dual support is reported, enable
`--background-operation-surface-mask` on the next run.
