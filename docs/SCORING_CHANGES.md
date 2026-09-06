# v2 — revised scoring semantics and pour definition

A self-contained revision of the root `evalkit/` + `tasks/` suite. Everything here is a
copy of the root version with the deltas below applied; the root files are untouched, so
the two can be diffed directly (`diff -ru ../evalkit evalkit`, `diff -ru ../tasks tasks`).

Run exactly as the root version, but from this directory:

```bash
cd v2
python -m evalkit check all
python -m evalkit score all --csv out/leaderboard.csv
python -m evalkit viz droid1142
python -m evalkit review droid950
```

Data roots are absolute (`evalkit/paths.py`), so both versions read the same episodes;
artifacts land in `v2/out/`, never in the root `out/`.

## Reports

`out/scoring_workflow.pdf` (9 pages) — how a scoring function is crafted here, the
machinery that evaluates it, and the failure each design decision prevents. Sections:

1. The artifact and its contract
2. The mechanism — two channels, gating, temporal operators, the score formula, weights
3. **The vocabulary** — every term (strict/soft pairs), the combinators, every stage name,
   the archetype assembly chains, and the instruction→structure recognition lexicon
4. **Policy standings** — ranking, successes, and the per-episode distribution
5. The 8-step authoring workflow
6. Design decisions and the failure each prevents
7. What v2 changed · 8. Where this can still be wrong

```bash
cd v2 && PYTHONPATH=. python tools/make_workflow_report.py
```

Every constant, weight, stage and count in it is read from the live code and both
leaderboards at build time, so it cannot drift from the implementation — `§3` is generated
by introspecting `evalkit.primitives` and every `TaskSpec`, and the build **fails** if the
code gains a primitive the document does not list. Requires `out/leaderboard_full.csv`
(`python -m evalkit score all --csv out/leaderboard_full.csv`) for the cleanliness column.

Companion to the root `make_success_pdf.py`, which documents *what* each task's success
condition is; this one documents the *method and mechanism*.

## Deltas vs. the root version

### 1. Success ⇒ score = 1.0 (`evalkit/spec.py`, SPEC §2.3)

Previously success (strict terminal ≥ 0.9 held) and the score (soft weighted sum) were
fully decoupled: the 22 successful episodes scored 0.84–0.9998, because stages that are
deliberately *not* prerequisites (`lift` — pushing to the goal counts) subtract their
weight even from a perfect solution. droid17's successes capped at exactly 0.85.

Two changes:

- **Blend** — `score(t) = max(weighted soft sum, gated strict terminal)`. Holding the goal
  subsumes the route; `trailing_min` still requires persistence, so a one-frame
  fly-through gains nothing.
- **Clamp** — `trajectory_score = 1.0` exactly when success fires. Successes are ranked by
  `cleanliness` (SPEC §2.5), not residual score noise.

Verified on all 192 episodes: every success scores exactly 1.0; **no success verdict
changed**; among failures only the two pour scenes moved (see below).

### 2. Weight sums enforced (`evalkit/spec.py`)

`TaskSpec` now rejects stage weights that do not sum to 1.0 (was: any positive total,
silently renormalized). All 22 task files already complied; this makes it an invariant.

### 3. Precise pour (`evalkit/primitives.py`, `evalkit/archetypes.py`, SPEC §3/§4.1.5)

- New `mouth_over` / `soft_mouth_over`: the terminal `poured` stage now tests the source's
  **mouth point** (bbox centre + half resting height along the body z-axis, sign-corrected
  at t0) over the receptacle's opening. The old centre-based `above` could not distinguish
  a pour aimed into the bowl from a cup tilted with its opening facing away.
- New `soft_upright`: `carried_upright`'s soft channel previously reused the strict
  `upright` curve; it now has a true residual closure.
- Tilt thresholds unified: `TILT_DEG = 55.0` is the single shared default (was 60 in the
  primitives, 55 in the archetype, 50 in the tasks). Both pour task files keep 50° but now
  expose it as a `Sweep` (40–70°), like the other judgement-call thresholds.
- The `carried_upright` gating order (the droid1142 knocked-over-cup lesson) is unchanged.

Effect on scores: no pour episode succeeds before or after (all strict `poured` peaks were
and remain 0.0 — no policy ever performs the full pour); partial credit for the closest
attempts rose (e.g. droid950/pi/20260612_235059: 0.374 → 0.553) because `soft_upright`
now measures righting progress instead of thresholding it.

### 4. Rest-anchored `on_surface` (`evalkit/primitives.py`, SPEC §3.3)

`on_surface`/`soft_on_surface` now band the actor's underside against its own
`rest_bottom` instead of the fitted `surface.top_z`, parallel to `lift`. The stock0804
batch (improved-nyx / zero-delay sim) rests objects 9–36 mm above the fitted plane in
14/21 scenes, so the `top_z` band was capped below 1.0 at t0 — droid41's fully relocated,
settled tape could never exceed strict `placed = 0.634`. Effect: droid41 galaxea and
molmoact2 (stock0804) flip to success; every other episode's score is unchanged to three
decimals, and no old-batch verdict changes.

### 5. Grasp closedness floor (`evalkit/primitives.py`, `tasks/droid7.py`, SPEC §3.2)

`grasp`'s closedness term is now `csig(closedness, GRIP_LO=0.08, GRIP_HI=0.20)` ("not
fully open"; was `0.15 → 0.45`). A wide actor holds the fingers apart: droid7's 13.6 cm
cup pins closedness at 0.232, and the old band scored a wrist-verified 10.8 cm pick-up
(stock0804/galaxea) as `held = 0.18`. Push/drag discrimination stays with the proximity ×
co-movement terms and the wrist gate. `pick_up` exposes the floor; droid7 sweeps it
(0.02–0.25) while droid8 keeps the lift-height sweep. Effect: droid7 galaxea (stock0804)
flips to success; droid8's true negatives and all old-batch verdicts are unchanged.

### 6. Housekeeping

- `archetypes.py` module docstring no longer claims every terminal conjoins `settled`
  (pour's cannot — the source is in motion; it guards via gating + the hold window).
- `tasks/droid980.py` note fixed to match its code (second stack pair weight 0.27, not 0.25).
- `SPEC.md` §2.3, §3, §4.1.5 updated to the new formulas and the pour redefinition.
