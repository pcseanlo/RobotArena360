"""Task specification and evaluation. See SPEC.md section 2 for the semantics.

A ``TaskSpec`` declares stages with weights and prerequisites; :func:`evaluate` turns an
episode into gated stage curves, a score curve, a trajectory score and a success flag.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import curves as C
from . import geom as G
from .loader import Episode
from .primitives import Ctx, Curve
from .scene import SceneMeta, load_scene

SUCCESS_TAU = 0.9
SUCCESS_HOLD_STEPS = 30  # ~2s at dt=0.065

#: Floor on the soft chain's prerequisite gate. A hard gate zeroes the terminal stage in
#: 125 of 192 episodes, which discards all partial credit for a placement that very nearly
#: worked but never established a clean grasp. The strict chain keeps its hard gate.
SOFT_GATE_FLOOR = 0.25

#: Smoothing window on the soft curves, ~1.1 s at dt=0.065.
#:
#: The residual signals inherit discontinuities from the state itself: ``object_bbox`` can
#: shift by centimetres between consecutive steps, which moves a bare ``lift`` term by a
#: full 1.0 in one 65 ms step. That is a defect in the measurement, not progress the policy
#: made, so the *progress estimate* is smoothed. The strict chain is deliberately left
#: unsmoothed — it decides success and must stay exactly as reviewed.
#:
#: Swept over 9/13/17/25: p95 per-step jump falls 0.073 -> 0.052 -> 0.047 -> 0.034 while the
#: mean score moves by 0.003 and the lowest successful episode's score does not move at all,
#: so the verdicts are not being decided by this constant.
SOFT_SMOOTH_WINDOW = 17


@dataclass(frozen=True)
class Stage:
    """One step of the task, scored on two channels (SPEC 2.3).

    ``curve``
        The **strict** predicate. Drives prerequisite gating and, at the terminal stage,
        the success verdict. Never softened, so success is stable by construction.
    ``soft``
        The **continuous** counterpart, used only for the score. Defaults to ``curve``
        when a stage has no meaningful residual formulation (the reach milestones), which
        is safe because L3 gives those stages very little weight.
    """

    name: str
    curve: Curve
    weight: float = 1.0
    requires: tuple[str, ...] = ()
    soft: Curve | None = None

    def __post_init__(self) -> None:
        if self.weight < 0:
            raise ValueError(f"stage {self.name!r}: negative weight")

    @property
    def score_curve(self) -> Curve:
        return self.soft if self.soft is not None else self.curve


@dataclass(frozen=True)
class TaskSpec:
    """Everything needed to score one scene.

    ``objects`` records the resolution from instruction wording to npz object index, with
    a justification, because the two rarely match verbatim (SPEC 4).
    """

    scene: str
    instruction: str
    objects: dict[str, int]
    stages: tuple[Stage, ...]
    terminal: str
    notes: str = ""
    success_tau: float = SUCCESS_TAU
    success_hold_steps: int = SUCCESS_HOLD_STEPS
    #: Set when success can only be a kinematic proxy (e.g. pour, where the poured
    #: contents are not simulated at all). Reported alongside every score.
    proxy_success: bool = False

    def __post_init__(self) -> None:
        names = [s.name for s in self.stages]
        if len(names) != len(set(names)):
            raise ValueError(f"{self.scene}: duplicate stage names in {names}")
        if self.terminal not in names:
            raise ValueError(f"{self.scene}: terminal {self.terminal!r} is not a stage")
        for stage in self.stages:
            for req in stage.requires:
                if req not in names:
                    raise ValueError(f"{self.scene}: stage {stage.name!r} requires unknown {req!r}")
                if names.index(req) >= names.index(stage.name):
                    raise ValueError(
                        f"{self.scene}: stage {stage.name!r} requires {req!r}, which is not earlier"
                    )
        total = sum(s.weight for s in self.stages)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"{self.scene}: stage weights sum to {total:.6f}, not 1.0 — the score is a"
                " convex combination of stages (SPEC 2.3)"
            )

    @property
    def stage_names(self) -> list[str]:
        return [s.name for s in self.stages]

    def normalized_weights(self) -> dict[str, float]:
        """Weights rescaled to sum to 1 — a no-op safety net now that ``__post_init__``
        rejects any spec whose declared weights do not already sum to 1.0 (SPEC 2.3)."""
        total = sum(s.weight for s in self.stages)
        return {s.name: s.weight / total for s in self.stages}


@dataclass(frozen=True)
class Sweep:
    """A threshold worth testing the sensitivity of.

    Declared by task modules whose key number is a judgement call rather than a
    measurement — "close to", "to the left", "pick up" all have to be turned into a
    distance, and nothing in the data says which. Sweeping it shows whether the verdict is
    stable across a reasonable range or is being decided by the choice itself.
    """

    label: str  # axis label, e.g. "relocate distance (m)"
    values: tuple[float, ...]
    default: float
    build: object  # (value) -> TaskSpec

    def __post_init__(self) -> None:
        if self.default not in self.values:
            raise ValueError(f"sweep default {self.default} is not among the swept values")


@dataclass(frozen=True)
class TaskGroup:
    """Several readings of one instruction; the episode is scored by its best.

    Some instructions are irreducibly ambiguous about *which* object or *which* pairing is
    meant — "put lego into a bowl" with three candidate blocks on the table, or "stack 3
    cups together", where any cup may end up on any other. Rather than guess one reading
    and mark every other solution a failure, the spec enumerates the admissible readings
    and the episode takes the maximum.
    """

    scene: str
    instruction: str
    variants: tuple[TaskSpec, ...]
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.variants:
            raise ValueError(f"{self.scene}: TaskGroup needs at least one variant")
        for v in self.variants:
            if v.scene != self.scene:
                raise ValueError(f"{self.scene}: variant declares scene {v.scene!r}")

    @property
    def objects(self) -> dict[str, int]:
        merged: dict[str, int] = {}
        for v in self.variants:
            merged.update(v.objects)
        return merged

    @property
    def proxy_success(self) -> bool:
        return any(v.proxy_success for v in self.variants)


AnyTask = TaskSpec | TaskGroup


@dataclass
class Result:
    """Scored episode."""

    scene: str
    episode: str
    policy: str
    raw: dict[str, np.ndarray]
    gated: dict[str, np.ndarray]
    gates: dict[str, np.ndarray]
    score_curve: np.ndarray
    trajectory_score: float
    final_score: float
    success: bool
    success_step: int | None
    stage_peaks: dict[str, float]
    stage_first_reached: dict[str, int | None]
    diagnostics: dict[str, object] = field(default_factory=dict)
    proxy_success: bool = False
    #: Which reading of an ambiguous instruction won, for a :class:`TaskGroup`.
    variant: str | None = None
    #: Soft-channel curves, parallel to ``raw``/``gated``. The score is built from these.
    soft: dict[str, np.ndarray] = field(default_factory=dict)
    soft_gated: dict[str, np.ndarray] = field(default_factory=dict)
    #: ``max_t`` of the soft score curve — the pre-persistence value, kept for comparison.
    peak_score: float = 0.0
    #: Side-effect quality in [0,1], reported beside the score and never folded into it.
    cleanliness: float = 1.0


def evaluate(task: AnyTask, episode: Episode, meta: SceneMeta | None = None) -> Result:
    """Score one episode. Accepts a single spec or a group of alternative readings."""
    if isinstance(task, TaskGroup):
        meta = meta or load_scene(task.scene, episode.n_objects)
        scored = [(v, evaluate_spec(v, episode, meta)) for v in task.variants]
        # Prefer an outright success, then the highest progress score.
        variant, best = max(scored, key=lambda vr: (vr[1].success, vr[1].trajectory_score))
        best.variant = variant.notes or "|".join(f"{k}={v}" for k, v in variant.objects.items())
        return best
    return evaluate_spec(task, episode, meta)


def evaluate_spec(spec: TaskSpec, episode: Episode, meta: SceneMeta | None = None) -> Result:
    """Score one episode against one task spec."""
    meta = meta or load_scene(spec.scene, episode.n_objects)
    ctx = Ctx(ep=episode, meta=meta)
    weights = spec.normalized_weights()

    # --- strict chain: gating and the success verdict. Unchanged from the original. ---
    raw: dict[str, np.ndarray] = {}
    gated: dict[str, np.ndarray] = {}
    gates: dict[str, np.ndarray] = {}
    for stage in spec.stages:
        raw[stage.name] = stage.curve(ctx)
        if stage.requires:
            prereq = np.min([gated[r] for r in stage.requires], axis=0)
            gate = C.running_max(prereq)  # latching: a lost grasp does not erase transport
        else:
            gate = np.ones(ctx.T)
        gates[stage.name] = gate
        gated[stage.name] = raw[stage.name] * gate

    terminal = gated[spec.terminal]
    held = C.hold(terminal >= spec.success_tau, spec.success_hold_steps)
    success_step = int(np.argmax(held)) if bool(held.any()) else None

    # --- soft chain: the score only. Never consulted for success. ---
    soft: dict[str, np.ndarray] = {}
    soft_gated: dict[str, np.ndarray] = {}
    for stage in spec.stages:
        soft[stage.name] = C.smooth(stage.score_curve(ctx), SOFT_SMOOTH_WINDOW)
        if stage.requires:
            prereq = np.min([soft_gated[r] for r in stage.requires], axis=0)
            # Floored so that a weak prerequisite attenuates downstream credit instead of
            # erasing it: the object really did end up in the bowl, however it got there.
            gate = SOFT_GATE_FLOOR + (1.0 - SOFT_GATE_FLOOR) * C.running_max(prereq)
        else:
            gate = np.ones(ctx.T)
        soft_gated[stage.name] = soft[stage.name] * gate

    score_curve = np.sum([weights[n] * soft_gated[n] for n in spec.stage_names], axis=0)
    # Reaching the goal subsumes the route: the strict terminal floors the weighted sum, so
    # an episode that holds the goal is not left with a structural haircut for the optional
    # stages (``lift``) it legitimately skipped — a push to the goal is a solved task.
    # ``trailing_min`` below still demands persistence, so a one-frame fly-through cannot
    # cash this floor in (SPEC 2.3).
    score_curve = np.maximum(score_curve, terminal)
    # Same temporal operator as success, applied to the soft channel: credit has to be
    # sustained for the hold window rather than touched for a single frame (SPEC 2.3).
    sustained = C.trailing_min(score_curve, spec.success_hold_steps)

    diag = diagnostics(spec, episode, meta)

    return Result(
        scene=spec.scene,
        # "<run>_<epNN>": several episodes of one evaluator process share a run stamp,
        # so the ep token is part of the label (file names of videos/sheets use it).
        episode=f"{episode.id.run}_{episode.id.episode}",
        policy=episode.id.policy,
        raw=raw,
        gated=gated,
        gates=gates,
        score_curve=score_curve,
        # Success *is* the task done — the terminal condition held for the full window — so
        # the score says exactly that instead of docking skipped optional stages. Successful
        # episodes are ranked by ``cleanliness`` (SPEC 2.5), not by residual score noise.
        trajectory_score=1.0 if success_step is not None else float(np.max(sustained)),
        final_score=float(score_curve[-1]),
        success=success_step is not None,
        success_step=success_step,
        stage_peaks={n: float(np.max(gated[n])) for n in spec.stage_names},
        stage_first_reached={
            n: C.first_crossing(gated[n], spec.success_tau) for n in spec.stage_names
        },
        diagnostics=diag,
        proxy_success=spec.proxy_success,
        soft=soft,
        soft_gated=soft_gated,
        peak_score=float(np.max(score_curve)),
        cleanliness=cleanliness(diag),
    )


def cleanliness(diag: dict[str, object]) -> float:
    """Side-effect quality in ``[0,1]``, from the observations :func:`diagnostics` collects.

    Reported *beside* the progress score, never multiplied into it (SPEC 2.5). Progress and
    tidiness are different questions: folding them together would make a clean failure and
    a destructive success numerically comparable, which is exactly the confusion the split
    avoids. Useful as a tiebreaker on the leaderboard.
    """
    disturbed = diag.get("disturbed_objects") or []
    # Each bystander knocked about costs in proportion to how far it travelled, saturating
    # at 10 cm; three fully-displaced bystanders take this term to zero.
    bump = sum(min(float(d["displacement_m"]) / 0.10, 1.0) for d in disturbed)
    tidy = max(1.0 - bump / 3.0, 0.0)
    intact = 0.0 if (diag.get("off_surface") or {}) else 1.0
    thrash = 1.0 - float(C.csig(np.array([diag.get("arm_qvel_p95", 0.0)]), 1.0, 4.0)[0])
    return float(np.clip(0.5 * tidy + 0.3 * intact + 0.2 * thrash, 0.0, 1.0))


def diagnostics(spec: TaskSpec, episode: Episode, meta: SceneMeta) -> dict[str, object]:
    """Side-effect observations. Reported, never subtracted from the score (SPEC 2.5)."""
    targets = set(spec.objects.values())
    disturbed = []
    for i in range(episode.n_objects):
        if i in targets:
            continue
        travel = float(np.max(np.linalg.norm(episode.center(i) - episode.rest_center(i), axis=-1)))
        if travel > 0.02:
            disturbed.append({"index": i, "name": meta.by_index(i).name, "displacement_m": round(travel, 4)})

    off_surface = {}
    for label, i in spec.objects.items():
        c = episode.center(i)
        outside_xy = bool(np.any(~meta.surface.contains_xy(c)))
        fell = bool(np.any(episode.bottom(i) < meta.surface.top_z - 0.05))
        if outside_xy or fell:
            off_surface[label] = {"left_footprint": outside_xy, "below_surface": fell}

    return {
        "disturbed_objects": disturbed,
        "off_surface": off_surface,
        "arm_qvel_p95": round(float(np.percentile(np.abs(episode.arm_qvel), 95)), 4),
        "gripper_ever_closed": bool(np.any(episode.closedness > 0.45)),
        "target_max_displacement_m": {
            label: round(
                float(np.max(np.linalg.norm(episode.center(i) - episode.rest_center(i), axis=-1))), 4
            )
            for label, i in spec.objects.items()
        },
    }
