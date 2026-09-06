"""Stage predicates. Each returns a ``(T,)`` curve in ``[0,1]``. See SPEC.md section 3.

A primitive is a factory: it captures object indices and thresholds and returns a
:class:`Curve`, which is evaluated later against a concrete :class:`Ctx`. Thresholds
default to values derived from the actor's own t0 bounding box, so a spec survives a
rescaled scene.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import curves as C
from . import geom as G
from .loader import Episode
from .scene import SceneMeta
from .shapes import CONTEXT, GOAL, LIMIT, Circle, HalfPlane, HeightLine, Rect, Shape


@dataclass(frozen=True)
class Ctx:
    """Everything a primitive may look at."""

    ep: Episode
    meta: SceneMeta

    @property
    def T(self) -> int:
        return self.ep.T


class Curve:
    """A named, lazily-evaluated ``(T,)`` curve in ``[0,1]``.

    Two optional hooks let a curve be *inspected* as well as evaluated, so the pictures in
    the report are drawn from the same closure that computes the score and cannot drift
    from it:

    ``shapes_fn``
        ``(ctx, step) -> list[Shape]``: the world geometry this curve tests, at a step.
        Per-step because receptacles move — the bowl a block must land in is wherever the
        bowl is now.
    ``parts``
        the children of a combinator, so a conjunction can be taken apart again. A term
        that holds for most of an episode contributes nothing to a product; that is how
        the ``droid1142`` pour was being hacked, and it is only visible term by term.

    Both default to empty and nothing in the scoring path reads them.
    """

    def __init__(
        self,
        label: str,
        fn: Callable[[Ctx], np.ndarray],
        shapes_fn: Callable[[Ctx, int], list] | None = None,
        parts: tuple["Curve", ...] = (),
    ):
        self.label = label
        self._fn = fn
        self.shapes_fn = shapes_fn
        self.parts = parts

    def __call__(self, ctx: Ctx) -> np.ndarray:
        out = np.asarray(self._fn(ctx), dtype=float)
        if out.shape != (ctx.T,):
            raise ValueError(f"curve {self.label!r} returned shape {out.shape}, expected ({ctx.T},)")
        return np.clip(out, 0.0, 1.0)

    def __repr__(self) -> str:  # pragma: no cover - display only
        return f"Curve({self.label!r})"

    # Combinators. ``&`` is conjunction (product), ``|`` is disjunction (max).
    def __and__(self, other: "Curve") -> "Curve":
        return all_of(self, other)

    def __or__(self, other: "Curve") -> "Curve":
        return any_of(self, other)

    def __invert__(self) -> "Curve":
        return Curve(f"not({self.label})", lambda c: 1.0 - self(c))


def all_of(*cs: Curve) -> Curve:
    """Conjunction as a product: every condition must hold simultaneously."""
    label = " & ".join(c.label for c in cs)
    def fn(ctx: Ctx) -> np.ndarray:
        out = np.ones(ctx.T)
        for c in cs:
            out = out * c(ctx)
        return out
    return Curve(f"({label})", fn, parts=cs)


def any_of(*cs: Curve) -> Curve:
    """Disjunction as a max: several routes to the same goal (SPEC: multiple solutions)."""
    label = " | ".join(c.label for c in cs)
    return Curve(f"({label})", lambda ctx: np.max([c(ctx) for c in cs], axis=0), parts=cs)


def mean_of(*cs: Curve) -> Curve:
    """Fractional conjunction: the share of independent sub-goals currently met.

    For a plural instruction ("put *lego* into a bowl" with three lego blocks) neither
    ``all_of`` nor ``any_of`` is right — a product collapses to zero until the last object
    lands, and a max declares victory after the first. The mean gives one equal step of
    credit per sub-goal and still only reaches 1 when all of them hold.
    """
    label = " + ".join(c.label for c in cs)
    return Curve(f"mean({label})", lambda ctx: np.mean([c(ctx) for c in cs], axis=0), parts=cs)


#: Soft shell around a *goal* condition, in metres.
#:
#: Two different normalizations are in play, and mixing them up is the main way to get a
#: wrong soft score:
#:
#: * **Approach stages** (``soft_reach``, ``soft_transport``) normalize by the residual at
#:   ``t0`` — they measure progress along a journey whose length is whatever the scene
#:   happens to make it.
#: * **Goal stages** (everything used in a terminal stage) normalize by this fixed ramp
#:   instead. A goal term must answer "is the condition met", not "how far have we come":
#:   normalized against a 20 cm approach, a duck sitting 2 cm *outside* the pot mouth reads
#:   0.92 on "inside" (measured on ``droid291``, strict ``inside`` = 0.000 at that moment),
#:   because the goal term is re-earning credit the ``transport`` stage already paid for.
#:
#: At 8 cm this is still far softer than the strict tolerances it shadows (0.5-2 cm), so the
#: curve stays continuous without pretending a near miss is a placement.
#:
#: Swept over 0.05/0.08/0.12/0.18/0.25 m. The value trades resolution against fidelity —
#: episodes whose terminal curve is never partially satisfied fall 142 -> 109 -> 82 -> 74 ->
#: 65 of 192, while episodes where the soft channel claims the goal complete (>=0.95) but the
#: strict channel does not (<0.9) rise 0 -> 1 -> 3 -> 7 -> 9. Within-scene AUC against the
#: success flag stays 1.000 at *every* value, so no verdict is being decided by this
#: constant. 0.08 is the knee: the widest shell that still over-claims at most once.
GOAL_RAMP = 0.08

#: Soft shell around a *containment* test, in metres.
#:
#: Tighter than :data:`GOAL_RAMP` because "inside" is a topological fact rather than a
#: distance: a cup whose centre sits outside the bowl's mouth is not nearly-contained, it is
#: beside it. With the wider shell, a cup 4 mm outside the mouth read 0.95 on ``stacked``
#: while strict ``inside`` read 0.40 (``droid69/molmoact2``).
#:
#: Swept over 0.03/0.04/0.05/0.06/0.08 m: every value up to 0.06 over-claims zero times and
#: they differ by at most 1 percentage point of lattice clustering and 5 of 192 episodes'
#: terminal-curve occupancy, so the choice inside that range changes nothing. 0.08 is where
#: the ``droid69`` over-claim appears, so this sits at the top of the clean range.
CONTAIN_RAMP = 0.06


def soft_and(*cs: Curve, p: float = -2.0) -> Curve:
    """Conjunction as a weighted power mean — a *soft minimum* (SPEC 2.3, soft channel).

    ``all_of`` multiplies, which is right for a strict predicate but useless as a progress
    signal: four factors at 0.7 each give 0.24, indistinguishable from a failure, and the
    gradient vanishes. A power mean with ``p < 0`` reads ~0.7 for the same input — "close
    on every count" — while staying zero-absorbing, so a factor at 0 still cannot be
    ignored the way a mean would allow.
    """
    label = " &~ ".join(c.label for c in cs)

    def fn(ctx: Ctx) -> np.ndarray:
        xs = [np.clip(c(ctx), 1e-6, 1.0) for c in cs]
        return np.mean([x**p for x in xs], axis=0) ** (1.0 / p)

    return Curve(f"soft({label})", fn, parts=cs)


def residual(
    label: str,
    fn: Callable[[Ctx], np.ndarray],
    scale: float | None = None,
    min_scale: float = 0.02,
    shapes_fn: Callable[[Ctx, int], list] | None = None,
) -> Curve:
    """Wrap a metric residual (metres, >=0, zero at the sub-goal) as a closure curve.

    **The residual must reach zero exactly where the strict predicate saturates, not
    earlier.** A residual that bottoms out sooner is a *different, easier* goal, and the
    soft channel will report a task complete while the strict channel disagrees: measured
    on ``droid4``, a ``soft_in_half`` that vanished at the table midline instead of 3 cm
    past it scored 1.000 against a strict terminal peak of 0.41.

    ``scale`` overrides the per-episode normalizer, which otherwise defaults to the
    residual at ``t0``. Pass it when the residual does not start out large — a velocity
    excess starts at zero for an object at rest, so a ``t0`` normalizer would report the
    sub-goal as permanently met. ``min_scale`` floors the automatic normalizer for the same
    reason: an object that starts 5 mm short of its goal must not earn full credit for
    closing 5 mm.
    """

    def curve_fn(ctx: Ctx) -> np.ndarray:
        r = fn(ctx)
        initial = scale if scale is not None else max(
            float(np.maximum(r, 0.0)[min(ctx.ep.t0, r.size - 1)]), min_scale
        )
        return C.closure(r, initial=initial, t0=ctx.ep.t0)

    return Curve(label, curve_fn, shapes_fn=shapes_fn)


def constant(value: float) -> Curve:
    return Curve(f"const({value})", lambda ctx: np.full(ctx.T, float(value)))


def latch(c: Curve) -> Curve:
    """Once achieved, stays achieved. Use for goals that need not persist."""
    return Curve(f"latch({c.label})", lambda ctx: C.running_max(c(ctx)))


# --------------------------------------------------------------------- reaching


def approach(actor: int, near: float | None = None, far: float | None = None) -> Curve:
    """Gripper closing in on the actor. 1 when essentially touching."""

    def fn(ctx: Ctx) -> np.ndarray:
        r = ctx.ep.radius(actor)
        n = r + 0.03 if near is None else near
        f = r + 0.25 if far is None else far
        return C.prox(G.dist(ctx.ep.tcp, ctx.ep.center(actor)), n, f)

    return Curve(f"approach(obj{actor})", fn)


def soft_reach(actor: int) -> Curve:
    """Closure on the *best* TCP-to-surface gap achieved so far.

    ``approach`` saturates in 89% of episodes because its ``near`` bound (``r + 0.03``)
    leaves 3 cm of slack while its ramp spans 22 cm, so all the variation is crushed into
    the top of the range. The gap actually spans 0.11 to 10.1 object radii across this
    batch. Taking a running minimum makes it monotone, so a reach that was achieved and
    then abandoned still counts.
    """

    def fn(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        gap = G.dist(ep.tcp, ep.center(actor)) - ep.radius(actor)
        return C.running_min(np.maximum(gap, 0.0))

    return residual(f"soft_reach(obj{actor})", fn)


# ---------------------------------------------------------------------- grasping

# Closedness floor for grasp evidence. "Not fully open" rather than "substantially
# closed": a wide object (droid7's 13.6 cm cup) physically holds the fingers apart, so a
# genuine grasp can read closedness ~0.23. Discrimination against pushes and drags lives
# in the proximity and co-movement terms of :func:`grasp`, not here (SPEC 3.2), and every
# grasp-bearing stage remains subject to the wrist-camera gate (SPEC 5).
GRIP_LO = 0.08
GRIP_HI = 0.20


def closed(lo: float = 0.15, hi: float = 0.45) -> Curve:
    """Gripper aperture, as a closedness score."""
    return Curve("closed", lambda ctx: C.csig(ctx.ep.closedness, lo, hi))


def released(hi: float = 0.35, lo: float = 0.10) -> Curve:
    """Gripper opened again — needed to distinguish 'placed' from 'still holding'."""
    return Curve("released", lambda ctx: C.csig(ctx.ep.closedness, hi, lo))


def grasp(
    actor: int,
    window: int = 15,
    near: float | None = None,
    far: float | None = None,
    grip_lo: float = GRIP_LO,
    grip_hi: float = GRIP_HI,
) -> Curve:
    """Kinematic grasp evidence (SPEC 3.2).

    Product of TCP proximity, closedness, and a *co-movement consistency* term. The
    consistency term is deliberately one-sided: it is 1 while the gripper is stationary
    (no evidence either way) and only penalizes the case where the gripper travels but
    the object does not follow.

    The closedness term asks only that the gripper is *not fully open*
    (``GRIP_LO``/``GRIP_HI``): a wide actor keeps the fingers apart, so a real grasp can
    sit at low closedness — droid7's 13.6 cm cup (stock0804/galaxea) pinned it at 0.232
    while the cup hung 10 cm in the air.

    This cannot separate a grasp from a push or a drag. Every stage built on it is
    subject to the wrist-camera gate (SPEC 5).
    """

    def fn(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        r = ep.radius(actor)
        n = r + 0.02 if near is None else near
        f = r + 0.08 if far is None else far
        proximity = C.prox(G.dist(ep.tcp, ep.center(actor)), n, f)
        grip = C.csig(ep.closedness, grip_lo, grip_hi)

        d_tcp = G.windowed_delta(ep.tcp, window)
        d_obj = G.windowed_delta(ep.center(actor), window)
        tcp_moved = C.csig(np.linalg.norm(d_tcp, axis=-1), 0.005, 0.02)
        aligned = np.clip(G.cosine_similarity(d_tcp, d_obj), 0.0, 1.0)
        ratio = np.linalg.norm(d_obj, axis=-1) / np.clip(np.linalg.norm(d_tcp, axis=-1), 1e-6, None)
        follows = aligned * C.csig(ratio, 0.2, 0.6)
        consistency = 1.0 - tcp_moved * (1.0 - follows)

        return proximity * grip * consistency

    return Curve(f"grasp(obj{actor})", fn)


def engaged(actor: int, min_displacement: float = 0.02) -> Curve:
    """The actor is under robot control, by *either* route.

    Tasks usually admit more than one solution: the object can be picked up, or it can be
    pushed or dragged. Gating everything on :func:`grasp` would score a successful slide
    as a total failure, so prerequisite chains hang off this rather than off ``grasp``.
    """
    return any_of(grasp(actor), all_of(approach(actor), moved_at_all(actor, min_displacement)))


# ----------------------------------------------------------------------- lifting


def lift(actor: int, dz: float | None = None) -> Curve:
    """Rise of the actor's underside above its resting height at t0 (SPEC 1.4)."""

    def fn(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        target = dz if dz is not None else max(0.03, 0.6 * float(ep.rest_extent(actor)[2]))
        return C.ratio_sat(ep.bottom(actor) - ep.rest_bottom(actor), target)

    def shapes(ctx: Ctx, t: int) -> list[Shape]:
        ep = ctx.ep
        target = dz if dz is not None else max(0.03, 0.6 * float(ep.rest_extent(actor)[2]))
        c = ep.center(actor)[t]
        at = (float(c[0]), float(c[1]))
        # Measured from the object's own resting height, not the table: four scenes rest
        # their objects on mats or platforms (SPEC 1.4).
        return [
            HeightLine(label=f"rest height of obj{actor}", role=CONTEXT,
                       z=float(ep.rest_bottom(actor)), at_xy=at),
            HeightLine(label=f"lift target +{target * 100:.0f}cm", role=LIMIT,
                       z=float(ep.rest_bottom(actor) + target), at_xy=at),
        ]

    return Curve(f"lift(obj{actor})", fn, shapes_fn=shapes)


# --------------------------------------------------------------------- transport


def transport_xy(actor: int, target: int, near: float | None = None, far: float | None = None) -> Curve:
    """Horizontal closing between actor and target centres."""

    def fn(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        n = 0.5 * float(np.max(ep.rest_extent(target)[:2])) if near is None else near
        d = G.dist_xy(ep.center(actor), ep.center(target))
        f = max(float(d[ep.t0]), n + 0.05) if far is None else far
        return C.prox(d, n, f)

    return Curve(f"transport_xy(obj{actor}->obj{target})", fn)


def soft_transport(actor: int, target: int, near: float | None = None) -> Curve:
    """Closure on the horizontal gap between the actor and the target's footprint edge."""

    def fn(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        n = 0.5 * float(np.max(ep.rest_extent(target)[:2])) if near is None else near
        return np.maximum(G.dist_xy(ep.center(actor), ep.center(target)) - n, 0.0)

    return residual(f"soft_transport(obj{actor}->obj{target})", fn)


def soft_transport_to_point(actor: int, point_xy, near: float = 0.05) -> Curve:
    """Closure on the horizontal gap to a fixed world XY location."""
    p = np.asarray(point_xy, dtype=float)[:2]

    def fn(ctx: Ctx) -> np.ndarray:
        d = np.linalg.norm(ctx.ep.center(actor)[:, :2] - p, axis=-1)
        return np.maximum(d - near, 0.0)

    return residual(f"soft_transport_to({np.round(p, 3).tolist()})", fn)


def transport_to_point(actor: int, point_xy, near: float = 0.05, far: float | None = None) -> Curve:
    """Horizontal closing toward a fixed world XY location."""
    p = np.asarray(point_xy, dtype=float)[:2]

    def fn(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        d = np.linalg.norm(ep.center(actor)[:, :2] - p, axis=-1)
        f = max(float(d[ep.t0]), near + 0.05) if far is None else far
        return C.prox(d, near, f)

    return Curve(f"transport_to({np.round(p, 3).tolist()})", fn)


# -------------------------------------------------------------------- placement


def _inside_clearance_xy(ep, receptacle: int, center: np.ndarray, margin: float) -> np.ndarray:
    """(T,) signed distance from ``center`` to the receptacle's mouth wall, + when inside.

    The mouth is the **ellipse inscribed in the receptacle's world AABB**, not the AABB
    itself. Every "in" receptacle in this suite is round — bowl, cup, mug, pot, jug — and
    the axis-aligned box that bounds a circle reaches 1.41x the bowl radius at its corners,
    so a rectangle test calls the four corner regions "inside" when they are table.

    That is not hypothetical: droid820/gr00t-default/20260822_001259 was the scene's only
    success. Its third brick sat 0.117 m from the centre of a bowl whose inscribed radius is
    0.098 m — 19% *beyond the wall*, on the table — yet it cleared the rectangle by 4.9 mm,
    which is past where ``csig(-0.015, 0.005)`` saturates. Two bricks in, one beside, scored
    3/3. Reported from the rollout video by the user, and the flip is the whole verdict.

    Distances are reported along the ray from the receptacle centre, scaled to metres by the
    geometric-mean radius, so the ``csig`` band below keeps its metre-valued meaning.
    """
    recv = ep.object_bbox[:, receptacle]
    mid = 0.5 * (recv[:, 0, :2] + recv[:, 1, :2])
    half = np.maximum(0.5 * (recv[:, 1, :2] - recv[:, 0, :2]) - margin, 1e-4)
    offset = center[:, :2] - mid
    # ``norm`` is 1.0 exactly on the ellipse; < 1 inside, > 1 outside.
    norm = np.linalg.norm(offset / half, axis=-1)
    return (1.0 - norm) * np.sqrt(half[:, 0] * half[:, 1])


#: How far below the receptacle's own base the actor's underside may sit and still count as
#: contained, in metres. Not zero: both objects rest on the same table, the receptacle's base
#: and the actor's underside are each a bbox edge, and the fitted geometry disagrees by a few
#: millimetres. Anything further down is under the receptacle, not in it.
UNDER_TOL = 0.012


def inside(actor: int, receptacle: int, margin: float = 0.0, depth: float = 0.02) -> Curve:
    """Actor contained in the receptacle: centre inside its mouth, and *within* its walls.

    Three conditions, and the third is the one that makes this containment rather than
    proximity:

    ``over_mouth``
        the actor's bbox **centre** — not its AABB, which inflates when it tilts
        (SPEC 1.3.2) — inside the ellipse inscribed in the receptacle's mouth. See
        :func:`_inside_clearance_xy` for why the bounding *box* is too generous.
    ``below_rim``
        the actor's underside at least ``depth`` below the rim: what separates a placement
        from a hover.
    ``above_base``
        the actor's underside no more than :data:`UNDER_TOL` below the receptacle's own
        base. ``below_rim`` alone is a **one-sided** test — it is satisfied by anything
        lower than the rim, including an object sitting *under* the receptacle or below
        the table — and for a receptacle taller than the actor it is satisfied from t0 by
        everything on the table, which is exactly the case its own soft counterpart warns
        about. Containment is a band, not a ceiling.
    """

    def fn(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        recv = ep.object_bbox[:, receptacle]
        clearance = _inside_clearance_xy(ep, receptacle, ep.center(actor), margin)
        over_mouth = C.csig(clearance, -0.005, 0.010)
        below_rim = C.csig(recv[:, 1, 2] - ep.bottom(actor), 0.0, depth)
        above_base = C.csig(ep.bottom(actor) - recv[:, 0, 2], -0.030, -UNDER_TOL)
        return over_mouth * below_rim * above_base

    def shapes(ctx: Ctx, t: int) -> list[Shape]:
        recv = ctx.ep.object_bbox[t, receptacle]
        name = ctx.meta.by_index(receptacle).name
        mid = 0.5 * (recv[0, :2] + recv[1, :2])
        half = np.maximum(0.5 * (recv[1, :2] - recv[0, :2]) - margin, 1e-4)
        return [
            Circle(label=f"mouth of {name}", role=GOAL,
                   center=tuple(mid), radius=float(np.sqrt(half[0] * half[1])),
                   z=float(recv[1, 2])),
            HeightLine(label=f"rim {name} (actor must sink {depth * 100:.0f}cm below)",
                       role=LIMIT, z=float(recv[1, 2]), at_xy=tuple(mid)),
        ]

    return Curve(f"inside(obj{actor} in obj{receptacle})", fn, shapes_fn=shapes)


def soft_inside(actor: int, receptacle: int, margin: float = 0.0, depth: float = 0.02) -> Curve:
    """Closure on the work left to get the actor into the receptacle.

    Residual is the XY shortfall to the mouth plus the depth still to sink below the rim.
    The depth term is **signed against the rim**, not a height above it: an actor hovering
    over the mouth has closed its XY residual but still owes ``depth + its height above the
    rim``, so a fly-past cannot read as a placement. An unsigned "height above rim" term
    goes to zero at rim level and scores a hover as a success — measured as a real
    regression while prototyping (AUC 1.000 -> 0.984).

    Each residual is closed on **its own scale** and the two are then combined with
    :func:`soft_and`. Summing them into one closure lets the larger wash out the smaller:
    normalized against a 20 cm approach, the final 1.5 cm of sinking is worth 6% of the
    curve, and a duck balanced on the pot rim scored 0.94 on "inside" (measured on
    ``droid291``, whose strict ``inside`` was 0.000 at the same moment).
    """
    strict = inside(actor, receptacle, margin=margin, depth=depth)

    def xy(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        clearance = _inside_clearance_xy(ep, receptacle, ep.center(actor), margin)
        return np.maximum(0.005 - clearance, 0.0)

    def sink(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        recv = ep.object_bbox[:, receptacle]
        sunk = recv[:, 1, 2] - ep.bottom(actor)  # signed: negative while above the rim
        return np.maximum(depth - sunk, 0.0)

    def under(ctx: Ctx) -> np.ndarray:
        """How far the actor's underside sits below the receptacle's base, beyond tolerance.

        The strict channel's ``above_base`` needs a residual of its own, or the soft curve
        reports containment complete for an object under the receptacle while the strict
        one refuses — the exact inversion ``evalkit check`` exists to catch.
        """
        ep = ctx.ep
        floor = ep.object_bbox[:, receptacle, 0, 2] - UNDER_TOL
        return np.maximum(floor - ep.bottom(actor), 0.0)

    # A **product**, not soft_and. soft_and is optimistic by design ("close on every
    # count"), which is wrong here because the depth term is trivially satisfied: anything
    # resting on the table beside a taller bowl is already "below the rim", so that term
    # sits at 1.0 from t0 and soft_and lets it prop the whole curve up. Measured on
    # droid2/gr00t/20260612_013925, whose object never entered the bowl: soft_inside read
    # 0.836 and contributed a third of the episode's score. Containment needs *both*
    # conditions, and a product of two terms where one is 1.0 is exactly the other term.
    return Curve(
        f"soft_inside(obj{actor} in obj{receptacle})",
        all_of(
            residual(f"soft_inside_xy(obj{actor})", xy, scale=CONTAIN_RAMP),
            # Ramps over the last 5 cm of descent plus the depth itself, so there is a
            # gradient on the way down but full credit only once properly sunk.
            residual(f"soft_inside_depth(obj{actor})", sink, scale=depth + 0.05),
            residual(f"soft_inside_above_base(obj{actor})", under, scale=0.030),
        ),
        shapes_fn=strict.shapes_fn,
    )


def on_top(actor: int, support: int, tol: float | None = None, min_overlap: float = 0.4) -> Curve:
    """Actor resting on the support: footprint overlap plus contact-height agreement."""

    def fn(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        a = ep.object_bbox[:, actor]
        s = ep.object_bbox[:, support]
        t = tol if tol is not None else max(0.015, 0.3 * float(ep.rest_extent(actor)[2]))
        overlap = C.csig(G.xy_overlap_fraction(a, s), min_overlap * 0.5, min_overlap)
        gap = ep.bottom(actor) - s[:, 1, 2]
        height = C.band(gap, 0.0, t, soft=t)
        raised = C.csig(ep.bottom(actor) - ep.rest_bottom(actor), 0.0, 0.01)
        return overlap * height * raised

    def shapes(ctx: Ctx, t: int) -> list[Shape]:
        s = ctx.ep.object_bbox[t, support]
        name = ctx.meta.by_index(support).name
        return [
            Rect(label=f"top of {name} ({min_overlap:.0%} overlap needed)", role=GOAL,
                 lo=tuple(s[0, :2]), hi=tuple(s[1, :2]), z=float(s[1, 2])),
            HeightLine(label=f"{name} top surface", role=LIMIT, z=float(s[1, 2]),
                       at_xy=tuple((s[0, :2] + s[1, :2]) / 2)),
        ]

    return Curve(f"on_top(obj{actor} on obj{support})", fn, shapes_fn=shapes)


def soft_on_top(actor: int, support: int, tol: float | None = None, min_overlap: float = 0.4) -> Curve:
    """Closure on the work left to seat the actor on the support.

    Three sub-goals, each closed on its own scale then combined with :func:`soft_and`:
    footprint overlap, contact height, and the 1 cm rise off the actor's own rest height
    that stops an object merely sitting *beside* the support from counting.
    """
    strict = on_top(actor, support, tol=tol, min_overlap=min_overlap)

    def overlap(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        a, s = ep.object_bbox[:, actor], ep.object_bbox[:, support]
        return np.maximum(min_overlap - G.xy_overlap_fraction(a, s), 0.0)

    def height(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        s = ep.object_bbox[:, support]
        t = tol if tol is not None else max(0.015, 0.3 * float(ep.rest_extent(actor)[2]))
        return np.maximum(np.abs(ep.bottom(actor) - s[:, 1, 2]) - t, 0.0)

    def raised(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        return np.maximum(0.01 - (ep.bottom(actor) - ep.rest_bottom(actor)), 0.0)

    return Curve(
        f"soft_on_top(obj{actor} on obj{support})",
        soft_and(
            # Overlap is a fraction, not a length; normalizing by the requirement keeps it
            # on the same 0..1 footing as the two distance terms.
            residual(f"soft_on_top_overlap(obj{actor})", overlap, scale=min_overlap),
            residual(f"soft_on_top_height(obj{actor})", height, scale=GOAL_RAMP),
            residual(f"soft_on_top_raised(obj{actor})", raised, scale=0.01),
        ),
        shapes_fn=strict.shapes_fn,
    )


def soft_stack_pair(actor: int, support: int, min_overlap: float = 0.4) -> Curve:
    """Soft counterpart of :func:`stack_pair`: nearest of resting on or nesting inside."""
    return any_of(
        soft_on_top(actor, support, min_overlap=min_overlap), soft_inside(actor, support)
    )


def stack_pair(actor: int, support: int, min_overlap: float = 0.4) -> Curve:
    """Actor stacked on the support, by either resting on it or nesting inside it.

    Cups and bowls stack by nesting as often as by sitting on the rim, and the instruction
    ("stack two cups on each other") does not distinguish them.
    """
    return any_of(on_top(actor, support, min_overlap=min_overlap), inside(actor, support))


def on_surface(actor: int, tol: float = 0.012) -> Curve:
    """Actor's underside back down at its own resting height.

    Anchored to the actor's ``rest_bottom`` rather than the fitted ``surface.top_z``, for
    the same reason :func:`lift` is: the plane fit carries a per-scene bias (the stock0804
    batch rests objects 9–36 mm above the fitted plane in 14 of 21 scenes), and a
    ``top_z`` band was then capped below 1.0 at ``t0`` before anything moved — droid41's
    correctly relocated tape could never score above 0.634. The known limitation: an
    instruction that moves an actor from a raised start down onto the table would need an
    explicit anchor; no task in this suite does.
    """

    def fn(ctx: Ctx) -> np.ndarray:
        return C.band(ctx.ep.bottom(actor) - ctx.ep.rest_bottom(actor), 0.0, tol, soft=tol)

    def shapes(ctx: Ctx, t: int) -> list[Shape]:
        c = ctx.ep.center(actor)[t]
        return [HeightLine(label="back down at its resting height", role=LIMIT,
                           z=float(ctx.ep.rest_bottom(actor)), at_xy=(float(c[0]), float(c[1])))]

    return Curve(f"on_surface(obj{actor})", fn, shapes_fn=shapes)


def within_footprint(actor: int, margin: float = 0.0) -> Curve:
    """Actor's centre still over the fitted operation surface."""

    def fn(ctx: Ctx) -> np.ndarray:
        clearance = ctx.meta.surface.clearance_xy(ctx.ep.center(actor)) - margin
        return C.csig(clearance, -0.02, 0.01)

    return Curve(f"within_footprint(obj{actor})", fn)


def soft_on_surface(actor: int, tol: float = 0.012, scale: float = GOAL_RAMP) -> Curve:
    """Closure on the height error between the actor's underside and its resting height.

    Anchored to ``rest_bottom`` like the strict channel (see :func:`on_surface`).
    Normalized by an explicit ``scale`` rather than by ``t0``: the actor *starts* on the
    table, so its ``t0`` residual is zero and a per-episode normalizer would report the
    sub-goal as permanently met.
    """
    strict = on_surface(actor, tol=tol)

    def fn(ctx: Ctx) -> np.ndarray:
        gap = ctx.ep.bottom(actor) - ctx.ep.rest_bottom(actor)
        return np.maximum(np.abs(gap) - tol, 0.0)

    return residual(f"soft_on_surface(obj{actor})", fn, scale=scale, shapes_fn=strict.shapes_fn)


def soft_within_footprint(actor: int, margin: float = 0.0, scale: float = GOAL_RAMP) -> Curve:
    """Closure on how far the actor's centre has strayed off the operation surface."""

    def fn(ctx: Ctx) -> np.ndarray:
        clearance = ctx.meta.surface.clearance_xy(ctx.ep.center(actor)) - margin
        # Strict ``within_footprint`` saturates at clearance >= +0.01.
        return np.maximum(0.01 - clearance, 0.0)

    return residual(f"soft_within_footprint(obj{actor})", fn, scale=scale)


# ------------------------------------------------------------------- directional


#: Robot-frame direction words. SPEC 4.1.1: x-forward, y-left, z-up, taken literally.
DIRECTIONS = {
    "forward": np.array([1.0, 0.0, 0.0]),
    "back": np.array([-1.0, 0.0, 0.0]),
    "left": np.array([0.0, 1.0, 0.0]),
    "right": np.array([0.0, -1.0, 0.0]),
    "up": np.array([0.0, 0.0, 1.0]),
    "down": np.array([0.0, 0.0, -1.0]),
}


def moved_toward(actor: int, direction: str, distance: float) -> Curve:
    """Net displacement of the actor along a robot-frame direction, saturating."""
    d = DIRECTIONS[direction]

    def fn(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        delta = ep.center(actor) - ep.rest_center(actor)
        return C.ratio_sat(delta @ d, distance)

    def shapes(ctx: Ctx, t: int) -> list[Shape]:
        # The goal line is anchored to where the actor *started*, since the test is on net
        # displacement: it moves if the object is re-placed, which is the point.
        start = ctx.ep.rest_center(actor)
        n = (float(d[0]), float(d[1]))
        if abs(d[2]) > 0.5:  # a vertical direction has no line to draw in the XY plane
            return []
        return [HalfPlane(label=f"{distance * 100:.0f}cm {direction} of its start",
                          role=GOAL, normal=n,
                          offset=float(start[:2] @ np.array(n)) + distance,
                          z=float(ctx.meta.surface.top_z),
                          anchor=(float(start[0]), float(start[1])),
                          span=float(max(ctx.meta.surface.size[:2])) * 0.6)]

    return Curve(f"moved_{direction}(obj{actor}, {distance:.2f}m)", fn, shapes_fn=shapes)


def soft_moved_toward(actor: int, direction: str, distance: float) -> Curve:
    """Closure on the displacement still owed along a robot-frame direction."""
    d = DIRECTIONS[direction]
    strict = moved_toward(actor, direction, distance)

    def fn(ctx: Ctx) -> np.ndarray:
        delta = ctx.ep.center(actor) - ctx.ep.rest_center(actor)
        return np.maximum(distance - delta @ d, 0.0)

    return residual(
        f"soft_moved_{direction}(obj{actor}, {distance:.2f}m)",
        fn,
        scale=distance,
        shapes_fn=strict.shapes_fn,
    )


def in_half(actor: int, direction: str, fraction: float = 0.0) -> Curve:
    """Actor's centre past a fraction of the way from the surface centre to its edge.

    ``fraction=0`` means simply past the table's midline in that direction.
    """
    d = DIRECTIONS[direction]

    def fn(ctx: Ctx) -> np.ndarray:
        # Direction words are robot-frame, so the split is taken on the surface's
        # world-axis-aligned envelope even when the table itself is yawed.
        x0, x1, y0, y1 = ctx.meta.surface.bounds_xy
        axis = int(np.argmax(np.abs(d[:2])))
        sign = float(np.sign(d[axis]))
        lo, hi = (x0, x1) if axis == 0 else (y0, y1)
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        boundary = mid + sign * fraction * half
        signed = sign * (ctx.ep.center(actor)[:, axis] - boundary)
        return C.csig(signed, -0.03, 0.03)

    def shapes(ctx: Ctx, t: int) -> list[Shape]:
        x0, x1, y0, y1 = ctx.meta.surface.bounds_xy
        axis = int(np.argmax(np.abs(d[:2])))
        sign = float(np.sign(d[axis]))
        lo, hi = (x0, x1) if axis == 0 else (y0, y1)
        boundary = 0.5 * (lo + hi) + sign * fraction * 0.5 * (hi - lo)
        n = (sign, 0.0) if axis == 0 else (0.0, sign)
        return [HalfPlane(label=f"{direction} side of the table (at {fraction:.0%})",
                          role=GOAL, normal=n, offset=sign * boundary,
                          z=float(ctx.meta.surface.top_z),
                          anchor=(0.5 * (x0 + x1), 0.5 * (y0 + y1)),
                          span=0.6 * max(x1 - x0, y1 - y0))]

    return Curve(f"in_half(obj{actor}, {direction}, {fraction:.2f})", fn, shapes_fn=shapes)


def soft_in_half(actor: int, direction: str, fraction: float = 0.0) -> Curve:
    """Closure on the distance still to travel past the table's dividing line.

    The strict version ramps over +/-3 cm, which on a ~0.5 m table is a step at the
    midline. Here the residual is the actual distance left to cover.
    """
    d = DIRECTIONS[direction]
    strict = in_half(actor, direction, fraction=fraction)

    def fn(ctx: Ctx) -> np.ndarray:
        x0, x1, y0, y1 = ctx.meta.surface.bounds_xy
        axis = int(np.argmax(np.abs(d[:2])))
        sign = float(np.sign(d[axis]))
        lo, hi = (x0, x1) if axis == 0 else (y0, y1)
        boundary = 0.5 * (lo + hi) + sign * fraction * 0.5 * (hi - lo)
        signed = sign * (ctx.ep.center(actor)[:, axis] - boundary)
        # Strict ``in_half`` saturates at signed >= +0.03, so the residual must vanish
        # there too, not at the boundary itself.
        return np.maximum(0.03 - signed, 0.0)

    return residual(
        f"soft_in_half(obj{actor}, {direction}, {fraction:.2f})", fn, scale=GOAL_RAMP,
        shapes_fn=strict.shapes_fn,
    )


def near(a: int, b: int, distance: float, soft: float | None = None) -> Curve:
    """Two objects horizontally close, e.g. 'place the cup close to the sheet'."""

    def fn(ctx: Ctx) -> np.ndarray:
        s = soft if soft is not None else distance
        return C.prox(G.dist_xy(ctx.ep.center(a), ctx.ep.center(b)), distance, distance + s)

    def shapes(ctx: Ctx, t: int) -> list[Shape]:
        c = ctx.ep.center(b)[t]
        return [Circle(label=f"within {distance * 100:.0f}cm of {ctx.meta.by_index(b).name}",
                       role=GOAL, center=(float(c[0]), float(c[1])), radius=distance,
                       z=float(ctx.meta.surface.top_z))]

    return Curve(f"near(obj{a}, obj{b}, {distance:.2f}m)", fn, shapes_fn=shapes)


def soft_near(a: int, b: int, distance: float) -> Curve:
    """Closure on the horizontal gap still to close between two objects."""
    strict = near(a, b, distance)

    def fn(ctx: Ctx) -> np.ndarray:
        return np.maximum(G.dist_xy(ctx.ep.center(a), ctx.ep.center(b)) - distance, 0.0)

    return residual(
        f"soft_near(obj{a}, obj{b}, {distance:.2f}m)", fn, scale=GOAL_RAMP,
        shapes_fn=strict.shapes_fn,
    )


def near_region(
    actor: int,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    distance: float,
    soft: float | None = None,
) -> Curve:
    """Actor horizontally close to a *static* axis-aligned world region.

    Some referents in these instructions are background geometry rather than spawned
    objects — ``droid34``'s "sheet" is a white cloth draped over the far side of the
    table, present in the reconstruction but in no object list. There is nothing to track,
    so the referent is entered as a fixed world rectangle read off the scene, and the
    distance is to the nearest point of that rectangle (zero inside it).
    """
    x0, x1 = sorted(x_range)
    y0, y1 = sorted(y_range)

    def fn(ctx: Ctx) -> np.ndarray:
        c = ctx.ep.center(actor)[:, :2]
        dx = np.maximum(np.maximum(x0 - c[:, 0], c[:, 0] - x1), 0.0)
        dy = np.maximum(np.maximum(y0 - c[:, 1], c[:, 1] - y1), 0.0)
        s = soft if soft is not None else distance
        return C.prox(np.hypot(dx, dy), distance, distance + s)

    def shapes(ctx: Ctx, t: int) -> list[Shape]:
        z = float(ctx.meta.surface.top_z)
        return [
            Rect(label="referent region", role=CONTEXT, lo=(x0, y0), hi=(x1, y1), z=z),
            # The goal is the region grown by the tolerance: that is the line the actor
            # actually has to cross, and it is what a reviewer should be checking.
            Rect(label=f"within {distance * 100:.0f}cm of it", role=GOAL,
                 lo=(x0 - distance, y0 - distance), hi=(x1 + distance, y1 + distance), z=z),
        ]

    return Curve(
        f"near_region(obj{actor}, x{x0:.2f}..{x1:.2f} y{y0:.2f}..{y1:.2f}, {distance:.2f}m)",
        fn, shapes_fn=shapes,
    )


def soft_near_region(
    actor: int,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    distance: float,
) -> Curve:
    """Closure on the gap still to close to a static world region."""
    strict = near_region(actor, x_range, y_range, distance)
    x0, x1 = sorted(x_range)
    y0, y1 = sorted(y_range)

    def fn(ctx: Ctx) -> np.ndarray:
        c = ctx.ep.center(actor)[:, :2]
        dx = np.maximum(np.maximum(x0 - c[:, 0], c[:, 0] - x1), 0.0)
        dy = np.maximum(np.maximum(y0 - c[:, 1], c[:, 1] - y1), 0.0)
        return np.maximum(np.hypot(dx, dy) - distance, 0.0)

    return residual(
        f"soft_near_region(obj{actor}, {distance:.2f}m)", fn, scale=GOAL_RAMP,
        shapes_fn=strict.shapes_fn,
    )


# ------------------------------------------------------------------- pour / tool


#: Default pour-tilt threshold, shared by :func:`tilted`, :func:`soft_tilted` and the
#: ``pour`` archetype so the three cannot silently disagree (they once defaulted to 60, 60
#: and 55). Task files pass their own swept value; this is only the fallback.
TILT_DEG = 55.0


def tilted(actor: int, degrees: float = TILT_DEG) -> Curve:
    """Actor rotated away from upright — the kinematic half of a pour."""

    def fn(ctx: Ctx) -> np.ndarray:
        angle = G.tilt_angle_deg(ctx.ep.object_quat[:, actor])
        return C.csig(angle, degrees * 0.5, degrees)

    return Curve(f"tilted(obj{actor}, {degrees:.0f}deg)", fn)


def soft_tilted(actor: int, degrees: float = TILT_DEG) -> Curve:
    """Closure on the tilt still owed. Units cancel in the closure, so degrees are fine."""

    def fn(ctx: Ctx) -> np.ndarray:
        angle = G.tilt_angle_deg(ctx.ep.object_quat[:, actor])
        return np.maximum(degrees - angle, 0.0)

    return residual(f"soft_tilted(obj{actor}, {degrees:.0f}deg)", fn, scale=degrees)


def upright(actor: int, degrees: float = 35.0) -> Curve:
    """Actor still roughly level — the complement of :func:`tilted`."""

    def fn(ctx: Ctx) -> np.ndarray:
        angle = G.tilt_angle_deg(ctx.ep.object_quat[:, actor])
        return C.csig(angle, degrees, degrees * 0.4)

    return Curve(f"upright(obj{actor}, {degrees:.0f}deg)", fn)


def soft_upright(actor: int, degrees: float = 35.0) -> Curve:
    """Closure on the tilt *excess* — the continuous counterpart of :func:`upright`.

    Strict ``upright`` saturates once the angle is under ``0.4 * degrees``, so the residual
    is the excess past that point (zero exactly where strict saturates, per the
    :func:`residual` contract). The scale is the room left to fully horizontal, so a cup
    lying on its side reads 0 and one being righted climbs smoothly.
    """

    def fn(ctx: Ctx) -> np.ndarray:
        angle = G.tilt_angle_deg(ctx.ep.object_quat[:, actor])
        return np.maximum(angle - degrees * 0.4, 0.0)

    return residual(f"soft_upright(obj{actor}, {degrees:.0f}deg)", fn, scale=90.0 - degrees * 0.4)


def above(actor: int, target: int, min_clearance: float = 0.0, margin: float = 0.0) -> Curve:
    """Actor positioned over the target's mouth and clear of its rim.

    Uses the actor's bbox **centre** against the target's mouth rather than a footprint
    overlap fraction: a tilting object's world AABB inflates (SPEC 1.3.2), which makes an
    overlap-fraction test flicker exactly during the pour it is meant to detect.
    """

    def fn(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        tgt = ep.object_bbox[:, target]
        center = ep.center(actor)
        lo, hi = tgt[:, 0, :2] + margin, tgt[:, 1, :2] - margin
        clearance_xy = np.min(np.minimum(center[:, :2] - lo, hi - center[:, :2]), axis=-1)
        over_mouth = C.csig(clearance_xy, -0.05, 0.0)
        height = C.csig(ep.bottom(actor) - tgt[:, 1, 2], min_clearance - 0.02, min_clearance + 0.03)
        return over_mouth * height

    def shapes(ctx: Ctx, t: int) -> list[Shape]:
        tgt = ctx.ep.object_bbox[t, target]
        name = ctx.meta.by_index(target).name
        return [
            Rect(label=f"over the mouth of {name}", role=GOAL,
                 lo=tuple(tgt[0, :2] + margin), hi=tuple(tgt[1, :2] - margin),
                 z=float(tgt[1, 2])),
            HeightLine(label=f"clear of the {name} rim", role=LIMIT,
                       z=float(tgt[1, 2] + min_clearance),
                       at_xy=tuple((tgt[0, :2] + tgt[1, :2]) / 2)),
        ]

    return Curve(f"above(obj{actor} over obj{target})", fn, shapes_fn=shapes)


def soft_above(actor: int, target: int, min_clearance: float = 0.0, margin: float = 0.0) -> Curve:
    """Closure on the work left to hold the actor over the target's mouth and clear of it.

    Two sub-goals on their own scales, combined with :func:`soft_and`, for the same reason
    as :func:`soft_inside`: summed, the long horizontal approach swamps the short vertical
    clearance that decides whether the actor is actually poised over the mouth.
    """
    strict = above(actor, target, min_clearance=min_clearance, margin=margin)

    def xy(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        tgt = ep.object_bbox[:, target]
        center = ep.center(actor)
        lo, hi = tgt[:, 0, :2] + margin, tgt[:, 1, :2] - margin
        clearance_xy = np.min(np.minimum(center[:, :2] - lo, hi - center[:, :2]), axis=-1)
        return np.maximum(-clearance_xy, 0.0)

    def clear(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        tgt = ep.object_bbox[:, target]
        height = ep.bottom(actor) - tgt[:, 1, 2]
        # Strict ``above`` saturates at min_clearance + 0.03.
        return np.maximum(min_clearance + 0.03 - height, 0.0)

    # Product for the same reason as :func:`soft_inside`: "clear of the rim" is trivially
    # true for a source held anywhere high, so it must not be able to prop up the XY term.
    return Curve(
        f"soft_above(obj{actor} over obj{target})",
        all_of(
            residual(f"soft_above_xy(obj{actor})", xy, scale=CONTAIN_RAMP),
            residual(f"soft_above_clear(obj{actor})", clear, scale=min_clearance + 0.08),
        ),
        shapes_fn=strict.shapes_fn,
    )


def _mouth_xy(ctx: Ctx, actor: int) -> np.ndarray:
    """(T, 2) world XY of the actor's *mouth* — the open end of a container.

    The mouth centre is the bbox centre pushed half the resting height along the body
    z-axis. The axis sign is fixed by its t0 world alignment (containers rest opening-up),
    so a mesh whose local z happens to point *down* still yields the upward-facing end.
    When the actor tilts, this point swings toward wherever the contents would go — which
    is the whole reason to track it instead of the centre.
    """
    ep = ctx.ep
    axis = G.body_axis(ep.object_quat[:, actor], 2)
    sign = 1.0 if float(axis[ep.t0, 2]) >= 0.0 else -1.0
    half_h = float(ep.rest_extent(actor)[2]) / 2.0
    mouth = ep.center(actor) + sign * half_h * axis
    return mouth[:, :2]


def _mouth_clearance_xy(ctx: Ctx, actor: int, target: int, margin: float) -> np.ndarray:
    """(T,) signed XY clearance of the actor's mouth inside the target's mouth rect."""
    tgt = ctx.ep.object_bbox[:, target]
    mouth = _mouth_xy(ctx, actor)
    lo, hi = tgt[:, 0, :2] + margin, tgt[:, 1, :2] - margin
    return np.min(np.minimum(mouth - lo, hi - mouth), axis=-1)


def mouth_over(actor: int, target: int, min_clearance: float = 0.0, margin: float = 0.0) -> Curve:
    """The actor's mouth aimed over the target's opening — the *aimed* half of a pour.

    :func:`above` asks where the body is; this asks where the contents would land. A cup
    tilted with its opening facing away from the bowl keeps its bbox centre over the mouth
    while the pour lands on the table — ``above`` cannot see the difference, the mouth
    point can, because it swings with the tilt. The XY test uses the mouth *point* (a
    tilting AABB inflates, SPEC 1.3.2) with the same generous rim ramp as :func:`above`;
    the rim-clearance term stays on the actor's bbox bottom, unchanged.
    """

    def fn(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        tgt = ep.object_bbox[:, target]
        clearance_xy = _mouth_clearance_xy(ctx, actor, target, margin)
        over_mouth = C.csig(clearance_xy, -0.05, 0.0)
        height = C.csig(ep.bottom(actor) - tgt[:, 1, 2], min_clearance - 0.02, min_clearance + 0.03)
        return over_mouth * height

    def shapes(ctx: Ctx, t: int) -> list[Shape]:
        tgt = ctx.ep.object_bbox[t, target]
        name = ctx.meta.by_index(target).name
        actor_name = ctx.meta.by_index(actor).name
        return [
            Rect(label=f"mouth of {actor_name} over {name}", role=GOAL,
                 lo=tuple(tgt[0, :2] + margin), hi=tuple(tgt[1, :2] - margin),
                 z=float(tgt[1, 2])),
            HeightLine(label=f"clear of the {name} rim", role=LIMIT,
                       z=float(tgt[1, 2] + min_clearance),
                       at_xy=tuple((tgt[0, :2] + tgt[1, :2]) / 2)),
        ]

    return Curve(f"mouth_over(obj{actor} over obj{target})", fn, shapes_fn=shapes)


def soft_mouth_over(actor: int, target: int, min_clearance: float = 0.0, margin: float = 0.0) -> Curve:
    """Closure on the work left to aim the actor's mouth over the target's opening.

    Mirrors :func:`soft_above` — XY and rim clearance on their own scales, combined as a
    product so that "held anywhere high" cannot prop up the aiming term — with the XY
    residual measured at the mouth point rather than the centre.
    """
    strict = mouth_over(actor, target, min_clearance=min_clearance, margin=margin)

    def xy(ctx: Ctx) -> np.ndarray:
        return np.maximum(-_mouth_clearance_xy(ctx, actor, target, margin), 0.0)

    def clear(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        tgt = ep.object_bbox[:, target]
        height = ep.bottom(actor) - tgt[:, 1, 2]
        # Strict ``mouth_over`` saturates at min_clearance + 0.03, like ``above``.
        return np.maximum(min_clearance + 0.03 - height, 0.0)

    return Curve(
        f"soft_mouth_over(obj{actor} over obj{target})",
        all_of(
            residual(f"soft_mouth_over_xy(obj{actor})", xy, scale=CONTAIN_RAMP),
            residual(f"soft_mouth_over_clear(obj{actor})", clear, scale=min_clearance + 0.08),
        ),
        shapes_fn=strict.shapes_fn,
    )


def oscillating(actor: int, window: int = 40, min_amplitude: float = 0.02) -> Curve:
    """Back-and-forth motion of the actor — the scrubbing proxy for ``droid28``.

    Measures path length within a sliding window against net displacement over the same
    window: a scrub travels far but returns, so the ratio is high.
    """

    def fn(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        pos = ep.center(actor)
        step = np.linalg.norm(np.diff(pos, axis=0, prepend=pos[:1]), axis=-1)
        path = np.convolve(step, np.ones(window), mode="same")
        net = np.linalg.norm(G.windowed_delta(pos, window), axis=-1)
        wander = path / np.clip(net, 1e-3, None)
        return C.csig(path, min_amplitude, min_amplitude * 3) * C.csig(wander, 1.5, 3.0)

    return Curve(f"oscillating(obj{actor})", fn)


# ------------------------------------------------------------------- stabilizing


def settled(actor: int, max_speed: float = 0.005) -> Curve:
    """Actor essentially at rest. Combine with a hold to certify a settled placement."""

    def fn(ctx: Ctx) -> np.ndarray:
        v = C.speed(ctx.ep.center(actor), ctx.ep.dt)
        return C.prox(v, max_speed, max_speed * 4)

    return Curve(f"settled(obj{actor})", fn)


def soft_settled(actor: int, max_speed: float = 0.005, scale: float = 0.05) -> Curve:
    """Closure on the speed a placement still has to shed.

    ``scale`` is a typical carrying speed rather than the ``t0`` value, which is ~0 for an
    object sitting at rest. The strict version's 0.005 -> 0.020 m/s ramp is effectively
    binary, since a resting object in this simulator moves under 1 mm/s (SPEC 1.3).
    """

    def fn(ctx: Ctx) -> np.ndarray:
        v = C.speed(ctx.ep.center(actor), ctx.ep.dt)
        return np.maximum(v - max_speed, 0.0)

    return residual(f"soft_settled(obj{actor})", fn, scale=scale)


def moved_at_all(actor: int, distance: float = 0.02) -> Curve:
    """Any displacement from rest — a cheap 'the policy did something' signal."""

    def fn(ctx: Ctx) -> np.ndarray:
        ep = ctx.ep
        return C.ratio_sat(np.linalg.norm(ep.center(actor) - ep.rest_center(actor), axis=-1), distance)

    return Curve(f"moved_at_all(obj{actor})", fn)
