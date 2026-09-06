"""Stage templates for the recurring task shapes (SPEC 4.3).

Each builder returns a ``(stages, terminal)`` pair ready to hand to a ``TaskSpec``. A task
file picks a builder, supplies object indices, and overrides only the thresholds that its
scene actually needs — which keeps the per-scene file short enough to read in one screen.

Shared conventions across all builders:

* Prerequisite chains hang off :func:`~evalkit.primitives.engaged`, not ``grasp``, so a
  policy that pushes or drags the object to the goal is still credited (SPEC: a task may
  admit several solutions).
* ``lift`` is scored but is never a prerequisite, for the same reason.
* The terminal stage conjoins :func:`~evalkit.primitives.settled` so that an object merely
  passing through the goal cannot satisfy it — except :func:`pour`, whose source is in
  motion at the goal by definition; pour guards against fly-throughs by gating ``poured``
  on ``carried_upright`` and by the success hold window instead.
* Every stage declares both channels (SPEC 2.3): ``curve`` is the strict predicate that
  gates and decides success, ``soft`` is the residual-closure counterpart that carries the
  score. Goal stages combine their soft terms with ``soft_and`` (a soft minimum) rather
  than a product, so "close on every count" does not read as a failure.
* **Weights.** The reach milestones take 0.08 between them, down from 0.15. ``approach``
  is satisfied in 89% of episodes including outright failures, so weight spent there is a
  constant offset rather than a signal; the range belongs to the goal stages.
"""

from __future__ import annotations

from collections.abc import Sequence

from .primitives import (
    GRIP_HI,
    GRIP_LO,
    TILT_DEG,
    Curve,
    above,
    all_of,
    any_of,
    approach,
    engaged,
    grasp,
    in_half,
    inside,
    lift,
    mean_of,
    mouth_over,
    moved_toward,
    near,
    near_region,
    on_surface,
    on_top,
    oscillating,
    settled,
    soft_above,
    soft_and,
    soft_in_half,
    soft_inside,
    soft_mouth_over,
    soft_moved_toward,
    soft_near,
    soft_near_region,
    soft_on_surface,
    soft_on_top,
    soft_reach,
    soft_settled,
    soft_tilted,
    soft_transport,
    soft_transport_to_point,
    soft_upright,
    soft_within_footprint,
    tilted,
    transport_to_point,
    transport_xy,
    upright,
    within_footprint,
)
from .spec import Stage

Stages = tuple[Stage, ...]

#: Reach-side weights, shared by every builder. See the module docstring.
W_APPROACH = 0.03
W_ENGAGE = 0.05
W_LIFT = 0.07


def place_in(actor: int, receptacle: int, lift_dz: float | None = None, depth: float = 0.02) -> tuple[Stages, str]:
    """Pick the actor and deposit it inside a container: bowl, cup, mug, pot."""
    stages = (
        Stage("approach", approach(actor), W_APPROACH, soft=soft_reach(actor)),
        Stage("engage", engaged(actor), W_ENGAGE, ("approach",)),
        Stage("lift", lift(actor, lift_dz), W_LIFT, ("engage",)),
        Stage(
            "transport",
            transport_xy(actor, receptacle),
            0.25,
            ("engage",),
            soft=soft_transport(actor, receptacle),
        ),
        Stage(
            "place_in",
            inside(actor, receptacle, depth=depth) & settled(actor),
            0.60,
            ("transport",),
            soft=soft_and(soft_inside(actor, receptacle, depth=depth), soft_settled(actor)),
        ),
    )
    return stages, "place_in"


def place_all_in(actors: Sequence[int], receptacle: int, depth: float = 0.02) -> tuple[Stages, str]:
    """Deposit *every* member of a set of objects into one container.

    A plural instruction ("put lego into a bowl", where three of the blocks are lego) is
    not a choice between the objects — it is a conjunction over them, and a policy that
    places one of three has done a third of the task. So the goal stage is the **mean**
    over actors of "inside and settled": it rises in equal steps per object placed, and
    only reaches the success threshold when all of them are in.

    Reaching stages take the *max* over actors instead — engaging any one of them is the
    start of the task — so a policy is never denied credit for the block it chose first.

    The goal hangs off ``engage``, not off ``transport``: mean transport is a mean over
    objects the policy has not touched yet, so gating on it would throttle the credit for
    a brick that is genuinely in the bowl down to roughly a third of what it earned.
    """
    actors = tuple(actors)
    reach = lambda f: any_of(*(f(a) for a in actors))  # noqa: E731
    stages = (
        Stage("approach", reach(approach), W_APPROACH, soft=reach(soft_reach)),
        Stage("engage", reach(engaged), W_ENGAGE, ("approach",)),
        Stage(
            "transport",
            mean_of(*(transport_xy(a, receptacle) for a in actors)),
            0.20,
            ("engage",),
            soft=mean_of(*(soft_transport(a, receptacle) for a in actors)),
        ),
        Stage(
            "all_placed",
            mean_of(*(inside(a, receptacle, depth=depth) & settled(a) for a in actors)),
            0.72,
            ("engage",),
            # Now that each per-object term is a closure rather than a predicate, this mean
            # gives smooth credit for a brick on its way in, not just steps of 1/N.
            soft=mean_of(
                *(
                    soft_and(soft_inside(a, receptacle, depth=depth), soft_settled(a))
                    for a in actors
                )
            ),
        ),
    )
    return stages, "all_placed"


def stack(actor: int, support: int, lift_dz: float | None = None, min_overlap: float = 0.3) -> tuple[Stages, str]:
    """Place the actor on top of another object."""
    stages = (
        Stage("approach", approach(actor), W_APPROACH, soft=soft_reach(actor)),
        Stage("engage", engaged(actor), W_ENGAGE, ("approach",)),
        Stage("lift", lift(actor, lift_dz), W_LIFT, ("engage",)),
        Stage(
            "transport",
            transport_xy(actor, support),
            0.25,
            ("engage",),
            soft=soft_transport(actor, support),
        ),
        Stage(
            "stacked",
            any_of(on_top(actor, support, min_overlap=min_overlap), inside(actor, support))
            & settled(actor),
            0.60,
            ("transport",),
            soft=soft_and(
                any_of(
                    soft_on_top(actor, support, min_overlap=min_overlap),
                    soft_inside(actor, support),
                ),
                soft_settled(actor),
            ),
        ),
    )
    return stages, "stacked"


def pick_up(actor: int, lift_dz: float = 0.08, grip_lo: float | None = None) -> tuple[Stages, str]:
    """Lift the actor clear of the surface and keep hold of it.

    ``grip_lo`` shifts the closedness floor of the grasp evidence (the band keeps its
    width); it is a judgement-call threshold, so the two tasks that conjoin ``grasp``
    into their terminal expose it to a sweep.
    """
    if grip_lo is None:
        g = grasp(actor)
    else:
        g = grasp(actor, grip_lo=grip_lo, grip_hi=grip_lo + (GRIP_HI - GRIP_LO))
    stages = (
        Stage("approach", approach(actor), W_APPROACH, soft=soft_reach(actor)),
        Stage("engage", engaged(actor), W_ENGAGE, ("approach",)),
        # ``lift`` is already a linear ramp in height, so it needs no soft counterpart.
        Stage("lift", lift(actor, lift_dz), 0.32, ("engage",)),
        Stage(
            "held",
            lift(actor, lift_dz) & g,
            0.60,
            ("lift",),
            soft=soft_and(lift(actor, lift_dz), g),
        ),
    )
    return stages, "held"


def relocate(
    actor: int,
    direction: str,
    distance: float = 0.15,
    half_fraction: float = 0.15,
) -> tuple[Stages, str]:
    """Move the actor a meaningful amount in a robot-frame direction, then set it down.

    Satisfied by *either* a relative displacement of ``distance`` or ending up past
    ``half_fraction`` of the way to that edge of the table — instructions in this set mix
    the relative ("move the mug to the left") and absolute ("put it on the left side of
    the table") readings, and both are legitimate.
    """
    goal: Curve = any_of(moved_toward(actor, direction, distance), in_half(actor, direction, half_fraction))
    soft_goal: Curve = any_of(
        soft_moved_toward(actor, direction, distance),
        soft_in_half(actor, direction, half_fraction),
    )
    stages = (
        Stage("approach", approach(actor), W_APPROACH, soft=soft_reach(actor)),
        Stage("engage", engaged(actor), W_ENGAGE, ("approach",)),
        Stage("displaced", goal, 0.32, ("engage",), soft=soft_goal),
        Stage(
            "placed",
            goal & on_surface(actor) & within_footprint(actor) & settled(actor),
            0.60,
            ("displaced",),
            soft=soft_and(
                soft_goal,
                soft_on_surface(actor),
                soft_within_footprint(actor),
                soft_settled(actor),
            ),
        ),
    )
    return stages, "placed"


def place_near(actor: int, reference: int, distance: float = 0.12, lift_dz: float | None = None) -> tuple[Stages, str]:
    """Bring the actor within a given horizontal distance of a reference object."""
    stages = (
        Stage("approach", approach(actor), W_APPROACH, soft=soft_reach(actor)),
        Stage("engage", engaged(actor), W_ENGAGE, ("approach",)),
        Stage("lift", lift(actor, lift_dz), W_LIFT, ("engage",)),
        Stage(
            "transport",
            transport_xy(actor, reference),
            0.25,
            ("engage",),
            soft=soft_transport(actor, reference),
        ),
        Stage(
            "placed",
            near(actor, reference, distance) & on_surface(actor) & settled(actor),
            0.60,
            ("transport",),
            soft=soft_and(
                soft_near(actor, reference, distance),
                soft_on_surface(actor),
                soft_settled(actor),
            ),
        ),
    )
    return stages, "placed"


def place_near_region(
    actor: int,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    distance: float = 0.15,
    lift_dz: float | None = None,
    require_surface: bool = True,
) -> tuple[Stages, str]:
    """As :func:`place_near`, but the referent is static scene geometry, not an object.

    ``require_surface`` is off when the region is not part of the *fitted* operation
    surface — a cloth or a mat sits at its own height, and testing the actor's underside
    against ``table_top_z`` would then reject a correct placement.
    """
    goal = near_region(actor, x_range, y_range, distance)
    soft_goal_terms = [soft_near_region(actor, x_range, y_range, distance)]
    if require_surface:
        goal = goal & on_surface(actor)
        soft_goal_terms.append(soft_on_surface(actor))
    centre = ((x_range[0] + x_range[1]) / 2.0, (y_range[0] + y_range[1]) / 2.0)
    stages = (
        Stage("approach", approach(actor), W_APPROACH, soft=soft_reach(actor)),
        Stage("engage", engaged(actor), W_ENGAGE, ("approach",)),
        Stage("lift", lift(actor, lift_dz), W_LIFT, ("engage",)),
        Stage(
            "transport",
            transport_to_point(actor, centre, near=distance),
            0.25,
            ("engage",),
            soft=soft_transport_to_point(actor, centre, near=distance),
        ),
        Stage(
            "placed",
            goal & settled(actor),
            0.60,
            ("transport",),
            soft=soft_and(*soft_goal_terms, soft_settled(actor)),
        ),
    )
    return stages, "placed"


def pour(source: int, receptacle: int, degrees: float = TILT_DEG, lift_dz: float = 0.05) -> tuple[Stages, str]:
    """Carry the source over the receptacle and tilt it so its mouth aims into the target.

    **Kinematic proxy only.** In both pour scenes the poured contents are not simulated
    entities at all, so no transfer can be observed (SPEC 4.3). Specs using this builder
    must set ``proxy_success=True``.

    The tilt must be *acquired over the receptacle*: ``poured`` is gated on
    ``carried_upright``, which requires the source to arrive above the target still level.
    Without that ordering the proxy is trivially hacked — in ``droid1142`` the cup spends
    1502 of 2000 steps lying on its side after being knocked over, so a bare "tilted"
    test is satisfied for three quarters of the episode and only a momentary swing over
    the bowl is needed to claim a pour.

    The tilt must also be *aimed*: ``poured`` tests the source's **mouth point** over the
    receptacle's opening (:func:`~evalkit.primitives.mouth_over`), not its bbox centre. A
    cup tilted with its opening facing away from the bowl keeps its centre over the mouth
    while the pour lands on the table; the mouth point swings with the tilt and catches it.
    ``over_target``/``carried_upright`` keep the centre-based :func:`above` — there the
    source is still level, where the two tests coincide.
    """
    stages = (
        Stage("approach", approach(source), W_APPROACH, soft=soft_reach(source)),
        Stage("engage", engaged(source), W_ENGAGE, ("approach",)),
        Stage("lift", lift(source, lift_dz), W_LIFT, ("engage",)),
        Stage(
            "over_target",
            above(source, receptacle),
            0.15,
            ("engage",),
            soft=soft_above(source, receptacle),
        ),
        Stage(
            "carried_upright",
            all_of(above(source, receptacle), upright(source)),
            0.20,
            ("over_target",),
            soft=soft_and(soft_above(source, receptacle), soft_upright(source)),
        ),
        Stage(
            "poured",
            all_of(mouth_over(source, receptacle), tilted(source, degrees)),
            0.50,
            ("carried_upright",),
            soft=soft_and(soft_mouth_over(source, receptacle), soft_tilted(source, degrees)),
        ),
    )
    return stages, "poured"


def scrub(tool: int, target: int, degrees: float | None = None) -> tuple[Stages, str]:
    """Bring a tool into a container and work it back and forth.

    **Kinematic proxy only** — with no contact data, "scrubbing" is repeated motion whose
    path length greatly exceeds its net displacement, inside the target's mouth.
    """
    stages = (
        Stage("approach", approach(tool), W_APPROACH, soft=soft_reach(tool)),
        Stage("engage", engaged(tool), W_ENGAGE, ("approach",)),
        Stage("lift", lift(tool), W_LIFT, ("engage",)),
        Stage(
            "inserted",
            inside(tool, target, depth=0.01),
            0.25,
            ("engage",),
            soft=soft_inside(tool, target, depth=0.01),
        ),
        Stage(
            "scrubbing",
            all_of(inside(tool, target, depth=0.01), oscillating(tool)),
            0.60,
            ("inserted",),
            soft=soft_and(soft_inside(tool, target, depth=0.01), oscillating(tool)),
        ),
    )
    return stages, "scrubbing"
