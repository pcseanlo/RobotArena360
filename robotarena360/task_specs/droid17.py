"""droid17 — "Pick up the small bottle and put it on the left side of the table"."""

from robotarena360.scoring.archetypes import W_APPROACH, W_ENGAGE
from robotarena360.scoring.primitives import (
    approach,
    engaged,
    in_half,
    lift,
    on_surface,
    settled,
    soft_and,
    soft_in_half,
    soft_on_surface,
    soft_reach,
    soft_settled,
    soft_within_footprint,
    within_footprint,
)
from robotarena360.scoring.spec import Stage, Sweep, TaskSpec

# 0 white pill bottle_target — the only object in the scene.
# "left" is +y in the robot frame (SPEC 4.1.1).
BOTTLE = 0
FRACTION = 0.2


def build(fraction: float = FRACTION) -> TaskSpec:
    left = in_half(BOTTLE, "left", fraction)
    soft_left = soft_in_half(BOTTLE, "left", fraction)
    return TaskSpec(
        scene="droid17",
        instruction="Pick up the small bottle and put it on the left side of the table",
        objects={"bottle": BOTTLE},
        stages=(
            Stage("approach", approach(BOTTLE), W_APPROACH, soft=soft_reach(BOTTLE)),
            Stage("engage", engaged(BOTTLE), W_ENGAGE, ("approach",)),
            Stage("lift", lift(BOTTLE, 0.06), 0.15, ("engage",)),
            Stage("displaced", left, 0.20, ("engage",), soft=soft_left),
            Stage(
                "placed",
                left & on_surface(BOTTLE) & within_footprint(BOTTLE) & settled(BOTTLE),
                0.57,
                ("displaced",),
                soft=soft_and(
                    soft_left,
                    soft_on_surface(BOTTLE),
                    soft_within_footprint(BOTTLE),
                    soft_settled(BOTTLE),
                ),
            ),
        ),
        terminal="placed",
        notes=(
            "This instruction explicitly says 'pick up', so lift carries real weight here, "
            "unlike the plain 'move it left' scenes. Goal is absolute (the left side of the "
            "table), not a relative displacement: the bottle starts at y=-0.215, right of "
            f"centre, and must end past {fraction:.0%} of the way to the left edge."
        ),
    )


TASK = build()

# How far into the left half counts as "the left side" is a judgement call.
SWEEP = Sweep(
    label="fraction into the left half",
    values=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
    default=FRACTION,
    build=build,
)
