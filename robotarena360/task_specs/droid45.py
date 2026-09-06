"""droid45 — "Move the blue towel slightly to the right on the mat"."""

from robotarena360.scoring.archetypes import W_APPROACH, W_ENGAGE
from robotarena360.scoring.primitives import (
    approach,
    engaged,
    moved_toward,
    on_top,
    settled,
    soft_and,
    soft_moved_toward,
    soft_on_top,
    soft_reach,
    soft_settled,
)
from robotarena360.scoring.spec import Stage, Sweep, TaskSpec

# 0 blue block  1 placemat  2 cloth  3 plate  4 fork
# "blue towel" -> cloth (2), the only towel-like object. "the mat" -> placemat (1).
# "slightly" is the operative word: a small displacement, and it must stay on the mat.
TOWEL, MAT = 2, 1
DISTANCE = 0.06


def build(distance: float = DISTANCE) -> TaskSpec:
    right = moved_toward(TOWEL, "right", distance)
    soft_right = soft_moved_toward(TOWEL, "right", distance)
    return TaskSpec(
        scene="droid45",
        instruction="Move the blue towel slightly to the right on the mat",
        objects={"towel": TOWEL, "mat": MAT},
        stages=(
            Stage("approach", approach(TOWEL), W_APPROACH, soft=soft_reach(TOWEL)),
            Stage("engage", engaged(TOWEL), W_ENGAGE, ("approach",)),
            Stage("displaced", right, 0.32, ("engage",), soft=soft_right),
            Stage(
                "placed",
                right & on_top(TOWEL, MAT, min_overlap=0.25) & settled(TOWEL),
                0.60,
                ("displaced",),
                soft=soft_and(
                    soft_right,
                    soft_on_top(TOWEL, MAT, min_overlap=0.25),
                    soft_settled(TOWEL),
                ),
            ),
        ),
        terminal="placed",
        notes=(
            f"'Slightly' sets the goal at {distance * 100:.0f}cm rather than the 15cm used "
            "by the other directional scenes, and the towel must remain on the mat, so this "
            "scene does not use the shared relocate archetype."
        ),
    )


TASK = build()

# "Slightly" is the vaguest quantity in the whole set.
SWEEP = Sweep(
    label="'slightly' distance (m)",
    values=(0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20),
    default=DISTANCE,
    build=build,
)
