"""droid41 — "Move the grey tape to the right"."""

from robotarena360.scoring.archetypes import relocate
from robotarena360.scoring.spec import Sweep, TaskSpec

# 0 white cloth  1 roll of tape  2 white cup  3 cardboard box (spawned at z=-1.27, below
# the floor)  4 wooden block  5 white cup (also below the floor, z=-1.34).
# "grey tape" -> roll of tape (1), the only tape. Duplicate 'white cup' labels exist, which
# is why every reference here is by index.
TAPE = 1
DISTANCE = 0.15


def build(distance: float = DISTANCE) -> TaskSpec:
    stages, terminal = relocate(TAPE, "right", distance=distance, half_fraction=0.10)
    return TaskSpec(
        scene="droid41",
        instruction="Move the grey tape to the right",
        objects={"tape": TAPE},
        stages=stages,
        terminal=terminal,
    )


TASK = build()

SWEEP = Sweep(
    label="relocate distance (m)",
    values=(0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30),
    default=DISTANCE,
    build=build,
)
