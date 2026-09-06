"""droid138 — "put yellow block into blue cup"."""

from robotarena360.scoring.archetypes import place_in
from robotarena360.scoring.spec import TaskSpec

# 0 yellow block  1 orange block  2 green block  3 blue cup  4 yellow tape (spawned at
# z=-1.6, i.e. below the floor — an inert distractor, never a target).
BLOCK, CUP = 0, 3

stages, terminal = place_in(BLOCK, CUP, lift_dz=0.05, depth=0.015)

TASK = TaskSpec(
    scene="droid138",
    instruction="put yellow block into blue cup",
    objects={"block": BLOCK, "cup": CUP},
    stages=stages,
    terminal=terminal,
    notes="Cup is only 5.3cm tall, so the containment depth is relaxed to 1.5cm.",
)
