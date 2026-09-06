"""droid1034 — "Move the green brick into the bowl"."""

from robotarena360.scoring.archetypes import place_in
from robotarena360.scoring.spec import TaskSpec

# 0 black bowl  1 yellow block  2 green cylinder  3 blue and yellow cup
# "green brick" -> green cylinder (2): the only green object, a 3.6cm block-like shape.
# "the bowl" -> black bowl (0), the only bowl in the scene.
BRICK, BOWL = 2, 0

stages, terminal = place_in(BRICK, BOWL, lift_dz=0.05)

TASK = TaskSpec(
    scene="droid1034",
    instruction="Move the green brick into the bowl",
    objects={"brick": BRICK, "bowl": BOWL},
    stages=stages,
    terminal=terminal,
)
