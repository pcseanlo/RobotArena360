"""droid291 — "put yellow duck in pot"."""

from robotarena360.scoring.archetypes import place_in
from robotarena360.scoring.spec import TaskSpec

# 0 metal cup  1 rubber duck
# "pot" -> metal cup (0): the only container. "yellow duck" -> rubber duck (1).
DUCK, POT = 1, 0

stages, terminal = place_in(DUCK, POT, lift_dz=0.05, depth=0.015)

TASK = TaskSpec(
    scene="droid291",
    instruction="put yellow duck in pot",
    objects={"duck": DUCK, "pot": POT},
    stages=stages,
    terminal=terminal,
)
