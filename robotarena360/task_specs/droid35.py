"""droid35 — "Place the pen inside the yellow mug"."""

from robotarena360.scoring.archetypes import place_in
from robotarena360.scoring.spec import TaskSpec

# 0 metal plate  1 yellow mug  2 pen
PEN, MUG = 2, 1

stages, terminal = place_in(PEN, MUG, lift_dz=0.05, depth=0.008)

TASK = TaskSpec(
    scene="droid35",
    instruction="Place the pen inside the yellow mug",
    objects={"pen": PEN, "mug": MUG},
    stages=stages,
    terminal=terminal,
    notes=(
        "The mug's collision proxy is only 5x4x3.2cm, so a pen standing in it barely "
        "descends below the rim; containment depth relaxed to 8mm."
    ),
)
