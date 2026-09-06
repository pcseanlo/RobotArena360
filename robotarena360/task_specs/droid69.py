"""droid69 — "stack cup on bowl"."""

from robotarena360.scoring.archetypes import stack
from robotarena360.scoring.spec import TaskSpec

# 0 orange cup  1 black bowl  2 wooden mallet
# The instruction fixes the direction: the cup goes on the bowl, not the reverse.
CUP, BOWL = 0, 1

stages, terminal = stack(CUP, BOWL, lift_dz=0.06)

TASK = TaskSpec(
    scene="droid69",
    instruction="stack cup on bowl",
    objects={"cup": CUP, "bowl": BOWL},
    stages=stages,
    terminal=terminal,
    notes="A cup dropped inside the bowl also counts: the stacked stage accepts on-top or inside.",
)
