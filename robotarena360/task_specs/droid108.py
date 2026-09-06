"""droid108 — "stack two cups on each other"."""

from robotarena360.scoring.archetypes import stack
from robotarena360.scoring.spec import TaskGroup, TaskSpec

# 0 blue cup  1 orange cup  2 wooden block
# The instruction does not say which cup goes on top, so both orderings are admissible.
BLUE, ORANGE = 0, 1


def _variant(actor: int, support: int, label: str) -> TaskSpec:
    stages, terminal = stack(actor, support, lift_dz=0.06)
    return TaskSpec(
        scene="droid108",
        instruction="stack two cups on each other",
        objects={"top": actor, "bottom": support},
        stages=stages,
        terminal=terminal,
        notes=label,
    )


TASK = TaskGroup(
    scene="droid108",
    instruction="stack two cups on each other",
    variants=(
        _variant(ORANGE, BLUE, "orange on blue"),
        _variant(BLUE, ORANGE, "blue on orange"),
    ),
)
