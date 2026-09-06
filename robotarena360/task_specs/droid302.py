"""droid302 — "stack 2 bowls on top of one another"."""

from robotarena360.scoring.archetypes import stack
from robotarena360.scoring.spec import TaskGroup, TaskSpec

# 0 pink bowl (14.4cm)  1 black bowl (10.9cm)
# Either order is admissible; nesting the smaller bowl into the larger is the physically
# natural outcome and is accepted by the stacked stage's on-top-or-inside test.
PINK, BLACK = 0, 1


def _variant(actor: int, support: int, label: str) -> TaskSpec:
    stages, terminal = stack(actor, support, lift_dz=0.05, min_overlap=0.3)
    return TaskSpec(
        scene="droid302",
        instruction="stack 2 bowls on top of one another",
        objects={"top": actor, "bottom": support},
        stages=stages,
        terminal=terminal,
        notes=label,
    )


TASK = TaskGroup(
    scene="droid302",
    instruction="stack 2 bowls on top of one another",
    variants=(
        _variant(BLACK, PINK, "black into/onto pink"),
        _variant(PINK, BLACK, "pink into/onto black"),
    ),
)
