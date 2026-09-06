"""droid37 — "Move the mug to the left"."""

from robotarena360.scoring.archetypes import relocate
from robotarena360.scoring.spec import Sweep, TaskSpec

# 0 metal filter basket  1 yellow plastic mug_target
# The '_target' suffix on object 1 confirms the intended referent.
MUG = 1
DISTANCE = 0.15


def build(distance: float = DISTANCE) -> TaskSpec:
    stages, terminal = relocate(MUG, "left", distance=distance, half_fraction=0.25)
    return TaskSpec(
        scene="droid37",
        instruction="Move the mug to the left",
        objects={"mug": MUG},
        stages=stages,
        terminal=terminal,
        notes=(
            f"Purely relative wording, so the {distance * 100:.0f}cm displacement is the "
            "primary route."
        ),
    )


TASK = build()

SWEEP = Sweep(
    label="relocate distance (m)",
    values=(0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30),
    default=DISTANCE,
    build=build,
)
