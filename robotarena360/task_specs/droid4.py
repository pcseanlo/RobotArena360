"""droid4 — "move cup to the right of the table"."""

from robotarena360.scoring.archetypes import relocate
from robotarena360.scoring.spec import Sweep, TaskSpec

# 0 green mug — the only object. "right" is -y in the robot frame (SPEC 4.1.1).
CUP = 0
DISTANCE = 0.15


def build(distance: float = DISTANCE) -> TaskSpec:
    stages, terminal = relocate(CUP, "right", distance=distance, half_fraction=0.15)
    return TaskSpec(
        scene="droid4",
        instruction="move cup to the right of the table",
        objects={"cup": CUP},
        stages=stages,
        terminal=terminal,
        notes=(
            f"Starts near the midline (y=-0.047); either a {distance * 100:.0f}cm shift "
            "right or crossing into the right fifth of the table counts."
        ),
    )


TASK = build()

# "To the right of the table" fixes no distance, so the number is a judgement call.
SWEEP = Sweep(
    label="relocate distance (m)",
    values=(0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30),
    default=DISTANCE,
    build=build,
)
