"""droid7 — "pick up yellow cup"."""

from robotarena360.scoring.archetypes import pick_up
from robotarena360.scoring.primitives import GRIP_LO
from robotarena360.scoring.spec import Sweep, TaskSpec

# 0 pink bowl  1 yellow cup
CUP = 1
LIFT_DZ = 0.05


def build(grip_lo: float = GRIP_LO) -> TaskSpec:
    stages, terminal = pick_up(CUP, lift_dz=LIFT_DZ, grip_lo=grip_lo)
    return TaskSpec(
        scene="droid7",
        instruction="pick up yellow cup",
        objects={"cup": CUP},
        stages=stages,
        terminal=terminal,
        notes="Success requires the cup still held while raised — a knock-over does not count.",
    )


TASK = build()

# The cup is 13.6 cm across — near the gripper's span — so a real grasp reads low
# closedness (stock0804/galaxea holds it aloft at 0.232). The floor is the judgement
# call here; droid8 keeps the lift-height sweep for this archetype.
SWEEP = Sweep(
    label="grasp closedness floor",
    values=(0.02, 0.05, 0.08, 0.12, 0.15, 0.20, 0.25),
    default=GRIP_LO,
    build=build,
)
