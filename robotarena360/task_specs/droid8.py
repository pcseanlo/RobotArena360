"""droid8 — "pick up the tape"."""

from robotarena360.scoring.archetypes import pick_up
from robotarena360.scoring.spec import Sweep, TaskSpec

# 0 white rope  1 roll of tape  2 scissors  3 forearm brace
# "the tape" -> roll of tape (1); the rope is the only near-miss and is not adhesive.
TAPE = 1
LIFT_DZ = 0.05


def build(lift_dz: float = LIFT_DZ) -> TaskSpec:
    stages, terminal = pick_up(TAPE, lift_dz=lift_dz)
    return TaskSpec(
        scene="droid8",
        instruction="pick up the tape",
        objects={"tape": TAPE},
        stages=stages,
        terminal=terminal,
        notes="Objects rest on a raised platform (table_top_z=0.125); lift is measured from t0 rest.",
    )


TASK = build()

SWEEP = Sweep(
    label="lift height (m)",
    values=(0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15),
    default=LIFT_DZ,
    build=build,
)
