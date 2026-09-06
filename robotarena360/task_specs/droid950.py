"""droid950 — "Use cup to pour something granular"."""

from robotarena360.scoring.archetypes import pour
from robotarena360.scoring.spec import Sweep, TaskSpec

# 0 black bowl  1 green block  2 orange cup  3 white stand  4 white peg (below the floor)
# As in droid1142, the granular contents are not simulated. The instruction does not name
# a destination; the black bowl (0) is the only receptacle.
CUP, BOWL = 2, 0
TILT_DEG = 50.0


def build(degrees: float = TILT_DEG) -> TaskSpec:
    stages, terminal = pour(CUP, BOWL, degrees=degrees, lift_dz=0.05)
    return TaskSpec(
        scene="droid950",
        instruction="Use cup to pour something granular",
        objects={"cup": CUP, "bowl": BOWL},
        stages=stages,
        terminal=terminal,
        proxy_success=True,
        success_hold_steps=15,
        notes="Proxy success: nothing granular exists in the scene (SPEC 4.3).",
    )


TASK = build()

# Same judgement-call threshold as droid1142; "pour something granular" names no angle.
SWEEP = Sweep(
    label="pour tilt (deg)",
    values=(40.0, 45.0, 50.0, 55.0, 60.0, 70.0),
    default=TILT_DEG,
    build=build,
)
