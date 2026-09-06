"""droid1142 — "pour circular tokens into a bowl"."""

from robotarena360.scoring.archetypes import pour
from robotarena360.scoring.spec import Sweep, TaskSpec

# 0 black bowl  1 orange cup  2 white post  3 white post
# The "circular tokens" DO NOT EXIST as simulated entities — the scene contains only the
# bowl, the cup and two posts. Nothing pourable can be tracked, so success is necessarily
# the kinematic proxy: the cup's mouth aimed over the bowl while tilted past the threshold.
CUP, BOWL = 1, 0
TILT_DEG = 50.0


def build(degrees: float = TILT_DEG) -> TaskSpec:
    stages, terminal = pour(CUP, BOWL, degrees=degrees, lift_dz=0.05)
    return TaskSpec(
        scene="droid1142",
        instruction="pour circular tokens into a bowl",
        objects={"cup": CUP, "bowl": BOWL},
        stages=stages,
        terminal=terminal,
        proxy_success=True,
        success_hold_steps=15,
        notes="Proxy success: the poured contents are not simulated (SPEC 4.3).",
    )


TASK = build()

# "Pour" fixes no angle; the threshold is a judgement call and is swept like the other
# vague-magnitude scenes. 40 is a shallow but unambiguous pour, 70 is nearly inverted.
SWEEP = Sweep(
    label="pour tilt (deg)",
    values=(40.0, 45.0, 50.0, 55.0, 60.0, 70.0),
    default=TILT_DEG,
    build=build,
)
