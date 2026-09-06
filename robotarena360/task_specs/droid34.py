"""droid34 — "Place the cup close to the sheet"."""

from robotarena360.scoring.archetypes import place_near_region
from robotarena360.scoring.spec import Sweep, TaskSpec

# 0 blue marker  1 metal bowl  2 black frame  3 black mug
#
# "the sheet" is not an object. Confirmed from the rollout frames (and by the user): it is
# a white cloth draped over the far side of the table, part of the background
# reconstruction, present in no object list. So it is entered as a static world region
# rather than tracked.
#
# Where the cloth is, read off the geometry and the frames together:
#   * the fitted operation surface (the bare wooden top) spans y in [0.021, 0.473];
#   * the metal bowl (y=-0.286) and black frame (y=-0.394) sit *outside* it, and the
#     frames show both of them resting on the cloth.
# So the cloth covers the -y side of the table. Its near edge lies between the wooden
# top's edge (y=+0.02) and the nearest object resting on it (y=-0.29); -0.10 is taken as
# the edge, which is wrong by at most ~0.12 m either way, comfortably inside the 0.15 m
# "close to" tolerance.
SHEET_X = (0.25, 0.80)
SHEET_Y = (-0.60, -0.10)

# The cup is the black mug (3). The metal bowl (1), the only other candidate vessel, is
# already sitting on the sheet at t=0 — reading it as "the cup" would make the task
# complete before the robot moves, which settles the ambiguity. The mug starts 0.39 m from
# the sheet region, so the goal takes a real ~0.24 m transport.
MUG = 3
DISTANCE = 0.15


def build(distance: float = DISTANCE) -> TaskSpec:
    stages, terminal = place_near_region(
        MUG, SHEET_X, SHEET_Y, distance=distance, lift_dz=0.05, require_surface=False
    )
    return TaskSpec(
        scene="droid34",
        instruction="Place the cup close to the sheet",
        objects={"cup": MUG},
        stages=stages,
        terminal=terminal,
        notes=(
            "'the sheet' is background geometry (a white cloth over the -y side of the "
            "table), entered as the static region x in [0.25,0.80], y in [-0.60,-0.10]. "
            f"'Close to' is within {distance:.2f} m of it. The surface test is off because "
            "the cloth sits at its own height, below table_top_z."
        ),
    )


TASK = build()

# Two judgement calls compound here: what "close to" means, and where the cloth's near
# edge is. The sweep shows how much either could move before the verdict does.
SWEEP = Sweep(
    label="'close to' distance (m)",
    values=(0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40),
    default=DISTANCE,
    build=build,
)
