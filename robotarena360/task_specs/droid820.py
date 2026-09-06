"""droid820 — "put lego into a bowl"."""

from robotarena360.scoring.archetypes import place_all_in
from robotarena360.scoring.spec import TaskSpec

# 0 black bowl  1 rubik's cube  2 red block  3 green block  4 yellow block
#
# "lego" names no single object. The rubik's cube (1) is a puzzle cube, not lego, and is a
# distractor. The other three (2, 3, 4) are all lego bricks, so the instruction is plural:
# all three belong in the bowl. Scored as a conjunction — the goal stage is the fraction of
# the three that are inside and settled, so one brick placed earns a third of the goal
# weight and success needs all three.
#
# (Earlier this scene was scored as a four-way choice of which single block was "the" lego,
# which credited a full success for placing one brick. Confirmed with the user: the cube is
# not lego and all three bricks are meant to go in.)
BOWL = 0
LEGO = (2, 3, 4)  # red, green, yellow bricks
CUBE = 1  # rubik's cube — not lego, must not be scored

stages, terminal = place_all_in(LEGO, BOWL)

TASK = TaskSpec(
    scene="droid820",
    instruction="put lego into a bowl",
    objects={"red_lego": 2, "green_lego": 3, "yellow_lego": 4, "bowl": BOWL},
    stages=stages,
    terminal=terminal,
    notes=(
        "Plural instruction: all three lego bricks (2,3,4) go in the bowl; the rubik's "
        "cube (1) is not lego. Goal = fraction of bricks inside and settled."
    ),
)
