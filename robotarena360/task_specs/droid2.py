"""droid2 — "put toy bear into black bowl"."""

from robotarena360.scoring.archetypes import place_in
from robotarena360.scoring.spec import TaskSpec

# 0 black bowl  1 white cup  2 stuffed tiger  3 dressing bottle  4 small black toy wheel
# "toy bear" -> stuffed tiger (2): the only stuffed animal; the label disagrees on species
# but nothing else in the scene is a plush toy.
BEAR, BOWL = 2, 0

stages, terminal = place_in(BEAR, BOWL, lift_dz=0.06)

TASK = TaskSpec(
    scene="droid2",
    instruction="put toy bear into black bowl",
    objects={"bear": BEAR, "bowl": BOWL},
    stages=stages,
    terminal=terminal,
    notes="Bear (11x13x7cm) barely fits the bowl mouth (15x15cm); placement is tight.",
)
