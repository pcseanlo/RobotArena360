"""droid28 — "Take the object and scrub the inside of the jug"."""

from robotarena360.scoring.archetypes import scrub
from robotarena360.scoring.spec import TaskSpec

# 0 metal thermos  1 bottle brush  2 scissors  3 white lid
# "the jug" -> metal thermos (0), the only vessel, and 31cm tall. "the object" is the tool
# to scrub with -> bottle brush (1), which is what a thermos is scrubbed with.
BRUSH, JUG = 1, 0

stages, terminal = scrub(BRUSH, JUG)

TASK = TaskSpec(
    scene="droid28",
    instruction="Take the object and scrub the inside of the jug",
    objects={"brush": BRUSH, "jug": JUG},
    stages=stages,
    terminal=terminal,
    proxy_success=True,
    notes=(
        "Proxy success: with no contact data, scrubbing is repeated motion inside the "
        "thermos mouth whose path length far exceeds its net displacement. The thermos "
        "stands 31cm tall, so the brush must be lifted well clear before insertion."
    ),
)
