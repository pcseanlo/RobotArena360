"""droid980 — "Stack 3 cups together"."""

from itertools import permutations

from robotarena360.scoring.archetypes import W_APPROACH, W_ENGAGE
from robotarena360.scoring.primitives import (
    approach,
    engaged,
    lift,
    settled,
    soft_and,
    soft_reach,
    soft_settled,
    soft_stack_pair,
    soft_transport,
    stack_pair,
    transport_xy,
)
from robotarena360.scoring.spec import Stage, TaskGroup, TaskSpec

# 0 yellow cup  1 orange cup  2 blue cup  3 white connector  4 white stick
CUPS = {0: "yellow", 1: "orange", 2: "blue"}


def _variant(bottom: int, middle: int, top: int) -> TaskSpec:
    """One tower ordering: ``middle`` onto ``bottom``, then ``top`` onto ``middle``."""
    stages = (
        Stage("approach", approach(middle), W_APPROACH, soft=soft_reach(middle)),
        Stage("engage", engaged(middle), W_ENGAGE, ("approach",)),
        Stage("lift", lift(middle, 0.05), 0.05, ("engage",)),
        Stage(
            "transport",
            transport_xy(middle, bottom),
            0.15,
            ("engage",),
            soft=soft_transport(middle, bottom),
        ),
        Stage(
            "stack_1",
            stack_pair(middle, bottom) & settled(middle),
            0.35,
            ("transport",),
            soft=soft_and(soft_stack_pair(middle, bottom), soft_settled(middle)),
        ),
        Stage("engage_2", engaged(top), 0.05, ("stack_1",), soft=soft_reach(top)),
        Stage(
            "transport_2",
            transport_xy(top, middle),
            0.05,
            ("engage_2",),
            soft=soft_transport(top, middle),
        ),
        Stage(
            "stack_2",
            stack_pair(top, middle) & settled(top),
            0.27,
            ("transport_2",),
            soft=soft_and(soft_stack_pair(top, middle), soft_settled(top)),
        ),
    )
    return TaskSpec(
        scene="droid980",
        instruction="Stack 3 cups together",
        objects={"bottom": bottom, "middle": middle, "top": top},
        stages=stages,
        terminal="stack_2",
        notes=f"{CUPS[top]} on {CUPS[middle]} on {CUPS[bottom]}",
    )


TASK = TaskGroup(
    scene="droid980",
    instruction="Stack 3 cups together",
    variants=tuple(_variant(b, m, t) for b, m, t in permutations(CUPS)),
    notes=(
        "Full success needs a 3-tall tower, so the first pair is worth 0.35 and the second "
        "0.27; all six orderings are scored and the best is kept."
    ),
)
