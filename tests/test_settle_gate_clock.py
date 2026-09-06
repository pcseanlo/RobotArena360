"""PolicyActionClock schedule regression.

Default mode must be byte-identical to the pre-settle-gate behaviour (absolute
``action_index * period`` grid, including the post-delay cascade); settle mode
must measure each deadline from the actual consume time.

The evaluator module needs CUDA at import time, so the class is extracted from
the source file with ``ast`` and executed standalone — the tests run against
the real class body without the simulator stack.
"""
from __future__ import annotations

import ast
import os

import pytest

_EVALUATOR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "robotarena360",
    "evaluator.py",
)


def _load_policy_action_clock():
    with open(_EVALUATOR, encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=_EVALUATOR)
    node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PolicyActionClock"
    )
    module = ast.Module(body=[node], type_ignores=[])
    namespace: dict = {}
    exec("import math\nfrom dataclasses import dataclass\n", namespace)
    exec(compile(module, _EVALUATOR, "exec"), namespace)
    return namespace["PolicyActionClock"]


PolicyActionClock = _load_policy_action_clock()

PERIOD = 0.064
DT = 0.02


def _drive(clock, n_ticks: int, hold_until_tick: int | None = None):
    """Tick the clock, consuming whenever due (optionally suppressing consumption
    until ``hold_until_tick`` to emulate a settle wait). Returns consume ticks."""
    consumed = []
    for tick in range(n_ticks):
        blocked = hold_until_tick is not None and tick < hold_until_tick and clock.action_index >= 1
        if clock.action_due and not blocked:
            clock.consume_action()
            consumed.append(tick)
        clock.advance()
    return consumed


def test_default_mode_keeps_absolute_grid():
    clock = PolicyActionClock(action_period_s=PERIOD, control_dt_s=DT)
    consumed = _drive(clock, 40)
    # 0.064 s on a 0.02 s grid: deadlines at 0, 0.064, 0.128, ... -> ticks 0,4,7,10,13,16
    assert consumed[:6] == [0, 4, 7, 10, 13, 16]
    assert clock.next_action_time_s == pytest.approx(clock.action_index * PERIOD)


def test_default_mode_cascades_after_delay():
    """Regression: the legacy clock catches up with a burst after a delayed consume."""
    clock = PolicyActionClock(action_period_s=PERIOD, control_dt_s=DT)
    consumed = _drive(clock, 40, hold_until_tick=20)
    assert consumed[0] == 0
    # blocked over ticks 1..19, then the backlog (deadlines 0.064..) fires on
    # consecutive ticks 20,21,22,... until the absolute grid catches up.
    assert consumed[1:6] == [20, 21, 22, 23, 24]


def test_settle_mode_matches_default_when_never_delayed():
    default = PolicyActionClock(action_period_s=PERIOD, control_dt_s=DT)
    settle = PolicyActionClock(action_period_s=PERIOD, control_dt_s=DT, settle_mode=True)
    assert _drive(default, 40) == _drive(settle, 40)


def test_settle_mode_has_no_cascade():
    clock = PolicyActionClock(action_period_s=PERIOD, control_dt_s=DT, settle_mode=True)
    consumed = _drive(clock, 40, hold_until_tick=20)
    assert consumed[0] == 0
    # Action 1 was first due at tick 4 (0.08 s) and released at tick 20
    # (0.40 s): slip = 0.32 s. The ideal 15.6 Hz grid continues shifted by the
    # slip: 0.128+0.32=0.448 -> tick 23, 0.192+0.32=0.512 -> tick 26.
    assert consumed[1:4] == [20, 23, 26]
    assert clock.settle_slip_s == pytest.approx(0.32)


def test_settle_mode_preserves_cadence_after_slip():
    """After a wait the inter-action spacing returns to the ideal 3.2-tick average."""
    clock = PolicyActionClock(action_period_s=PERIOD, control_dt_s=DT, settle_mode=True)
    consumed = _drive(clock, 120, hold_until_tick=20)
    later = consumed[2:]
    spacing = [b - a for a, b in zip(later, later[1:])]
    assert set(spacing) <= {3, 4}
    assert sum(spacing) / len(spacing) == pytest.approx(3.2, abs=0.1)


def test_default_mode_is_the_default():
    clock = PolicyActionClock(action_period_s=PERIOD, control_dt_s=DT)
    assert clock.settle_mode is False


def test_metadata_keys_unchanged_in_default_mode():
    clock = PolicyActionClock(action_period_s=PERIOD, control_dt_s=DT)
    assert set(clock.consume_action()) == {"action_index", "scheduled_time_s", "actual_time_s"}
    settle = PolicyActionClock(action_period_s=PERIOD, control_dt_s=DT, settle_mode=True)
    meta = settle.consume_action()
    assert "settle_slip_s" in meta and meta["settle_slip_s"] == pytest.approx(0.0)
