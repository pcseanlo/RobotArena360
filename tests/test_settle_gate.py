from __future__ import annotations

import numpy as np
import pytest

from robotarena360.physics.settle_gate import SettleGate


def test_first_action_is_always_ready():
    gate = SettleGate()
    assert gate.ready(np.zeros(7), None)
    assert gate.ready(None, np.zeros(7))


def test_below_threshold_is_ready_and_records_error():
    gate = SettleGate(threshold_rad=0.02)
    assert gate.ready(np.zeros(7), np.full(7, 0.01))
    assert gate.last_error_rad == pytest.approx(0.01)


def test_waits_until_threshold_or_timeout():
    gate = SettleGate(threshold_rad=0.02, max_wait_steps=3)
    far = np.full(7, 0.1)
    for _ in range(3):
        assert not gate.ready(np.zeros(7), far)
        gate.note_wait()
    assert gate.ready(np.zeros(7), far)  # timeout releases the action
    assert gate.timeouts == 1
    assert gate.note_consume() == 3
    assert gate.wait_steps == 0
    assert gate.total_wait_steps == 3


def test_settling_mid_wait_releases_early():
    gate = SettleGate(threshold_rad=0.02, max_wait_steps=25)
    assert not gate.ready(np.zeros(7), np.full(7, 0.1))
    gate.note_wait()
    assert gate.ready(np.full(7, 0.095), np.full(7, 0.1))
    assert gate.note_consume() == 1
    assert gate.timeouts == 0


def test_bad_target_fails_open(capsys):
    gate = SettleGate()
    nan_target = np.full(7, np.nan)
    assert gate.ready(np.zeros(7), nan_target)
    assert gate.ready(np.zeros(7), np.zeros(6))  # shape mismatch
    assert "failing open" in capsys.readouterr().out


def test_uses_max_joint_error_not_mean():
    gate = SettleGate(threshold_rad=0.02)
    target = np.zeros(7)
    target[3] = 0.05
    assert not gate.ready(np.zeros(7), target)


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        SettleGate(threshold_rad=0.0)
    with pytest.raises(ValueError):
        SettleGate(max_wait_steps=-1)
