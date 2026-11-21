"""Reset-time object settle (robotarena360.physics.object_settle) against a toy physics env.

The toy entity falls under gravity at the 20 ms control step, drifts sideways while airborne and
tips over if it lands faster than ``TIP_SPEED``. That is the failure the settle prevents: an object
loaded above its resting height falls during the warmup and lands on its side.
"""

from __future__ import annotations

import argparse

import numpy as np
import pytest

from robotarena360.physics import object_settle as settle

DT = 0.02
SUBSTEPS = 5  # sim_dt 4 ms x decimation 5, as the benchmark plant
G = 9.81
TIP_SPEED = 0.5  # m/s
UPRIGHT = (1.0, 0.0, 0.0, 0.0)
ON_SIDE = (np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0)  # 90 deg about x


class ToyEntity:
    def __init__(self, pos, rest_z, quat=UPRIGHT):
        self.pos = np.array(pos, dtype=float)
        self.quat = np.array(quat, dtype=float)
        self.vz = 0.0
        self.rest_z = rest_z

    def get_pos(self, relative=True):
        assert relative
        return self.pos.copy()

    def get_quat(self, relative=True):
        assert relative
        return self.quat.copy()

    def set_pos(self, pos, relative=True):
        assert relative
        self.pos = np.array(pos, dtype=float)

    def set_quat(self, quat, relative=True):
        assert relative
        self.quat = np.array(quat, dtype=float)

    def zero_all_dofs_velocity(self):
        self.vz = 0.0

    def step(self):
        h = DT / SUBSTEPS
        for _ in range(SUBSTEPS):
            if self.pos[2] <= self.rest_z and self.vz == 0.0:
                return
            self.vz -= G * h
            self.pos[2] += self.vz * h
            self.pos[0] += 0.0004  # airborne drift
            if self.pos[2] <= self.rest_z:
                if -self.vz > TIP_SPEED:
                    self.quat = np.array(ON_SIDE)
                self.pos[2] = self.rest_z
                self.vz = 0.0


class ToyEnv:
    def __init__(self, **entities):
        self.entities = dict(entities)
        self.steps = 0

    def step(self, action):
        assert action is None
        self.steps += 1
        for entity in self.entities.values():
            entity.step()


def _env(height):
    return ToyEnv(tiger=ToyEntity((0.6, -0.1, height), rest_z=0.0))


def test_free_drop_from_load_height_tips_the_object_over():
    env = _env(0.05)
    report = settle.settle_objects(env, ["tiger"], steps=150, mode="free")
    (tiger,) = report.objects
    assert report.hold_steps == 0 and env.steps == 150
    assert tiger.tilt == pytest.approx(90.0, abs=1e-6)
    assert tiger.unstable


def test_upright_hold_lands_the_object_at_its_commanded_pose():
    env = _env(0.05)
    report = settle.settle_objects(env, ["tiger"], steps=150, mode="upright", hold_steps=20)
    (tiger,) = report.objects
    assert tiger.tilt == pytest.approx(0.0, abs=1e-9)
    assert tiger.xy_drift == pytest.approx(0.0, abs=1e-12)
    assert tiger.settled_pos[2] == pytest.approx(0.0)
    assert tiger.tilt_after_release == pytest.approx(0.0, abs=1e-9)
    assert not tiger.unstable


def test_hold_extends_until_rest_for_drops_longer_than_the_minimum_hold():
    # Zeroing velocity each step leaves ~2.4 mm of descent per step; 15 cm needs ~64 steps.
    env = _env(0.15)
    report = settle.settle_objects(env, ["tiger"], steps=150, mode="upright", hold_steps=20)
    assert 40 < report.hold_steps < 150
    assert report.free_steps == 130
    assert env.steps == report.hold_steps + report.free_steps
    assert report.objects[0].tilt == pytest.approx(0.0, abs=1e-9)


def test_lab_semantics_hold_exactly_the_minimum_and_can_still_tip():
    env = _env(0.15)
    report = settle.settle_objects(
        env, ["tiger"], steps=150, mode="upright", hold_steps=20, hold_until_rest=False
    )
    assert report.hold_steps == 20 and env.steps == 150
    # Released ~10 cm above the support: lands at ~1.4 m/s and tips.
    assert report.objects[0].tilt == pytest.approx(90.0, abs=1e-6)


def test_object_already_at_rest_holds_only_the_minimum():
    env = _env(0.0)
    report = settle.settle_objects(env, ["tiger"], steps=150, mode="upright", hold_steps=20)
    assert report.hold_steps == 20
    assert report.objects[0].residual_motion == pytest.approx(0.0)


def test_hold_is_capped_at_steps():
    env = _env(10.0)
    report = settle.settle_objects(env, ["tiger"], steps=30, mode="gentle", hold_steps=5)
    assert report.hold_steps == 30 and report.free_steps == 25


def test_missing_entities_are_reported_and_unknown_modes_refused():
    env = _env(0.0)
    report = settle.settle_objects(env, ["tiger", "ghost"], steps=10, mode="upright", hold_steps=2)
    assert [o.safe_key for o in report.objects] == ["tiger"]
    assert report.missing == ["ghost"]
    assert any("ghost" in line for line in report.log_lines())
    with pytest.raises(ValueError):
        settle.settle_objects(env, ["tiger"], mode="sideways")


def test_flags_default_off_and_negatable():
    parser = argparse.ArgumentParser()
    settle.add_evaluator_arguments(parser)
    args = parser.parse_args([])
    assert args.object_settle_on_reset is False
    assert args.object_settle_hold_until_rest is True
    assert (args.object_settle_mode, args.object_settle_hold_steps, args.object_settle_steps) == ("free", 20, 50)
    args = parser.parse_args(
        ["--object-settle-on-reset", "--object-settle-mode", "upright", "--object-settle-steps", "150",
         "--no-object-settle-hold-until-rest"]
    )
    assert args.object_settle_on_reset and args.object_settle_mode == "upright"
    assert args.object_settle_steps == 150 and args.object_settle_hold_until_rest is False
