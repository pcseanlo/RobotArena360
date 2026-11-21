"""Evaluator code that adapts to Eden's robotarena360 branch merged with main.

``WeldFromGripperDecision`` (the weld follows the env gripper term's decision), ``scaled_splat_ply``
(Nyx ignores ``PCDOptions.scale``, eden#1246) and the pi DROID setups' policy-clock period check.

The evaluator module needs CUDA at import time, so, as in ``test_settle_gate_clock.py``, the
definitions are extracted from the source file with ``ast`` and executed standalone.
"""
from __future__ import annotations

import ast
import math
import os

import numpy as np
import pytest

_EVALUATOR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "robotarena360",
    "evaluator.py",
)


def _load(*names: str, preamble: str = "") -> dict:
    with open(_EVALUATOR, encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=_EVALUATOR)
    nodes = [
        node
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
    ]
    assert sorted(node.name for node in nodes) == sorted(names)
    namespace: dict = {}
    exec(preamble, namespace)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), _EVALUATOR, "exec"), namespace)
    return namespace


# ---------------------------------------------------------------------------
# WeldFromGripperDecision
# ---------------------------------------------------------------------------


class _Term:
    """A gripper term exposing the attributes ``WeldFromGripperDecision`` reads."""

    def __init__(self, measured: float = 0.0, **attrs) -> None:
        self.measured = measured
        for key, value in attrs.items():
            setattr(self, key, value)

    def _measured_closedness(self):
        import torch

        return torch.tensor([self.measured])


class RobotArenaGripperController:
    """Stand-in named like open-pi-zero's term, which has no ``input`` attribute."""


def _weld_follower():
    pytest.importorskip("torch")
    return _load("WeldFromGripperDecision", preamble="import torch\n")["WeldFromGripperDecision"]


def _follow(weld, values) -> list[bool]:
    import torch

    return [bool(weld(torch.tensor([[value]], dtype=torch.float32))[0, 0]) for value in values]


def test_weld_follows_strict_closedness_threshold() -> None:
    weld = _weld_follower()(_Term(input="closedness", threshold=0.5))
    assert _follow(weld, [0.2, 0.5, 0.51, 0.49]) == [False, False, True, False]


def test_weld_seeds_missing_command_from_measured_gripper_then_holds() -> None:
    term = _Term(measured=1.0, input="closedness", threshold=0.5)
    weld = _weld_follower()(term)
    assert _follow(weld, [float("nan")]) == [True]  # no command yet: the measured gripper
    weld.reset()
    term.measured = 0.0
    assert _follow(weld, [0.9, float("nan")]) == [True, True]  # on_missing="hold" keeps the last


def test_weld_follows_continuous_snap_term_and_reseeds_every_miss() -> None:
    term = _Term(
        measured=0.1,
        input="closedness",
        threshold=0.5,
        continuous=True,
        snap_threshold=0.8,
        on_missing="measured",
    )
    weld = _weld_follower()(term)
    assert _follow(weld, [0.3, 0.6, float("nan")]) == [False, True, False]
    # In continuous mode the weld threshold, not the term's, decides a partial close.
    strict = _weld_follower()(term, threshold=0.7)
    assert _follow(strict, [0.6, 0.85]) == [False, True]  # 0.85 snaps closed


def test_weld_follows_hysteresis_and_hold_steps() -> None:
    term = _Term(input="closedness", open_threshold=0.4, close_threshold=0.6, hold_steps=2)
    weld = _weld_follower()(term)
    assert _follow(weld, [0.5, 0.7, 0.3, 0.3, 0.3, 0.5]) == [False, True, True, False, False, False]


def test_weld_reads_openness_and_robotarena_conventions() -> None:
    follower = _weld_follower()
    assert _follow(follower(_Term(input="openness", threshold=0.5)), [0.9, 0.1]) == [False, True]
    assert _follow(follower(RobotArenaGripperController()), [0.3, -0.2]) == [True, False]


def test_weld_refuses_terms_it_cannot_mirror() -> None:
    follower = _weld_follower()
    with pytest.raises(ValueError, match="cannot follow gripper term"):
        follower(_Term(input="velocity"))
    with pytest.raises(ValueError, match="sticky"):
        follower(_Term(input="sign", sticky_repeats=3))


# ---------------------------------------------------------------------------
# scaled_splat_ply
# ---------------------------------------------------------------------------


def _scaled_splat_ply():
    pytest.importorskip("plyfile")
    return _load(
        "scaled_splat_ply", preamble="import hashlib\nimport math\nimport os\n"
    )["scaled_splat_ply"]


def _write_ply(path: str, names: tuple[str, ...]) -> np.ndarray:
    from plyfile import PlyData, PlyElement

    vertex = np.zeros(3, dtype=[(name, "f4") for name in names])
    for i, name in enumerate(names):
        vertex[name] = np.arange(3, dtype=np.float32) + i
    PlyData([PlyElement.describe(vertex, "vertex")]).write(path)
    return vertex


def test_scaled_splat_ply_bakes_positions_and_log_scales(tmp_path) -> None:
    from plyfile import PlyData

    scaled_splat_ply = _scaled_splat_ply()
    names = ("x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "opacity")
    source = str(tmp_path / "gaussian.ply")
    original = _write_ply(source, names)
    cache = str(tmp_path / "cache")

    out = scaled_splat_ply(source, 0.5, cache_dir=cache)
    assert os.path.dirname(out) == cache
    vertex = PlyData.read(out)["vertex"].data
    for name in ("x", "y", "z"):
        np.testing.assert_allclose(vertex[name], original[name] * 0.5)
    for name in ("scale_0", "scale_1", "scale_2"):
        np.testing.assert_allclose(vertex[name], original[name] + math.log(0.5), rtol=1e-6)
    for name in ("rot_0", "opacity"):
        np.testing.assert_array_equal(vertex[name], original[name])

    mtime = os.stat(out).st_mtime_ns
    assert scaled_splat_ply(source, 0.5, cache_dir=cache) == out  # cached, not rewritten
    assert os.stat(out).st_mtime_ns == mtime
    assert scaled_splat_ply(source, 0.25, cache_dir=cache) != out
    assert scaled_splat_ply(source, 1.0, cache_dir=cache) == source


def test_scaled_splat_ply_defaults_to_xdg_cache_home(tmp_path, monkeypatch) -> None:
    scaled_splat_ply = _scaled_splat_ply()
    source = str(tmp_path / "gaussian.ply")
    _write_ply(source, ("x", "y", "z", "scale_0"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    out = scaled_splat_ply(source, 2.0)
    assert os.path.dirname(out) == str(tmp_path / "xdg" / "robotarena360" / "scaled_splats")


def test_scaled_splat_ply_rejects_non_splat_ply_and_bad_scale(tmp_path) -> None:
    scaled_splat_ply = _scaled_splat_ply()
    source = str(tmp_path / "mesh.ply")
    _write_ply(source, ("x", "y", "z"))
    with pytest.raises(ValueError, match="scale_"):
        scaled_splat_ply(source, 2.0, cache_dir=str(tmp_path / "cache"))
    with pytest.raises(ValueError, match="positive"):
        scaled_splat_ply(source, 0.0, cache_dir=str(tmp_path / "cache"))


# ---------------------------------------------------------------------------
# Pi DROID setups on the evaluator's policy clock
# ---------------------------------------------------------------------------


class _EdenSetup:
    control_hz = 15.0

    def _check_control_period(self, policy) -> None:
        self.env_dt_checked = True


def _policy_clock_setup():
    check = _load("_PolicyClockPeriodCheck", preamble="import math\n")["_PolicyClockPeriodCheck"]
    return type("Setup", (check, _EdenSetup), {})()


class _Policy:
    policy_setup = "droid"

    def __init__(self, period_s) -> None:
        self._policy_clock_period_s = period_s


def test_policy_clock_period_replaces_env_dt_check() -> None:
    setup = _policy_clock_setup()
    setup._check_control_period(_Policy(1.0 / 15.0))
    assert not hasattr(setup, "env_dt_checked")
    with pytest.raises(ValueError, match="policy clock"):
        setup._check_control_period(_Policy(0.064))


def test_without_policy_clock_eden_env_dt_check_applies() -> None:
    setup = _policy_clock_setup()
    setup._check_control_period(_Policy(None))
    assert setup.env_dt_checked


# ---------------------------------------------------------------------------
# Object poses stay in the authored mesh frame
# ---------------------------------------------------------------------------
def test_only_fixed_surfaces_are_posed_in_the_solver_frame() -> None:
    """``relative=False`` addresses Genesis' solver frame, which for a free body sits on its centre of
    mass and principal axes (Genesis >= 1.4). Writing an object's ``default_root_quat`` there rotates it
    by its inertial alignment (droid2's tiger by 12 deg, so it toppled); the evaluator must leave free
    objects to Eden's authored-frame placement. Fixed surfaces have no inertial alignment, so theirs is
    harmless."""
    with open(_EVALUATOR, encoding="utf-8") as handle:
        source = handle.read()
    tree = ast.parse(source, filename=_EVALUATOR)
    solver_frame_receivers = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and getattr(node.func, "attr", None) in {"set_pos", "set_quat"}):
            continue
        relative = next((kw.value for kw in node.keywords if kw.arg == "relative"), None)
        if isinstance(relative, ast.Constant) and relative.value is False:
            solver_frame_receivers.append(ast.get_source_segment(source, node.func.value))
    assert solver_frame_receivers == ["env.entities[surface_name]"]
