"""Every leaf of every shipped config maps to a flag the evaluator defines.

``config.build_argv`` skips ``null`` leaves and argparse only sees the flags that are emitted, so
a key whose evaluator flag was removed would otherwise go unnoticed until someone sets it. The
evaluator's flags are read from its source with ``ast`` (importing it needs CUDA).
"""
from __future__ import annotations

import ast
import glob
import os
from collections.abc import Mapping

import pytest

from robotarena360 import config as ra_config

_PACKAGE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "robotarena360")
# Modules whose ``add_argument`` calls build the evaluator's parser.
_PARSER_SOURCES = (
    "evaluator.py",
    os.path.join("render", "nyx_visual_calibration.py"),
    os.path.join("physics", "object_settle.py"),
)
# The sections build_argv emits, in its order.
_ARGV_SECTIONS = ("assets", "policy", "physics", "render", "nyx", "recording", "sysid", "scoring")


def _evaluator_flags() -> set[str]:
    flags: set[str] = set()
    for relative in _PARSER_SOURCES:
        path = os.path.join(_PACKAGE, relative)
        with open(path, encoding="utf-8") as handle:
            tree = ast.parse(handle.read(), filename=path)
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument"):
                continue
            names = [
                arg.value
                for arg in node.args
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--")
            ]
            flags.update(names)
            action = next((kw.value for kw in node.keywords if kw.arg == "action"), None)
            if getattr(action, "attr", getattr(action, "id", None)) == "BooleanOptionalAction":
                flags.update(f"--no-{name[2:]}" for name in names)
    return flags


def _leaf_flags(cfg: Mapping, section: str):
    """``(dotted key, flag)`` for every leaf build_argv could emit, ``null`` leaves included."""
    node = ra_config.get_path(cfg, section)
    if not isinstance(node, Mapping):
        return
    for key, value in node.items():
        dotted = f"{section}.{key}"
        if dotted in ra_config.RUNNER_ONLY_KEYS or section in ra_config.RUNNER_ONLY_KEYS:
            continue
        if isinstance(value, Mapping):
            yield from _leaf_flags(cfg, dotted)
        elif dotted in ra_config.BOOL_FLAGS:
            for flag in ra_config.BOOL_FLAGS[dotted]:
                if flag:
                    yield dotted, flag
        else:
            yield dotted, ra_config._flag_name(key, section)


def _policy_names() -> list[str]:
    pattern = os.path.join(_PACKAGE, "configs", "policies", "*.yaml")
    return sorted(os.path.splitext(os.path.basename(path))[0] for path in glob.glob(pattern))


def _visual_profiles() -> list[str]:
    pattern = os.path.join(_PACKAGE, "configs", "visual", "*.yaml")
    return sorted(os.path.splitext(os.path.basename(path))[0] for path in glob.glob(pattern))


@pytest.fixture(scope="module")
def evaluator_flags() -> set[str]:
    flags = _evaluator_flags()
    assert "--model" in flags and "--nyx-shadow-mode" in flags  # the scan found the parser
    return flags


@pytest.mark.parametrize("visual_profile", _visual_profiles())
@pytest.mark.parametrize("policy", _policy_names())
def test_every_config_leaf_is_an_evaluator_flag(policy, visual_profile, evaluator_flags, tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOTARENA360_ASSETS", str(tmp_path))
    cfg = ra_config.load_config(policy=policy, overrides=[f"render.visual_profile={visual_profile}"])
    unknown = {
        dotted: flag
        for section in _ARGV_SECTIONS
        for dotted, flag in _leaf_flags(cfg, section)
        if flag not in evaluator_flags
    }
    assert not unknown, f"config keys mapping to flags the evaluator does not define: {unknown}"

    extra = [
        token
        for token in (ra_config.get_path(cfg, "policy.extra_args") or [])
        if str(token).startswith("--") and token not in evaluator_flags
    ]
    assert not extra, f"policy.extra_args names unknown flags: {extra}"
