"""``ra360 run`` runs each scene's evaluator in its own process and keeps going past a crash.

The evaluator itself is replaced by a recorder: these tests cover the runner's scene loop
(one ``run_evaluator`` call per scene, its argv, failure bookkeeping, ``--fail-fast``), not the
simulator.
"""

from __future__ import annotations

import json
import signal
import sys

import pytest

from robotarena360 import cli
from robotarena360 import paths as ra_paths

SCENES = ["droid2", "droid7", "droid35"]


@pytest.fixture
def fake_assets(tmp_path, monkeypatch) -> str:
    root = tmp_path / "assets"
    for scene in SCENES:
        (root / scene / "metadata").mkdir(parents=True)
    (root / "_global" / "sysid").mkdir(parents=True)
    (root / "_global" / "sysid" / "shared_sysid_v2.json").write_text("{}")
    monkeypatch.setenv("ROBOTARENA360_ASSETS", str(root))
    monkeypatch.setattr(ra_paths.ScenePaths, "missing", lambda self, *args, **kwargs: [])
    return str(root)


def _run(tmp_path, monkeypatch, codes: dict[str, int], *extra: str) -> tuple[int, list[str]]:
    calls: list[list[str]] = []

    def fake_run_evaluator(argv: list[str]) -> int:
        calls.append(argv)
        return codes.get(argv[argv.index("--scene_name") + 1], 0)

    monkeypatch.setattr(cli, "run_evaluator", fake_run_evaluator)
    rc = cli.main([
        "run", "--policy", "gr00t", "--scenes", *SCENES, "--skip-probe", "--no-score",
        "--output-root", str(tmp_path / "out"), *extra,
    ])
    return rc, [argv[argv.index("--scene_name") + 1] for argv in calls]


def test_each_scene_gets_its_own_evaluator_run(fake_assets, tmp_path, monkeypatch):
    rc, ran = _run(tmp_path, monkeypatch, {})
    assert rc == 0
    assert ran == SCENES


def test_a_crashed_scene_is_reported_and_the_rest_still_run(fake_assets, tmp_path, monkeypatch, capsys):
    rc, ran = _run(tmp_path, monkeypatch, {"droid7": -int(signal.SIGSEGV)})
    assert rc == 1
    assert ran == SCENES
    err = capsys.readouterr().err
    assert "evaluator was killed by SIGSEGV for scene droid7" in err
    assert "1 scene(s) failed: droid7" in err


def test_the_run_manifest_records_versions_config_and_every_scene(fake_assets, tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, {"droid7": 3})
    _run(tmp_path, monkeypatch, {})  # a second part, possibly within the same second
    paths = sorted((tmp_path / "out").rglob("run_manifest_*.json"))
    assert len(paths) == 2
    first, _ = sorted((json.loads(p.read_text()) for p in paths),
                      key=lambda m: m["scenes"]["droid7"]["exit_code"], reverse=True)
    assert [first["scenes"][s]["exit_code"] for s in SCENES] == [0, 3, 0]
    assert all(first["scenes"][s]["started"] <= first["scenes"][s]["finished"] for s in SCENES)
    assert len(first["scenes"]["droid2"]["assets"]) == 64
    assert first["config"]["policy"]["name"] == "gr00t"
    assert set(first["versions"]) >= {"robotarena360", "eden", "packages"}


def test_fail_fast_stops_at_the_first_failing_scene(fake_assets, tmp_path, monkeypatch, capsys):
    rc, ran = _run(tmp_path, monkeypatch, {"droid7": 1}, "--fail-fast")
    assert rc == 1
    assert ran == ["droid2", "droid7"]
    assert "evaluator exited with 1 for scene droid7" in capsys.readouterr().err


def test_run_evaluator_starts_a_fresh_interpreter(monkeypatch):
    seen: list[list[str]] = []
    monkeypatch.setattr(cli.subprocess, "call", lambda cmd: seen.append(cmd) or 0)
    assert cli.run_evaluator(["--scene_name", "droid2"]) == 0
    (cmd,) = seen
    assert cmd[0] == sys.executable
    assert cmd[1] == "-c" and "from robotarena360.evaluator import main" in cmd[2]
    assert cmd[3:] == ["--scene_name", "droid2"]
