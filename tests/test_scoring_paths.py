"""Scoring-layer plumbing: episode identity parsing and asset-layout metadata resolution."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from robotarena360.scoring import loader
from robotarena360.scoring import paths as spaths
from robotarena360.scoring.registry import available_tasks, has_task, load_task
from robotarena360.scoring.scene import SceneMetaError, load_scene


@pytest.mark.parametrize(
    "folder,expected",
    [
        ("droid2_20260905_210948_gr00t", "gr00t"),
        ("droid2_20260905_210948_pi_official_droid_jointpos", "pi"),  # legacy alias wins
        ("droid820_20260905_210948_cosmos3", "cosmos3"),
        ("droid820_20260820_180741_gr00t_default", "gr00t"),  # legacy suffix
        ("droid1034_20260819_003825_galaxea_default", "galaxea"),
        ("droid2_20260905_210948_rldx", "rldx"),
    ],
)
def test_policy_from_folder(folder, expected):
    assert loader.policy_from_folder(folder) == expected


def test_episode_identity_includes_episode_token(tmp_path):
    p = tmp_path / "droid2_20260905_210948_gr00t" / "droid2_20260905_210948_franka_ep03_gr00t_fail_sim_stats.npz"
    ident = loader.parse_episode_path(p)
    assert (ident.scene, ident.policy, ident.run, ident.episode) == ("droid2", "gr00t", "20260905_210948", "ep03")
    assert ident.key == "droid2/gr00t/20260905_210948/ep03"


def test_find_episodes_is_recursive(tmp_path):
    for sub in ("a/droid2_20260905_000000_gr00t", "b/c/droid7_20260905_000001_gr00t"):
        d = tmp_path / sub
        d.mkdir(parents=True)
        (d / f"{d.name.rsplit('_', 1)[0]}_franka_ep00_gr00t_fail_sim_stats.npz").write_bytes(b"")
    found = loader.find_episodes(root=tmp_path)
    assert [p.name.split("_")[0] for p in found] == ["droid2", "droid7"]
    assert len(loader.find_episodes("droid7", root=tmp_path)) == 1


def test_from_arrays_wraps_in_memory_data():
    data = {
        "step": np.arange(10, dtype=np.int32),
        "env_dt": np.full(10, 0.02, dtype=np.float32),
        "object_names": np.array(["obj_a"]),
        "object_bbox_world": np.zeros((10, 1, 2, 3), dtype=np.float32),
    }
    ep = loader.Episode.from_arrays(data, loader.EpisodeId("droid2", "gr00t", "20260905_000000", "ep00"))
    assert ep.T == 10 and ep.n_objects == 1 and ep.dt == pytest.approx(0.02)


def test_task_specs_cover_the_benchmark():
    import yaml

    bench = yaml.safe_load(open(Path(__file__).parents[1] / "robotarena360" / "configs" / "scenes" / "droid_benchmark.yaml"))["scenes"]
    missing = [s for s in bench if not has_task(s)]
    assert not missing, f"benchmark scenes without a task spec: {missing}"
    assert set(bench) <= set(available_tasks())
    task = load_task("droid820")
    assert task.scene == "droid820"


def _fake_scene(root: Path, scene: str, *, rows_at_root: bool) -> None:
    meta = root / scene / "metadata"
    (meta / "masks").mkdir(parents=True)
    (root / scene / "alignment").mkdir(parents=True)
    (meta / "lang.txt").write_text("pick up the tape\n")
    rows = [{"object_name": "tape", "width": 0.05, "height": 0.02, "length": 0.05, "mass": 0.1}]
    (meta / "masks" / "result.json").write_text(json.dumps([{"object_name": "tape"}]))
    target = (meta / "physical_properties.json") if rows_at_root else (meta / "masks" / "physical_properties.json")
    target.write_text(json.dumps(rows))
    (root / scene / "alignment" / "operation_surface_plane_fit.json").write_text(json.dumps({
        "selected": {"center": [0.5, 0, 0], "size": [1, 1, 0.02], "extents": [0.5, 0.5],
                     "basis_u": [1, 0, 0], "basis_v": [0, 1, 0], "plane_normal": [0, 0, 1]}
    }))


def test_scene_metadata_from_asset_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOTARENA360_ASSETS", str(tmp_path))
    (tmp_path / "_global").mkdir()
    _fake_scene(tmp_path, "droid8", rows_at_root=False)
    _fake_scene(tmp_path, "droid17", rows_at_root=True)  # droid17/37/41/45 carry the file at the root
    load_scene.cache_clear()
    for scene in ("droid8", "droid17"):
        meta = load_scene(scene, 1, root=str(tmp_path))
        assert meta.instruction == "pick up the tape"
        assert meta.objects[0].name == "tape" and meta.objects[0].mass == pytest.approx(0.1)
        assert spaths.plane_fit_json(scene, tmp_path).exists()
    with pytest.raises(SceneMetaError):
        load_scene("droid8", 5, root=str(tmp_path))  # more npz objects than rows: unsafe binding


def test_task_mapping_takes_precedence_over_lang_txt(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOTARENA360_ASSETS", str(tmp_path))
    (tmp_path / "_global").mkdir()
    (tmp_path / "_global" / "task_mapping.json").write_text(json.dumps({"droid8": "pick up the tape roll"}))
    _fake_scene(tmp_path, "droid8", rows_at_root=False)
    load_scene.cache_clear()
    assert load_scene("droid8", 1, root=str(tmp_path)).instruction == "pick up the tape roll"


def test_assets_root_resolution_order(tmp_path, monkeypatch):
    from robotarena360 import paths as ra_paths

    explicit = tmp_path / "explicit"; explicit.mkdir()
    env_dir = tmp_path / "env"; env_dir.mkdir()
    monkeypatch.setenv("ROBOTARENA360_ASSETS", str(env_dir))
    assert ra_paths.resolve_assets_root(str(explicit)) == str(explicit)
    assert ra_paths.resolve_assets_root(None) == str(env_dir)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        ra_paths.resolve_assets_root(str(tmp_path / "nope"))
    monkeypatch.delenv("ROBOTARENA360_ASSETS")
    monkeypatch.setattr(ra_paths, "DEFAULT_ASSETS_ROOT", str(tmp_path / "default-missing"))
    with pytest.raises(FileNotFoundError, match="download_assets"):
        ra_paths.resolve_assets_root(None)
    default = tmp_path / "default"; default.mkdir()
    monkeypatch.setattr(ra_paths, "DEFAULT_ASSETS_ROOT", str(default))
    assert ra_paths.resolve_assets_root(None) == str(default)


def test_local_yaml_is_merged_before_user_overrides(tmp_path, monkeypatch):
    from robotarena360 import config as ra_config

    # Not in the real configs folder, where any `ra360` started meanwhile would pick it up.
    local = tmp_path / "local.yaml"
    monkeypatch.delenv(ra_config.LOCAL_CONFIG_ENV, raising=False)
    monkeypatch.setattr(ra_config, "LOCAL_CONFIG", str(local))
    local.write_text("assets:\n  root: /from/local\nrun:\n  output_root: /from/local/results\n")
    cfg = ra_config.load_config(policy="gr00t")
    assert cfg["assets"]["root"] == "/from/local"
    cfg = ra_config.load_config(policy="gr00t", overrides=["assets.root=/from/set"])
    assert cfg["assets"]["root"] == "/from/set" and cfg["run"]["output_root"] == "/from/local/results"
