import json
from pathlib import Path

import pytest
import torch

from eden.tasks import TASK_REGISTRY
from eden.options.objects.robotarena_inf import (
    ROBOTARENA_INF_HF_DATASET,
    ROBOTARENA_INF_HF_REGISTRY,
    ROBOTARENA_INF_LOCAL_DIR,
    robotarena_inf_object,
)
from eden.tasks.robotarena_inf.bridge import scene_catalog
from eden.tasks.robotarena_inf.bridge.config import RobotArenaInfBridgeConfig, RobotArenaInfSceneMod
from eden.tasks.robotarena_inf.bridge.custom_terms import lift_object_above_ground
from eden.tasks.registry import cli_fields
from examples.projects.manipulation.robotarena_inf.inference_policy_client import (
    POLICY_EE_OFFSET,
    build_config,
    configure_open_pi_zero,
)


def test_robotarena_inf_open_pi_zero_composition():
    config = configure_open_pi_zero(RobotArenaInfBridgeConfig())

    proprio = config.observation_options.proprio.ee_pose
    ee_controller = config.action_options.ee_controller
    welding = config.action_options.welding_controller

    assert config.env_options.sim_dt == 0.005
    assert config.env_options.sim_substeps == 2
    assert config.env_options.decimation == 60
    assert config.env_options.max_collision_pairs == 150
    assert config.env_options.use_gjk_collision is False
    assert proprio.params["ee_link_offset_pos"] == POLICY_EE_OFFSET
    assert ee_controller.name == "open_pi_zero_ik_pose_controller"
    assert ee_controller.ee_link_offset_pos == POLICY_EE_OFFSET
    assert welding.name == "robot_arena_welding"
    assert welding.ignore_entities_name == ["plane", "ground_pad"]


def test_robotarena_inf_can_select_generic_eden_welding():
    config = configure_open_pi_zero(RobotArenaInfBridgeConfig(), compatibility="eden")
    assert config.action_options.welding_controller.name == "parallel_jaw_welding"


def test_robotarena_inf_scene_restores_ground_pad_and_startup_corrections(tmp_path, monkeypatch):
    _write_scene_fixture(tmp_path, "scene35")
    _redirect_scene_assets(monkeypatch, tmp_path)
    config = build_config("scene35")
    assert "ground_pad" in config.scene_options.keys()
    assert config.scene_options.ground_pad.size == (2.0, 2.0, 0.01)
    assert config.scene_options.ground_pad.default_root_pos == (0.0, 0.0, -0.005)
    assert config.scene_options.plane.default_root_pos == (0.0, 0.0, -0.011)
    assert config.event_options.lift_obj_0.params["clearance"] == 0.001
    overlap = config.event_options.resolve_object_overlaps
    assert overlap.params["clearance"] == 0.005
    assert overlap.params["max_passes"] == 5
    assert config.scene_options.robot.default_dofs_kp["waist"] == 3600.0


def _write_scene_fixture(root: Path, scene_name: str, *, include_mesh: bool = True) -> None:
    scene_dir = root / "bridge" / scene_name
    objects_dir = scene_dir / "objects"
    objects_dir.mkdir(parents=True)
    (scene_dir / "background.png").write_bytes(b"png")
    if include_mesh:
        (objects_dir / "obj_0.glb").write_bytes(b"glb")
    (scene_dir / "scene_meta.json").write_text(
        json.dumps(
            {
                "name": scene_name,
                "language_instruction": "move the object",
                "objects": [
                    {
                        "name": "object",
                        "slug": "obj_0",
                        "mesh_path": "objects/obj_0.glb",
                        "pos": [0.0, 0.0, 0.0],
                        "quat": [1.0, 0.0, 0.0, 0.0],
                        "scale": 1.0,
                        "mass": 0.1,
                        "friction": 0.5,
                    }
                ],
                "cam_intrinsic": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "cam_extrinsic": [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                "background_image": "background.png",
                "has_binary_success_metric": False,
                "binary_success_source": "",
                "binary_success_target": "",
            }
        )
    )


def _redirect_scene_assets(monkeypatch, root: Path) -> None:
    monkeypatch.setattr(scene_catalog, "ASSET_ROOT", root / "bridge")
    monkeypatch.setattr(scene_catalog, "ROBOTARENA_INF_LOCAL_DIR", str(root))
    scene_catalog.load_scene.cache_clear()
    scene_catalog.list_scenes.cache_clear()


def test_robotarena_inf_asset_source_mapping():
    assert ROBOTARENA_INF_HF_REGISTRY == "Kashu7100"
    assert ROBOTARENA_INF_HF_DATASET == "eden_robotarena_inf"
    assert Path(ROBOTARENA_INF_LOCAL_DIR).name == "robotarena_inf"

    options = robotarena_inf_object(
        file="bridge/scene14/objects/obj_0.glb",
        pos=(0.0, 0.0, 0.0),
        quat=(1.0, 0.0, 0.0, 0.0),
        scale=1.0,
        friction=0.5,
    )
    assert options.registry == ROBOTARENA_INF_HF_REGISTRY
    assert options.dataset == ROBOTARENA_INF_HF_DATASET
    assert options.local_dir == ROBOTARENA_INF_LOCAL_DIR


def test_robotarena_inf_clean_task_rename_and_unrestricted_scene_argument():
    assert TASK_REGISTRY.get("robotarena_inf_bridge") is RobotArenaInfBridgeConfig
    with pytest.raises(KeyError):
        TASK_REGISTRY.get("robot_arena_bridge")
    scene_field = next(field for field in cli_fields(RobotArenaInfSceneMod) if field[0] == "scene")
    assert scene_field[1] is str


def test_robotarena_inf_complete_scene_skips_download(tmp_path, monkeypatch):
    _write_scene_fixture(tmp_path, "scene_complete")
    _redirect_scene_assets(monkeypatch, tmp_path)

    def fail_download(**_kwargs):
        raise AssertionError("complete local scenes must not contact Hugging Face")

    monkeypatch.setattr(scene_catalog, "_snapshot_download_ddp", fail_download)
    spec = scene_catalog.load_scene("scene_complete")
    assert spec.name == "scene_complete"
    assert spec.objects[0].mesh_path.endswith("bridge/scene_complete/objects/obj_0.glb")


def test_robotarena_inf_missing_scene_downloads_only_selected_scene(tmp_path, monkeypatch):
    _redirect_scene_assets(monkeypatch, tmp_path)
    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        _write_scene_fixture(tmp_path, "scene_remote")
        return str(tmp_path)

    monkeypatch.setattr(scene_catalog, "_snapshot_download_ddp", fake_download)
    spec = scene_catalog.load_scene("scene_remote")

    assert spec.name == "scene_remote"
    assert calls == [
        {
            "repo_type": "dataset",
            "repo_id": "Kashu7100/eden_robotarena_inf",
            "allow_patterns": "bridge/scene_remote/**",
            "local_dir": str(tmp_path),
        }
    ]


def test_robotarena_inf_incomplete_scene_is_repaired(tmp_path, monkeypatch):
    _write_scene_fixture(tmp_path, "scene_partial", include_mesh=False)
    _redirect_scene_assets(monkeypatch, tmp_path)
    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        (tmp_path / "bridge" / "scene_partial" / "objects" / "obj_0.glb").write_bytes(b"glb")
        return str(tmp_path)

    monkeypatch.setattr(scene_catalog, "_snapshot_download_ddp", fake_download)
    spec = scene_catalog.load_scene("scene_partial")
    assert Path(spec.objects[0].mesh_path).is_file()
    assert calls[0]["allow_patterns"] == "bridge/scene_partial/**"


def test_robotarena_inf_download_error_identifies_remote_and_local_scene(tmp_path, monkeypatch):
    _redirect_scene_assets(monkeypatch, tmp_path)

    def fail_download(**_kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(scene_catalog, "_snapshot_download_ddp", fail_download)
    with pytest.raises(
        FileNotFoundError,
        match=r"scene_missing.*Kashu7100/eden_robotarena_inf.*robotarena_inf/bridge/scene_missing",
    ) as exc_info:
        scene_catalog.load_scene("scene_missing")
    assert str(tmp_path) not in str(exc_info.value)


def test_robotarena_inf_rejects_path_like_scene_names(tmp_path, monkeypatch):
    _redirect_scene_assets(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="Invalid RobotArena Inf scene name"):
        scene_catalog.load_scene("../scene14")


def test_ground_lift_uses_built_aabb_and_only_moves_up():
    class DummyEntity:
        def __init__(self, z_min):
            self.pos = torch.tensor([[0.2, -0.1, 0.0]])
            self.z_min = z_min

        def get_AABB(self):
            return torch.tensor([[[0.0, 0.0, self.z_min], [1.0, 1.0, self.z_min + 0.1]]])

        def get_pos(self):
            return self.pos

        def set_pos(self, value):
            self.pos = value

    penetrating = DummyEntity(-0.004)
    already_clear = DummyEntity(0.002)
    env = type("DummyEnv", (), {"entities": {"low": penetrating, "high": already_clear}})()
    lift_object_above_ground(env, None, entity_name="low", clearance=0.001)
    lift_object_above_ground(env, None, entity_name="high", clearance=0.001)

    assert torch.isclose(penetrating.pos[0, 2], torch.tensor(0.005))
    assert torch.isclose(already_clear.pos[0, 2], torch.tensor(0.0))
