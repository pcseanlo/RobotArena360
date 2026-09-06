"""SIMPLER Bridge 'table' task configurations."""

from __future__ import annotations

import numpy as np
import os

import eden as en
from eden.constants import EventMode
from eden.terms import EventTerm, MetricTerm
from eden.managers.terms import place_range_xy, place_range_xy_avoiding
from eden.managers.terms.actions.task_space_actions import DifferentialIKController
from eden.managers.terms.actions.binary_actions import BinaryJointController
from eden.managers.terms.metrics.proximity import object_a_is_on_b
from eden.options.camera import CamerasOptions, CameraOptions
from eden.options.envs import EnvOptions
from eden.options.managers.events import EventManagerOptions
from eden.options.managers.actions import ActionManagerOptions
from eden.options.managers.metrics import MetricManagerOptions
from eden.options.materials import RigidMaterialOptions
from eden.options.entities import SceneOptions
from eden.options.objects.simpler import (
    SimplerSpoon,
    SimplerTableCloth,
    SimplerCarrot,
    SimplerPlateObjaverseLarger,
    SimplerGreenCube3cm,
    SimplerYellowCube3cm,
)
from eden.tasks import TASK_REGISTRY
from eden.utils.configs import EdenRLConfig
from eden.utils.assets import get_asset_path
from eden.utils.misc import get_assets_dir


_DefaultRobot = en.robots.WidowX250(
    default_root_pos=(0.0, 0.028, 0.0),
    default_dofs_pos={
        "waist": -0.02014876,
        "shoulder": 0.04723017,
        "elbow": 0.22625704,
        "forearm_roll": -0.00307271,
        "wrist_angle": 1.365988,
        "wrist_rotate": -0.00168102,
        "left_finger": 0.037,
        "right_finger": -0.037,
    },
    default_dofs_kp={
        "waist": 1169.7891719504198,
        "shoulder": 730.0,
        "elbow": 808.4601346394447,
        "forearm_roll": 1229.1299089624076,
        "wrist_angle": 1272.2760456418862,
        "wrist_rotate": 1056.3326605132252,
        "left_finger": 100,
        "right_finger": 100,
    },
    default_dofs_kd={
        "waist": 330.0,
        "shoulder": 180.0,
        "elbow": 152.12036565582588,
        "forearm_roll": 309.6215302722146,
        "wrist_angle": 201.04998711007383,
        "wrist_rotate": 269.51458932695414,
        "left_finger": 20,
        "right_finger": 20,
    },
    material=RigidMaterialOptions(
        gravity_compensation=1.0,
    ),
)


class BridgeTableBaseConfig(EdenRLConfig):
    env_options: EnvOptions = EnvOptions(
        sim_dt=0.005,  # 200Hz - NOTE: originally was 0.002 (500Hz)
        decimation=40,  # control frequency = 200Hz / 40 = 5Hz
        num_envs=1,
        noslip_iterations=5,
    )

    scene_options: SceneOptions = en.scenes.Empty(is_support_enabled=True, robot=_DefaultRobot)

    cameras_options: CamerasOptions = CamerasOptions(
        camera=CameraOptions(
            cam_pos=(0.0, -0.16, 0.336),
            cam_lookat=(1, 0.393, -0.749),
            cam_intrinsic=np.array([[623.588, 0, 319.501], [0, 623.588, 239.545], [0, 0, 1]]),  # logitech C920
            background_image_path=get_asset_path(
                "real_inpainting/bridge_real_eval_1.png",
                dataset="eden_simpler",
                local_dir=os.path.join(get_assets_dir(), "simpler"),
            ),
            background_entities=["plane"],
        )
    )

    action_options: ActionManagerOptions = ActionManagerOptions(
        ee_controller=DifferentialIKController.configure(
            entity_name="robot",
            ee_link_name="gripper_link",
            dofs_name=[
                "waist",
                "shoulder",
                "elbow",
                "forearm_roll",
                "wrist_angle",
                "wrist_rotate",
            ],
            scale=0.5,
        ),
        gripper_controller=BinaryJointController.configure(
            entity_name="robot",
            dofs_name=[
                "left_finger",
                "right_finger",
            ],
            open_action={"left_finger": 0.037, "right_finger": -0.037},
            close_action=0.0,
        ),
    )

    event_options: EventManagerOptions = EventManagerOptions(
        place_source=EventTerm.configure(
            mode=EventMode.RESET,
            func=place_range_xy,
            params={
                "entity_name": "source",
                "support_entity_name": "plane",
                "range_x": (0.2, 0.35),
                "range_y": (-0.15, 0.15),
            },
        ),
        place_target=EventTerm.configure(
            mode=EventMode.RESET,
            priority=1,
            func=place_range_xy_avoiding,
            params={
                "entity_name": "target",
                "support_entity_name": "plane",
                "avoid_entity_names": ["source"],
                "range_x": (0.2, 0.35),
                "range_y": (-0.15, 0.15),
                "clearance": 0.005,
                "max_attempts": 100,
            },
        ),
    )

    metric_options: MetricManagerOptions = MetricManagerOptions(
        placement=MetricTerm.configure(
            func=object_a_is_on_b,
            params={
                "entity_a_name": "source",
                "entity_b_name": "target",
            },
        ),
    )


@TASK_REGISTRY.register()
class PutSpoonOnTableClothConfig(BridgeTableBaseConfig):
    scene_options: SceneOptions = en.scenes.Empty(
        is_support_enabled=True,
        robot=_DefaultRobot,
        source=SimplerSpoon(),
        target=SimplerTableCloth(),
    )

    language_instructions: list[str] = ["put spoon on table cloth"]


@TASK_REGISTRY.register()
class PutCarrotOnPlateConfig(BridgeTableBaseConfig):
    scene_options: SceneOptions = en.scenes.Empty(
        is_support_enabled=True,
        robot=_DefaultRobot,
        source=SimplerCarrot(),
        target=SimplerPlateObjaverseLarger(),
    )

    language_instructions: list[str] = ["put carrot on plate"]


@TASK_REGISTRY.register()
class StackGreenCubeOnYellowCube(BridgeTableBaseConfig):
    scene_options: SceneOptions = en.scenes.Empty(
        is_support_enabled=True,
        robot=_DefaultRobot,
        source=SimplerGreenCube3cm(),
        target=SimplerYellowCube3cm(),
    )

    language_instructions: list[str] = ["put green cube on yellow cube"]
