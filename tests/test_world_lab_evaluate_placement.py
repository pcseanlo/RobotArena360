import importlib
import json
import os
import sys
import tempfile
import types
import unittest
import xml.etree.ElementTree as ET
from collections import deque
from unittest import mock

import numpy as np


class _Dummy:
    model_config = {}

    def __init__(self, *args, **kwargs):
        self.args = args
        for key, value in kwargs.items():
            setattr(self, key, value)

    @classmethod
    def __class_getitem__(cls, _item):
        return cls


def _ensure_module(name: str) -> types.ModuleType:
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name)
        sys.modules[name] = module
    if "." in name:
        parent_name, child_name = name.rsplit(".", 1)
        setattr(_ensure_module(parent_name), child_name, module)
    return module


def _install_sim_stubs() -> None:
    genesis = _ensure_module("genesis")
    genesis.cpu = object()
    genesis.gpu = object()
    genesis_typing = _ensure_module("genesis.typing")
    if not hasattr(genesis_typing, "Vec3FType"):
        genesis_typing.Vec3FType = tuple

    torch = _ensure_module("torch")
    torch.Tensor = type("Tensor", (), {})

    eden = _ensure_module("eden")
    eden.robots = types.SimpleNamespace(
        WidowX250=_Dummy,
        FrankaResearch3=_Dummy,
        FrankaEmikaPandaNoHand=_Dummy,
        Robotiq2f85=_Dummy,
        Droid=_Dummy,
    )

    stub_attrs = {
        "eden.envs.splat": ["SplatRLEnvBase"],
        "eden.utils.configs": ["EdenNyxSplatConfig", "EdenSplatRLConfig"],
        "eden.options.envs": ["EnvOptions"],
        "eden.options.camera": ["CameraOptions", "CamerasOptions"],
        "eden.options.entities": ["EntityOptions", "PlaneOptions", "BoxOptions", "SceneOptions"],
        "eden.options.splat": ["PCDOptions", "SplatOptions"],
        "eden.options.materials": ["RigidMaterialOptions"],
        "eden.options.surfaces": [
            "BSDFSurfaceOptions",
            "EmissionSurfaceOptions",
            "GlassSurfaceOptions",
        ],
        "eden.options.managers.actions": ["ActionManagerOptions"],
        "eden.options.managers.observations": ["ObservationManagerOptions"],
        "eden.extensions.policies.base": ["PolicyBase"],
        "eden.extensions.policies.open_pi_zero.policy": ["OpenPiZeroPolicy"],
        "eden.extensions.policies.molmoact.policy": ["MolmoActPolicy"],
        "eden.extensions.policies.molmoact2.policy": ["MolmoAct2Policy"],
        "eden.extensions.policies.gr00t.policy": ["Gr00tPolicy"],
        "eden.extensions.policies.cosmos3.policy": ["Cosmos3Policy"],
        "eden.extensions.policies.galaxeavla.policy": ["GalaxeaVlaPolicy"],
        "eden.extensions.policies.rldx_1.policy": ["RldxPolicy"],
        "eden.managers.terms.actions.welding_actions": ["ParallelJawWelding"],
    }
    for module_name, attrs in stub_attrs.items():
        module = _ensure_module(module_name)
        for attr in attrs:
            setattr(module, attr, _Dummy)
    _ensure_module("eden.extensions.policies.rldx_1.setups").SETUP_REGISTRY = {
        "droid_eef_delta": _Dummy,
    }
    _ensure_module("eden.extensions.policies.pi.policy").PiPolicy = type(
        "PiPolicy", (_Dummy,), {"SETUP_REGISTRY": {}}
    )
    pi_setups = _ensure_module("eden.extensions.policies.pi.setups")
    pi_setups.DROID_CONTROL_PERIOD_S = 1.0 / 15.0
    pi_setups.DroidSetup = type("DroidSetup", (_Dummy,), {})
    pi_setups.DroidJointPositionSetup = type("DroidJointPositionSetup", (_Dummy,), {})


class WorldLabEvaluatePlacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _install_sim_stubs()
        cls.evaluator = importlib.import_module("robotarena360.evaluator")

    def test_reproject_to_plane_returns_point_on_target_z_plane(self) -> None:
        point, scale = self.evaluator.reproject_to_plane(
            np.array([1.0, 2.0, 4.0]),
            np.eye(3),
            np.eye(4),
            2.0,
        )

        self.assertTrue(np.allclose(point, [0.5, 1.0, 2.0]))
        self.assertAlmostEqual(scale, 0.5)

    def test_gripper_collision_profiles_preserve_pad_only_baseline(self) -> None:
        self.assertEqual(
            self.evaluator.resolve_gripper_collision_patterns("pad-only"),
            [".*pad"],
        )
        self.assertEqual(
            self.evaluator.resolve_gripper_collision_patterns("base-pads"),
            ["base", ".*pad"],
        )
        with self.assertRaisesRegex(ValueError, "Unknown gripper collision profile"):
            self.evaluator.resolve_gripper_collision_patterns("missing")

    def test_v3_balanced_gain_profile_is_shared_across_policy_names(self) -> None:
        profiles = [
            self.evaluator.resolve_franka_arm_gain_profile(
                policy_name,
                "shared-sysid-v3-balanced",
            )
            for policy_name in ("pi", "galaxea", "gr00t", "molmoact2")
        ]

        self.assertTrue(all(profile.name == "shared-sysid-v3-balanced" for profile in profiles))
        self.assertTrue(all(profile.kp == profiles[0].kp for profile in profiles))
        self.assertTrue(all(profile.kd == profiles[0].kd for profile in profiles))
        self.assertEqual(profiles[0].action_delay_steps, 0)

    def test_stock_gain_profile_and_explicit_zero_receiver_delay(self) -> None:
        profiles = [
            self.evaluator.resolve_franka_arm_gain_profile(policy_name, "stock")
            for policy_name in ("pi", "galaxea", "gr00t", "molmoact2")
        ]
        self.assertTrue(all(profile.kp[0] == 4500.0 for profile in profiles))
        self.assertTrue(all(profile.kd[0] == 450.0 for profile in profiles))
        delay, source = self.evaluator.resolve_franka_receiver_delay_steps(
            requested_steps=0,
            profile_steps=2,
            current_50hz_timing=True,
        )
        self.assertEqual(delay, 0)
        self.assertIn("explicit", source)

    def test_balanced_object_contact_profile_preserves_default(self) -> None:
        self.assertIsNone(
            self.evaluator.resolve_object_contact_sol_params("default")
        )
        self.assertEqual(
            self.evaluator.resolve_object_contact_sol_params("droid-balanced"),
            (0.005, 1.0, 0.95, 0.999, 0.0005, 0.5, 2.0),
        )

    def test_franka_gain_profiles_preserve_current_policy_defaults(self) -> None:
        pi_profile = self.evaluator.resolve_franka_arm_gain_profile("pi")
        other_profile = self.evaluator.resolve_franka_arm_gain_profile("gr00t")
        self.assertEqual(pi_profile.name, "pi-sysid")
        self.assertEqual(other_profile.name, "non-pi-sysid")

        kp, kd = pi_profile.scaled(kp_scale=0.5, kd_scale=1.25)
        self.assertAlmostEqual(kp["joint1"], 312.02)
        self.assertAlmostEqual(kd["joint1"], 300.7125)

    def test_franka_gain_profile_can_be_overridden_independently_of_policy(self) -> None:
        profile = self.evaluator.resolve_franka_arm_gain_profile(
            "gr00t", "pi-sysid"
        )
        self.assertEqual(profile.name, "pi-sysid")
        with self.assertRaisesRegex(ValueError, "Unknown Franka arm gain profile"):
            self.evaluator.resolve_franka_arm_gain_profile("pi", "missing")

    def test_cloak_wrist_profile_uses_calibrated_attachment_mount(self) -> None:
        robot_cfg = {
            "name": "franka",
            "wrist_attach_entity": "gripper",
            "wrist_attach_link": "base",
            "wrist_offset": (1.0, 2.0, 3.0),
            "wrist_quat": (1.0, 0.0, 0.0, 0.0),
        }

        current = self.evaluator.resolve_wrist_camera_mount(robot_cfg, "robot-default")
        cloak = self.evaluator.resolve_wrist_camera_mount(
            robot_cfg, "cloak-droid-mean"
        )

        self.assertEqual(current["attach_entity_name"], "gripper")
        self.assertEqual(cloak["attach_entity_name"], "robot")
        self.assertEqual(cloak["attach_link_name"], "attachment")
        # The upstream evaluator retuned the CLOAK mean (0.070, -0.026, 0.013) to this offset; every
        # benchmark run since uses it.
        self.assertEqual(cloak["attach_offset"], (0.080, -0.026, 0.005))

    def test_wrist_mount_yaw_turns_the_cloak_mount_with_the_gripper(self) -> None:
        robot_cfg = {"name": "franka"}
        cloak45 = self.evaluator.resolve_wrist_camera_mount(robot_cfg, "cloak-droid-mean", mount_yaw_deg=45.0)
        # Logged by the GPT6 layout run (generic-home-1200-gpt6-yaw45-20260913, --gripper-mount-yaw-deg=45).
        np.testing.assert_allclose(cloak45["attach_offset"], (0.07495331880577405, 0.038183766184073556, 0.005))
        np.testing.assert_allclose(
            cloak45["attach_quat"],
            (0.050231841386266775, 0.37106357307753896, 0.9149676467809831, 0.15040585767497533),
            atol=1e-6,
        )
        self.assertEqual(cloak45["mount_yaw_deg"], 45.0)
        unrotated = self.evaluator.resolve_wrist_camera_mount(robot_cfg, "cloak-droid-mean", mount_yaw_deg=0.0)
        self.assertEqual(unrotated["attach_offset"], (0.080, -0.026, 0.005))
        self.assertNotIn("mount_yaw_deg", unrotated)

    def test_gripper_mount_yaw_sets_the_droid_weld_quat(self) -> None:
        stock = self.evaluator.build_robot("franka", "pi")
        self.assertFalse(hasattr(stock["robot"], "attach_quat"))
        self.assertEqual(stock["gripper_mount_yaw_deg"], 0.0)
        yawed = self.evaluator.build_robot("franka", "pi", gripper_mount_yaw_deg=45.0)
        np.testing.assert_allclose(yawed["robot"].attach_quat, (np.cos(np.pi / 8), 0.0, 0.0, np.sin(np.pi / 8)))
        self.assertEqual(yawed["gripper_mount_yaw_deg"], 45.0)

    def test_cloak_wrist_profile_rejects_widowx(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires the Franka DROID"):
            self.evaluator.resolve_wrist_camera_mount(
                {
                    "name": "widowx",
                    "wrist_attach_entity": "robot",
                    "wrist_attach_link": "gripper_link",
                    "wrist_offset": (0.0, 0.0, 0.05),
                    "wrist_quat": (0.5, 0.5, -0.5, -0.5),
                },
                "cloak-droid-mean",
            )

    def test_pair_contact_summary_reports_penetration_force_and_source_link(self) -> None:
        class Link:
            def __init__(self, idx, name):
                self.idx = idx
                self.name = name

        class Entity:
            links = [Link(7, "base"), Link(8, "left_pad")]

            def get_contacts(self, *, with_entity):
                self.other = with_entity
                return {
                    "penetration": np.array([0.003, -0.001, 0.010]),
                    "force_a": np.array(
                        [[3.0, 4.0, 0.0], [9.0, 0.0, 0.0], [0.0, 0.0, 2.0]]
                    ),
                    "link_a": np.array([7, 7, 99]),
                    "link_b": np.array([20, 20, 8]),
                    "valid_mask": np.array([True, False, True]),
                }

        other = object()
        summary = self.evaluator._pair_contact_summary(Entity(), other)

        self.assertEqual(summary["count"], 2)
        self.assertAlmostEqual(summary["force_sum_n"], 7.0)
        self.assertAlmostEqual(summary["max_penetration_m"], 0.010)
        self.assertEqual(summary["source_link_names"], ("base", "left_pad"))
        self.assertEqual(
            summary["penetration_by_source_link_m"],
            {"base": 0.003, "left_pad": 0.010},
        )

    def test_sim_stats_contact_summary_is_per_object_and_machine_readable(self) -> None:
        recorder = object.__new__(self.evaluator.SimulationStatsRecorder)
        recorder.object_names = ["obj_a", "obj_b"]
        recorder.collision_metadata = {"gripper_collision_profile": "base-pads"}
        recorder.robot_object_contact_count = [
            np.array([2, 0]),
            np.array([1, 4]),
        ]
        recorder.robot_object_contact_force_sum_n = [
            np.array([3.0, 0.0]),
            np.array([2.0, 8.0]),
        ]
        recorder.robot_object_max_penetration_m = [
            np.array([0.001, 0.0]),
            np.array([0.004, 0.002]),
        ]
        recorder.robot_object_pad_max_penetration_m = [
            np.array([0.001, 0.0]),
            np.array([0.004, 0.0]),
        ]
        recorder.robot_object_nonpad_max_penetration_m = [
            np.array([0.0, 0.0]),
            np.array([0.0, 0.002]),
        ]
        recorder.robot_object_contact_link_names = [
            np.array(["base,left_pad", ""]),
            np.array(["left_pad", "base"]),
        ]
        # contact_summary() also derives open-gripper-carry evidence; a closed gripper keeps it neutral.
        recorder.gripper_closedness = [1.0, 1.0]
        recorder.object_pos = [np.zeros((2, 3)), np.zeros((2, 3))]
        recorder.ee_pos = [np.zeros(3), np.zeros(3)]

        summary = recorder.contact_summary()

        self.assertAlmostEqual(summary["global_max_penetration_m"], 0.004)
        self.assertAlmostEqual(summary["global_pad_max_penetration_m"], 0.004)
        self.assertAlmostEqual(summary["global_nonpad_max_penetration_m"], 0.002)
        self.assertEqual(summary["objects"][0]["contact_steps"], 2)
        self.assertEqual(summary["objects"][0]["contact_count_sum"], 3)
        self.assertAlmostEqual(
            summary["objects"][0]["pad_max_penetration_m"],
            0.004,
        )
        self.assertEqual(
            summary["objects"][0]["contact_link_names"],
            ["base", "left_pad"],
        )

    def test_fitted_plane_top_z_uses_oriented_box_corners(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            descriptor_path = os.path.join(tmp, "surface.json")
            angle = np.deg2rad(45.0)
            quat_wxyz = [
                float(np.cos(angle / 2.0)),
                0.0,
                float(np.sin(angle / 2.0)),
                0.0,
            ]
            descriptor = {
                "selected": {
                    "center": [0.0, 0.0, 1.0],
                    "size": [2.0, 1.0, 0.2],
                    "quat_wxyz": quat_wxyz,
                }
            }
            with open(descriptor_path, "w", encoding="utf-8") as handle:
                json.dump(descriptor, handle)

            top_z = self.evaluator.fitted_plane_top_z(descriptor_path)

        expected = 1.0 + 0.5 * (2.0 * np.sin(angle) + 0.2 * np.cos(angle))
        self.assertAlmostEqual(top_z, expected)

    def test_object_support_plane_uses_lifted_v2_physics_top(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reference_path = os.path.join(tmp, "reference.json")
            receiver_path = os.path.join(tmp, "receiver.json")
            with open(reference_path, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "selected": {
                            "center": [0.0, 0.0, 0.0],
                            "size": [1.0, 1.0, 0.01],
                            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                        }
                    },
                    handle,
                )
            with open(receiver_path, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "selected": {
                            "footprints": {
                                "physics": {
                                    "vertices_world": [
                                        [0.0, 0.0, 0.025],
                                        [1.0, 0.0, 0.025],
                                        [0.0, 1.0, 0.025],
                                    ]
                                }
                            }
                        }
                    },
                    handle,
                )

            z_plane, reference_top, physics_top = self.evaluator.object_support_plane_z(
                reference_path,
                receiver_path,
                reference_offset=0.01,
                fallback=0.02,
            )

        self.assertAlmostEqual(reference_top, 0.005)
        self.assertAlmostEqual(physics_top, 0.025)
        self.assertAlmostEqual(z_plane, 0.025)

    def test_object_metadata_merges_enrichment_by_name_before_reordered_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            masks_dir = os.path.join(tmp, "masks")
            os.makedirs(masks_dir)
            with open(os.path.join(masks_dir, "result.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    [
                        {"object_name": "yellow cup", "count": [0]},
                        {"object_name": "pink bowl", "count": [1]},
                    ],
                    handle,
                )
            with open(os.path.join(tmp, "physical_properties.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    [
                        {
                            "object_name": "pink bowl_destination",
                            "count": [0],
                            "mass": 0.15,
                            "friction": 0.4,
                            "material": "Plastic.",
                        },
                        {
                            "object_name": "yellow cup_target",
                            "count": [1],
                            "mass": 0.10,
                            "friction": 0.3,
                            "material": "Smooth",
                        },
                    ],
                    handle,
                )

            metadata = self.evaluator.load_scene_object_metadata(tmp)

        self.assertEqual(metadata[0]["object_name"], "yellow cup")
        self.assertEqual(metadata[0]["mass"], 0.10)
        self.assertEqual(metadata[0]["material"], "Smooth")
        self.assertEqual(metadata[1]["object_name"], "pink bowl")
        self.assertEqual(metadata[1]["mass"], 0.15)
        self.assertEqual(metadata[1]["material"], "Plastic.")
        self.assertEqual(
            metadata[0]["_field_sources"]["material"],
            "physical_properties.json",
        )

    def test_object_metadata_supports_masks_physics_and_missing_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self.evaluator.load_scene_object_metadata(tmp), {})
            masks_dir = os.path.join(tmp, "masks")
            os.makedirs(masks_dir)
            with open(
                os.path.join(masks_dir, "physical_properties.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(
                    [
                        {
                            "object_name": "cloth target",
                            "count": [3],
                            "surface": "Rough",
                        }
                    ],
                    handle,
                )

            metadata = self.evaluator.load_scene_object_metadata(tmp)

        self.assertEqual(metadata[3]["object_name"], "cloth target")
        self.assertEqual(metadata[3]["surface"], "Rough")
        self.assertEqual(
            metadata[3]["_field_sources"]["surface"],
            "masks/physical_properties.json",
        )

    def test_material_mapping_preserves_texture_by_only_setting_pbr_response(self) -> None:
        cases = {
            "Plastic.": ("bsdf", 0.0, 0.45),
            "Rough": ("bsdf", 0.0, 0.90),
            "Smooth": ("bsdf", 0.0, 0.20),
            "Reflective": ("bsdf", 0.0, 0.05),
            "Metal": ("bsdf", 1.0, 0.25),
            "Iron": ("bsdf", 1.0, 0.30),
            "Aluminium": ("bsdf", 1.0, 0.22),
            "Copper": ("bsdf", 1.0, 0.20),
            "Gold": ("bsdf", 1.0, 0.18),
        }
        for label, expected in cases.items():
            with self.subTest(label=label):
                resolution = self.evaluator.resolve_object_visual_material(
                    {
                        "material": label,
                        "_field_sources": {"material": "physical_properties.json"},
                    },
                    mode="auto",
                    splat_backend="nyx",
                )
                self.assertEqual(
                    (resolution.surface_kind, resolution.metallic, resolution.roughness),
                    expected,
                )
                self.assertIsNotNone(resolution.surface)
                self.assertIsNone(getattr(resolution.surface, "color", None))

    def test_glass_and_emission_mapping_and_asset_fallbacks(self) -> None:
        glass = self.evaluator.resolve_object_visual_material(
            {"surface": "Glass"},
            mode="auto",
            splat_backend="legacy",
        )
        nyx_glass = self.evaluator.resolve_object_visual_material(
            {"surface": "Water"},
            mode="auto",
            splat_backend="nyx",
        )
        emission = self.evaluator.resolve_object_visual_material(
            {"surface": "Emission"},
            mode="auto",
            splat_backend="legacy",
        )
        unknown = self.evaluator.resolve_object_visual_material(
            {"surface": "Wood"},
            mode="auto",
            splat_backend="nyx",
        )
        asset = self.evaluator.resolve_object_visual_material(
            {"surface": "Metal"},
            mode="asset",
            splat_backend="nyx",
        )

        self.assertEqual(glass.surface_kind, "glass")
        self.assertEqual(nyx_glass.surface_kind, "bsdf")
        self.assertIn("transmission", nyx_glass.fallback_reason)
        self.assertEqual(emission.surface_kind, "emission")
        self.assertIsNone(unknown.surface)
        self.assertEqual(unknown.status, "asset")
        self.assertIsNone(asset.surface)
        self.assertEqual(asset.status, "asset")

    def test_object_material_manifest_records_mode_backend_and_objects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "object_material_manifest.json")
            self.evaluator.write_object_material_manifest(
                path,
                mode="auto",
                splat_backend="nyx",
                objects={
                    "obj_image_0000_segmented": {
                        "raw_label": "Plastic",
                        "metallic": 0.0,
                        "roughness": 0.45,
                    }
                },
            )
            with open(path, encoding="utf-8") as handle:
                manifest = json.load(handle)

        self.assertEqual(manifest["version"], 1)
        self.assertEqual(manifest["mode"], "auto")
        self.assertEqual(manifest["splat_backend"], "nyx")
        self.assertEqual(
            manifest["objects"]["obj_image_0000_segmented"]["metallic"],
            0.0,
        )

    def test_franka_uses_droid_composite_with_high_fidelity_eef_by_default(self) -> None:
        pi_cfg = self.evaluator.build_robot("franka", "pi")
        non_pi_cfg = self.evaluator.build_robot("franka", "gr00t")

        self.assertEqual(pi_cfg["composite"], "Droid")
        self.assertIsNone(pi_cfg["gripper"])
        self.assertIsNone(pi_cfg["attachments"])
        self.assertEqual(
            pi_cfg["robot"].gripper.collision_link_patterns,
            ["base", ".*_driver", ".*_spring_link", ".*_follower", ".*pad"],
        )
        self.assertFalse(pi_cfg["robot"].gripper.decimate)
        self.assertTrue(pi_cfg["gripper_continuous_pad_boxes"])
        self.assertEqual(
            pi_cfg["robot"].gripper.default_geoms_sol_params,
            {".*pad": self.evaluator.DROID_OBJECT_SOL_PARAMS},
        )
        # The benchmark default is the stock Franka gain profile for every policy;
        # the SysID profiles remain selectable through --arm-gain-profile.
        self.assertEqual(pi_cfg["robot"].arm.default_dofs_kp["joint1"], 4500.0)
        self.assertEqual(non_pi_cfg["robot"].arm.default_dofs_kp["joint1"], 4500.0)
        pi_sysid_cfg = self.evaluator.build_robot("franka", "pi", arm_gain_profile="pi-sysid")
        non_pi_sysid_cfg = self.evaluator.build_robot("franka", "gr00t", arm_gain_profile="non-pi-sysid")
        self.assertEqual(pi_sysid_cfg["robot"].arm.default_dofs_kp["joint1"], 624.04)
        self.assertEqual(non_pi_sysid_cfg["robot"].arm.default_dofs_kp["joint1"], 2717.31)
        self.assertEqual(pi_cfg["gripper_entity"], "gripper")
        self.assertEqual(pi_cfg["ee_link"], "attachment")

    def test_high_fidelity_eef_keeps_exterior_meshes_and_disables_decimation(self) -> None:
        cfg = self.evaluator.build_robot(
            "franka",
            "gr00t",
            gripper_collision_profile="high-fidelity-eef",
        )

        self.assertEqual(
            cfg["robot"].gripper.collision_link_patterns,
            ["base", ".*_driver", ".*_spring_link", ".*_follower", ".*pad"],
        )
        self.assertFalse(cfg["robot"].gripper.decimate)
        self.assertFalse(cfg["gripper_collision_decimate"])
        self.assertTrue(cfg["gripper_continuous_pad_boxes"])

    def test_high_fidelity_eef_replaces_sparse_pad_spheres_with_boxes(self) -> None:
        source = """<mujoco><worldbody><body name="base">
          <body name="left_pad"><geom name="left_1"/><geom name="left_2"/></body>
          <body name="right_pad"><geom name="right_1"/><geom name="right_2"/></body>
        </body></worldbody></mujoco>"""
        with tempfile.TemporaryDirectory() as root:
            source_path = os.path.join(root, "2f85.xml")
            with open(source_path, "w", encoding="utf-8") as handle:
                handle.write(source)
            output_path = self.evaluator.cached_adjusted_robot_mjcf_for_nyx(
                source_path,
                root,
                "robotiq",
                continuous_robotiq_pads=True,
            )
            output_root = ET.parse(output_path).getroot()

        pads = {
            body.get("name"): body.findall("geom")
            for body in output_root.iter("body")
            if body.get("name") in {"left_pad", "right_pad"}
        }
        self.assertEqual(set(pads), {"left_pad", "right_pad"})
        for geoms in pads.values():
            self.assertEqual(len(geoms), 1)
            self.assertEqual(geoms[0].get("type"), "box")
            self.assertEqual(geoms[0].get("size"), "0.00155 0.01055 0.01555")
            # Contact attributes are explicit, so Eden's newer pad_box asset (friction 1.2) gets the same pads.
            self.assertEqual(geoms[0].get("friction"), "0.65 0.005 0.0001")

    def test_recorded_droid_reset_loads_first_untrimmed_joint_frame(self) -> None:
        expected = np.array([-0.15, -0.39, -0.03, -2.16, -0.17, 1.81, 0.08])
        with tempfile.TemporaryDirectory() as root:
            episode_dir = os.path.join(root, "DROID_original", "droid2")
            os.makedirs(episode_dir)
            np.save(
                os.path.join(episode_dir, "joints_old.npy"),
                np.stack([expected, expected + 0.1]),
            )
            actual, source = self.evaluator.load_droid_recorded_initial_arm_q(
                root,
                "droid2",
            )

        self.assertTrue(np.allclose(actual, expected))
        self.assertTrue(source.endswith("DROID_original/droid2/joints_old.npy"))

    def test_recorded_droid_reset_accepts_frame_aligned_joints_fallback(self) -> None:
        expected = np.linspace(-0.3, 0.3, 7)
        with tempfile.TemporaryDirectory() as root:
            episode_dir = os.path.join(root, "DROID_original", "droid7")
            os.makedirs(episode_dir)
            np.save(
                os.path.join(episode_dir, "joints.npy"),
                np.stack([expected, expected + 0.1]),
            )
            open(os.path.join(episode_dir, "video1.mp4"), "wb").close()
            capture = mock.MagicMock()
            capture.isOpened.return_value = True
            capture.get.return_value = 2
            with mock.patch("cv2.VideoCapture", return_value=capture):
                actual, source = self.evaluator.load_droid_recorded_initial_arm_q(
                    root,
                    "droid7",
                )

        self.assertTrue(np.allclose(actual, expected))
        self.assertTrue(source.endswith("DROID_original/droid7/joints.npy"))
        capture.release.assert_called_once()

    def test_recorded_droid_reset_accepts_processed_scene_fallback(self) -> None:
        expected = np.linspace(-0.4, 0.2, 7)
        with tempfile.TemporaryDirectory() as root:
            episode_dir = os.path.join(root, "DROID", "droid820")
            os.makedirs(episode_dir)
            np.save(
                os.path.join(episode_dir, "joints.npy"),
                np.stack([expected, expected + 0.1]),
            )
            actual, source = self.evaluator.load_droid_recorded_initial_arm_q(
                root,
                "droid820",
            )

        self.assertTrue(np.allclose(actual, expected))
        self.assertTrue(source.endswith("DROID/droid820/joints.npy"))

    def test_recorded_droid_reset_rejects_trimmed_joints_fallback(self) -> None:
        expected = np.linspace(-0.3, 0.3, 7)
        with tempfile.TemporaryDirectory() as root:
            episode_dir = os.path.join(root, "DROID_original", "droid2")
            os.makedirs(episode_dir)
            np.save(
                os.path.join(episode_dir, "joints.npy"),
                np.stack([expected, expected + 0.1]),
            )
            open(os.path.join(episode_dir, "video1.mp4"), "wb").close()
            capture = mock.MagicMock()
            capture.isOpened.return_value = True
            capture.get.return_value = 5
            with mock.patch("cv2.VideoCapture", return_value=capture):
                with self.assertRaisesRegex(ValueError, "temporally trimmed"):
                    self.evaluator.load_droid_recorded_initial_arm_q(root, "droid2")

    def test_franka_custom_reset_reaches_every_arm_dof(self) -> None:
        expected = np.linspace(-0.3, 0.3, 7)
        cfg = self.evaluator.build_robot(
            "franka",
            "rldx",
            franka_initial_arm_q=expected,
        )

        actual = np.array(
            [cfg["robot"].arm.default_dofs_pos[name] for name in self.evaluator.FRANKA_ARM_DOFS]
        )
        self.assertTrue(np.allclose(actual, expected))
        self.assertTrue(np.allclose(cfg["initial_arm_q"], expected))

    def test_scene_assembly_places_attachment_chain_after_all_root_entities(self) -> None:
        scene_kwargs = self.evaluator.assemble_scene_kwargs(
            background="background",
            robot="robot",
            plane="plane",
            scene_objects={"object": "object"},
            operation_surface_entities={"surface": "surface"},
            render_receiver_entities={"receiver": "receiver"},
            gripper="gripper",
            attachments={"gripper": ("robot", "attachment")},
        )

        self.assertEqual(
            list(scene_kwargs),
            [
                "background",
                "plane",
                "object",
                "surface",
                "receiver",
                "robot",
                "gripper",
                "attachments_dict",
            ],
        )

    def test_droid_timing_preserves_policy_rates_and_one_ms_substeps(self) -> None:
        expected = {
            "pi": (0.004, 4, 5),
            "gr00t": (0.004, 4, 5),
            "molmoact2": (0.004, 4, 5),
            "cosmos3": (0.004, 4, 5),
            "galaxea": (0.004, 4, 5),
            "rldx": (0.004, 4, 5),
            "molmoact": (0.004, 4, 83),
        }
        for model, timing in expected.items():
            with self.subTest(model=model):
                self.assertEqual(self.evaluator.resolve_sim_timing(model, "franka"), timing)
                self.assertLessEqual(timing[0] / timing[1], 0.001)

        with self.assertRaisesRegex(ValueError, "requires --sim_substeps >= 4"):
            self.evaluator.resolve_sim_timing("pi", "franka", requested_substeps=1)

        self.assertEqual(
            self.evaluator.resolve_sim_timing("pi", "franka", timing_profile="legacy-2p5ms"),
            (0.005, 2, 13),
        )

        self.assertEqual(
            self.evaluator.resolve_sim_timing("open_pi_zero", "widowx"),
            (0.002, 1, 60),
        )

    def test_pi_policy_clock_preserves_eight_action_horizon_at_50hz(self) -> None:
        # Eden's pi DROID setups execute one row per DROID control step (1/15 s).
        clock = self.evaluator.PolicyActionClock(
            action_period_s=self.evaluator.DROID_CONTROL_PERIOD_S,
            control_dt_s=0.020,
        )
        consumed = []
        while len(consumed) < 8:
            if clock.action_due:
                consumed.append(clock.consume_action())
            clock.advance()

        self.assertEqual([item["action_index"] for item in consumed], list(range(8)))
        self.assertAlmostEqual(clock.next_action_time_s, 8.0 / 15.0)
        self.assertGreater(consumed[-1]["actual_time_s"], 0.16)
        self.assertTrue(
            all(
                0.0 <= item["actual_time_s"] - item["scheduled_time_s"] < 0.020 + 1e-12
                for item in consumed
            )
        )

    def test_rldx_policy_clock_matches_reference_droid_ten_hz(self) -> None:
        self.assertEqual(self.evaluator.RLDX_DROID_ACTION_PERIOD_S, 0.1)
        clock = self.evaluator.PolicyActionClock(
            action_period_s=self.evaluator.RLDX_DROID_ACTION_PERIOD_S,
            control_dt_s=0.020,
        )
        consumed = []
        while len(consumed) < 16:
            if clock.action_due:
                consumed.append(clock.consume_action())
            clock.advance()

        self.assertAlmostEqual(clock.next_action_time_s, 1.6)
        self.assertEqual([item["action_index"] for item in consumed], list(range(16)))

    def test_rldx_schema_preflight_checks_exact_temporal_indices(self) -> None:
        def entry(keys, indices):
            return {"as_json": {"modality_keys": keys, "delta_indices": indices}}

        config = {
            "video": entry(["primary", "wrist"], [-6, -4, -2, 0]),
            "state": entry(
                ["end_effector_position", "end_effector_rotation", "gripper_position"],
                [0],
            ),
            "action": entry(
                ["end_effector_position", "end_effector_rotation", "gripper_close"],
                list(range(16)),
            ),
            "language": entry(["annotation.human.action.task_description"], [0]),
        }
        client = types.SimpleNamespace(
            call_endpoint=lambda *args, **kwargs: config,
        )
        setup = types.SimpleNamespace(
            _history={"primary": [], "wrist": []},  # RldxDroidEefSetup's FrameHistory per key
            action_keys=(
                "end_effector_position",
                "end_effector_rotation",
                "gripper_close",
            ),
            state_keys=(
                "end_effector_position",
                "end_effector_rotation",
                "gripper_position",
            ),
            language_key="annotation.human.action.task_description",
            video_horizon=4,
            video_stride=2,
        )
        policy = types.SimpleNamespace(
            _transport=client,
            _setup=setup,
            pred_action_horizon=16,  # resolved from the setup by SetupClientMixin
            policy_setup="droid_eef_delta",
        )

        self.evaluator.check_rldx_server_schema(policy)
        config["video"] = entry(["primary", "wrist"], [-3, -2, -1, 0])
        with self.assertRaisesRegex(RuntimeError, "video indices"):
            self.evaluator.check_rldx_server_schema(policy)

    def test_pi0_fast_profile_matches_ten_action_server_chunk(self) -> None:
        profile = self.evaluator.PI_DROID_PROFILES["pi0_fast_droid_jointpos"]

        self.assertEqual(profile.policy_setup, "droid_jointpos")
        self.assertEqual(profile.controller, "joint_position")
        self.assertEqual(profile.pred_action_horizon, 10)
        self.assertEqual(profile.exec_horizon, 8)

    def test_official_velocity_profile_keeps_filters_off(self) -> None:
        profile = self.evaluator.PI_DROID_PROFILES["official_droid"]
        self.assertEqual(profile.controller, "velocity")
        self.assertEqual(profile.exec_horizon, 8)
        self.assertIsNone(profile.velocity_lag)
        self.assertIsNone(profile.velocity_compensation)

    def test_action_snapshot_is_copied_for_delay_safe_telemetry(self) -> None:
        raw = np.arange(7, dtype=np.float32)
        adapter = types.SimpleNamespace(
            last_diagnostics={
                "mode": "velocity",
                "raw_arm_action": raw,
                "target_velocity": raw + 1,
            }
        )
        policy = types.SimpleNamespace(_setup=types.SimpleNamespace(adapter=adapter))
        snapshot = self.evaluator.read_pi_droid_action_snapshot(policy)
        raw[:] = -1
        self.assertEqual(snapshot["mode"], "velocity")
        self.assertTrue(np.array_equal(snapshot["raw_arm_action"], np.arange(7)))

    def test_galaxea_policy_clock_preserves_15hz_on_50hz_controller(self) -> None:
        clock = self.evaluator.PolicyActionClock(
            action_period_s=1.0 / 15.0,
            control_dt_s=0.020,
        )
        consumed = []
        while len(consumed) < 15:
            if clock.action_due:
                consumed.append(clock.consume_action())
            clock.advance()

        self.assertAlmostEqual(clock.next_action_time_s, 1.0)
        self.assertTrue(
            all(
                0.0 <= item["actual_time_s"] - item["scheduled_time_s"] < 0.020 + 1e-12
                for item in consumed
            )
        )

    def test_action_deadline_render_gate_reuses_cached_rgb(self) -> None:
        class FakeCamera:
            def __init__(self):
                self.calls = 0

            def render_rgb(self):
                self.calls += 1
                return f"frame-{self.calls}"

        camera = FakeCamera()
        gate = self.evaluator.ActionDeadlineRenderGate(camera)
        gate.install()

        self.assertEqual(camera.render_rgb(), "frame-1")
        self.assertEqual(camera.render_rgb(), "frame-1")
        gate.request_fresh()
        self.assertEqual(camera.render_rgb(), "frame-2")
        self.assertEqual(camera.render_rgb(), "frame-2")

        self.assertEqual(camera.calls, 2)
        self.assertEqual(gate.fresh_render_count, 2)
        self.assertEqual(gate.cache_hit_count, 2)

    def test_action_cadence_renders_624_times_during_1999_control_ticks(self) -> None:
        class FakeCamera:
            def __init__(self):
                self.calls = 0

            def render_rgb(self):
                self.calls += 1
                return self.calls

        camera = FakeCamera()
        gate = self.evaluator.ActionDeadlineRenderGate(camera)
        gate.install()
        clock = self.evaluator.PolicyActionClock(
            action_period_s=0.064,
            control_dt_s=0.020,
        )
        action_count = 624
        control_steps = int(np.ceil((action_count * 0.064 + 0.040) / 0.020))

        for _ in range(control_steps):
            if clock.action_due and clock.action_index < action_count:
                gate.request_fresh()
                camera.render_rgb()
                clock.consume_action()
            # Models the observation-manager image lookup after every env.step.
            camera.render_rgb()
            clock.advance()

        self.assertEqual(control_steps, 1999)
        self.assertEqual(clock.action_index, action_count)
        self.assertEqual(camera.calls, action_count)
        self.assertEqual(gate.fresh_render_count, action_count)

    def test_temporal_history_is_rescaled_to_preserve_physical_decay(self) -> None:
        weight = self.evaluator.temporal_history_weight_for_cadence(
            0.25,
            source_period_s=0.020,
            target_period_s=0.064,
        )
        self.assertAlmostEqual(weight, 0.25 ** 3.2)
        self.assertLess(weight, 0.02)

    def test_velocity_receiver_fifo_holds_zero_for_two_control_ticks(self) -> None:
        torch = sys.modules["torch"]

        class FakeTensor(torch.Tensor):
            def __init__(self, values):
                self.values = list(values)

            def clone(self):
                return FakeTensor(self.values)

        torch.zeros_like = lambda value: FakeTensor([0.0] * len(value.values))

        class FakeRobot:
            def find_named_dofs_idx_local(self, names, preserve_order=True):
                return names, list(range(len(names)))

            def get_dofs_pos(self, dofs_idx_local):
                raise AssertionError("velocity FIFO must not read a position seed")

        env = types.SimpleNamespace(entities={"robot": FakeRobot()})
        robot_cfg = {"arm_dofs": [f"joint{i}" for i in range(7)]}
        queue = deque()
        metadata_queue = deque()
        applied_metadata = {}
        action = {"ee_controller": FakeTensor([1.0] * 7)}

        outputs = []
        for step in range(3):
            outputs.append(
                self.evaluator.delayed_droid_action(
                    action,
                    queue=queue,
                    delay_steps=2,
                    env=env,
                    robot_cfg=robot_cfg,
                    arm_controller_kind="velocity",
                    metadata={"action_index": 0, "actual_time_s": step * 0.020},
                    metadata_queue=metadata_queue,
                    applied_metadata_out=applied_metadata,
                )
            )

        self.assertEqual(outputs[0]["ee_controller"].values, [0.0] * 7)
        self.assertEqual(outputs[1]["ee_controller"].values, [0.0] * 7)
        self.assertEqual(outputs[2]["ee_controller"].values, [1.0] * 7)
        self.assertEqual(applied_metadata["action_index"], 0)

    def test_position_receiver_fifo_holds_measured_pose_for_two_ticks(self) -> None:
        torch = sys.modules["torch"]

        class FakeTensor(torch.Tensor):
            device = "cpu"
            dtype = "float32"

            def __init__(self, values):
                self.values = list(values)

            def clone(self):
                return FakeTensor(self.values)

            def to(self, *, device, dtype):
                return self

            def reshape_as(self, other):
                return self

        class FakeRobot:
            def find_named_dofs_idx_local(self, names, preserve_order=True):
                return names, list(range(len(names)))

            def get_dofs_pos(self, dofs_idx_local):
                return FakeTensor([0.25] * len(dofs_idx_local))

        env = types.SimpleNamespace(entities={"robot": FakeRobot()})
        robot_cfg = {"arm_dofs": [f"joint{i}" for i in range(7)]}
        queue = deque()
        action = {"ee_controller": FakeTensor([1.0] * 7)}

        outputs = [
            self.evaluator.delayed_droid_action(
                action,
                queue=queue,
                delay_steps=2,
                env=env,
                robot_cfg=robot_cfg,
                arm_controller_kind="joint_position",
            )
            for _ in range(3)
        ]

        self.assertEqual(outputs[0]["ee_controller"].values, [0.25] * 7)
        self.assertEqual(outputs[1]["ee_controller"].values, [0.25] * 7)
        self.assertEqual(outputs[2]["ee_controller"].values, [1.0] * 7)

    def test_scene_object_floor_lift_keeps_bottom_above_fitted_plane(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = os.path.join(tmp, "meta")
            masks_dir = os.path.join(data_dir, "masks")
            asset_dir = os.path.join(tmp, "assets")
            os.makedirs(masks_dir)
            os.makedirs(asset_dir)
            asset_path = os.path.join(asset_dir, "object_0.glb")
            distractor_asset_path = os.path.join(asset_dir, "object_1.glb")
            import trimesh

            trimesh.creation.box(extents=(0.2, 0.2, 0.2)).export(asset_path)
            trimesh.creation.box(extents=(0.2, 0.2, 0.2)).export(distractor_asset_path)
            with open(os.path.join(masks_dir, "transformations.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "object_0": {
                            "translation": [0.0, 0.0, 1.0],
                            "scale": 1.0,
                            "rotation": np.eye(3).tolist(),
                        },
                        "object_1": {
                            "translation": [1.0, 0.0, 1.0],
                            "scale": 1.0,
                            "rotation": np.eye(3).tolist(),
                        },
                    },
                    handle,
                )
            with open(os.path.join(masks_dir, "physical_properties.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    [
                        {
                            "count": [0],
                            "object_name": "test object",
                            "material": "Plastic",
                        },
                        {"count": [1], "object_name": "cardboard box"},
                    ],
                    handle,
                )
            np.save(os.path.join(data_dir, "intrinsics.npy"), np.eye(3))
            np.save(os.path.join(data_dir, "extrinsics.npy"), np.eye(4))

            vertices = np.array(
                [
                    [-0.1, -0.1, 0.01],
                    [0.1, -0.1, 0.01],
                    [0.1, 0.1, 0.20],
                    [-0.1, 0.1, 0.20],
                ],
                dtype=np.float64,
            )
            aabb_min = vertices.min(axis=0)
            aabb_max = vertices.max(axis=0)
            correction = types.SimpleNamespace(
                pos=np.array([0.0, 0.0, 0.0], dtype=np.float64),
                lift=0.0,
                support_z=0.02,
                support_source="background",
                object_min_z=0.01,
                object_max_z=0.20,
                contact_vertex_count=0,
                lateral_penetration=None,
            )

            with (
                mock.patch.object(self.evaluator, "reproject_to_plane", return_value=(np.zeros(3), 1.0)),
                mock.patch.object(
                    self.evaluator,
                    "mesh_world_vertices_and_contact_points",
                    return_value=(vertices, vertices[:2], vertices, aabb_min, aabb_max),
                ),
                mock.patch.object(self.evaluator, "corrected_init_position", return_value=correction),
            ):
                scene_objects, _ = self.evaluator.load_scene_objects(
                    data_dir=data_dir,
                    asset_dir=asset_dir,
                    z_plane=0.02,
                    init_collision_enabled=True,
                    init_collision_clearance=0.005,
                    init_collision_fallback_support_z=0.08,
                    object_contact_profile="default",
                )

        obj = scene_objects["obj_object_0"]
        distractor = scene_objects["obj_object_1"]
        self.assertAlmostEqual(obj.default_root_pos[2], 0.0705)
        self.assertAlmostEqual(obj.default_root_pos[2] + 0.01, 0.0805)
        self.assertEqual(getattr(obj, "default_geoms_sol_params", {}), {})
        self.assertFalse(obj.is_fixed_base)
        self.assertFalse(distractor.is_fixed_base)
        self.assertEqual(obj.file, asset_path)
        self.assertIsNotNone(obj.surface)
        self.assertIsNone(getattr(obj.surface, "color", None))
        self.assertFalse(hasattr(distractor, "surface"))
        self.assertFalse(obj.decimate)
        self.assertEqual(obj.decompose_object_error_threshold, 0.05)
        self.assertEqual(obj.coacd_threshold, 0.03)


if __name__ == "__main__":
    unittest.main()
