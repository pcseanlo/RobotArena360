import unittest

import numpy as np

from robotarena360.physics.physics_stability_diagnostics import summarize_physics_stability


class PhysicsStabilityDiagnosticsTests(unittest.TestCase):
    def test_summary_flags_dual_support_and_reports_motion(self) -> None:
        object_pos = [
            np.array([[0.001 * step, 0.0, 0.1]], dtype=np.float32)
            for step in range(8)
        ]
        object_quat = [
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
            for _ in range(8)
        ]
        background_force = [
            np.array([0.0 if step < 5 else 0.10], dtype=np.float32)
            for step in range(8)
        ]
        surface_force = [
            np.array([0.0 if step < 5 else 0.20], dtype=np.float32)
            for step in range(8)
        ]

        summary = summarize_physics_stability(
            object_names=["obj_test"],
            object_mass=np.array([0.05], dtype=np.float32),
            object_pos=np.asarray(object_pos),
            object_quat_wxyz=np.asarray(object_quat),
            background_contact_force=np.asarray(background_force),
            surface_contact_force=np.asarray(surface_force),
            surface_names=["operation_surface"],
            sim_dt=0.1,
            control_decimation=1,
            contact_threshold=0.05,
            warmup_seconds=0.5,
        )

        self.assertTrue(summary["finite"])
        self.assertTrue(summary["background_mask_recommended"])
        self.assertAlmostEqual(summary["objects"][0]["translation_step_p95_mm"], 1.0, places=4)
        self.assertGreater(summary["objects"][0]["dual_support_fraction"], 0.0)


if __name__ == "__main__":
    unittest.main()
