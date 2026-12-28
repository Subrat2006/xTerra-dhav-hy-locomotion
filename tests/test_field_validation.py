"""Regression tests for the validation terrain and finish/failure accounting."""
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from validate_field import FinishGate, TRIALS, ev, forward_speed_metrics, make_scene


class FieldValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trial = next(t for t in TRIALS if t.terrain == "course")
        cls.model, cls.surface = make_scene(cls.trial, 7301)
        cls.idx = ev.index_model(cls.model)

    def test_contact_geometry(self):
        data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, data)

        def height(x):
            hit = np.zeros(1, dtype=np.int32)
            ray = mujoco.mj_ray(self.model, data, [x, 1, 2], [0, 0, -1],
                                None, True, -1, hit)
            self.assertGreater(ray, 0)
            return 2 - ray

        self.assertAlmostEqual(height(0), 0, places=5)
        self.assertGreater(height(4) - height(1), 0.3)
        self.assertAlmostEqual(height(10.01) - height(9.99), 0.10, places=4)
        self.assertAlmostEqual(height(11.99) - height(12.01), 0.10, places=4)
        duplicate, props = make_scene(self.trial, 7301)
        self.assertEqual(self.surface, props)
        np.testing.assert_array_equal(self.model.hfield_data, duplicate.hfield_data)
        changed, _ = make_scene(self.trial, 7302)
        self.assertFalse(np.array_equal(self.model.hfield_data, changed.hfield_data))

    def test_dry_and_damp_dash_use_the_same_obstacles_and_distinct_grip(self):
        dry, damp = (next(t for t in TRIALS if t.name == name)
                     for name in ("grass_dash", "grass_dash_damp"))
        dry_model, _ = make_scene(dry, 7301)
        damp_model, _ = make_scene(damp, 7301)
        np.testing.assert_array_equal(dry_model.hfield_data, damp_model.hfield_data)
        np.testing.assert_array_equal(dry_model.geom_pos, damp_model.geom_pos)
        for section in (0, 25, 50, 75):
            lip = dry_model.geom(f"turf_lip_{section}")
            self.assertGreaterEqual(2 * lip.size[2], 0.03)
            self.assertLessEqual(2 * lip.size[2], 0.08)
        for trial in TRIALS:
            model, props = make_scene(trial, 7301)
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
            data.qpos[2] -= 0.01
            mujoco.mj_forward(model, data)
            wheel_ids = {model.geom(f"{leg}_wheel_collision").id for leg in ("FL","FR","RL","RR")}
            hits = set()
            for contact in data.contact:
                wheels = wheel_ids.intersection(contact.geom)
                if wheels and 0 in model.geom_bodyid[contact.geom]:
                    np.testing.assert_allclose(contact.friction[:2], props["grip"])
                    self.assertEqual(contact.dim, 6)
                    hits.update(wheels)
            self.assertEqual(hits, wheel_ids, trial.name)
        self.assertLess(damp_model.geom("ground").friction[0], dry_model.geom("ground").friction[0])

    def test_forward_speed_separates_spikes_and_sustained_motion(self):
        t = np.arange(101) / 50
        # One second at the threshold, then a reversal and a shorter sprint.
        speeds = np.repeat([5., -2., 6.], [50, 35, 15])
        x = np.r_[0., np.cumsum(speeds * np.diff(t))]
        result = forward_speed_metrics(t, x)
        self.assertAlmostEqual(result["peak_forward_mps"], 6.)
        self.assertAlmostEqual(result["best_1s_forward_mps"], 5.)
        self.assertAlmostEqual(result["longest_at_5_s"], 1.)
        self.assertIsNone(forward_speed_metrics(t[:20], x[:20])["best_1s_forward_mps"])

    def test_field_train_and_play_commands(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w import _field_cfg
        cfg = _field_cfg()
        self.assertEqual(cfg.curriculum["speed_levels"].params["x_max"], 6.)
        self.assertEqual(cfg.rewards["directional_progress"].params["max_progress_rate"], 6.)
        self.assertEqual(_field_cfg(play=True).commands["twist"].ranges.lin_vel_x, (5., 5.))

    def test_failure_precedes_finish(self):
        data = mujoco.MjData(self.model)
        adr = self.idx.floating_base_qadr
        data.time = 0.01
        data.qpos[adr] = self.trial.distance
        gate = FinishGate(self.trial, self.idx)
        self.assertTrue(gate(self.model, data))
        self.assertEqual(gate.status, "finished")
        for axis in (1, 2):
            for degrees in (69.9, 70.1):
                quat = np.zeros(4)
                quat[0] = np.cos(np.radians(degrees/2))
                quat[axis] = np.sin(np.radians(degrees/2))
                data.qpos[adr+3:adr+7] = quat
                gate = FinishGate(self.trial, self.idx)
                self.assertTrue(gate(self.model, data))
                self.assertEqual(gate.status, "tilt" if degrees > 70 else "finished")


if __name__ == "__main__":
    unittest.main()
