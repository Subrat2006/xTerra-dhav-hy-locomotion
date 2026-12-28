"""Checks for the measured leg motor curve in training (mdp/bench_motor.py): the curve itself, mirrored braking,
the per-robot switch, and that the torque-headroom charge reads each robot against its own curve."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analysis" / "experiments" / "2026-11-25_cot_speed_probe"))
import bench_motor as probe  # noqa: E402  (the evaluator's copy of the curve)
from mjlab.actuator.actuator import ActuatorCmd  # noqa: E402
from mjlab.actuator.dc_actuator import dc_motor_clip  # noqa: E402
from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import (  # noqa: E402
    EFFORT_HIP, EFFORT_KNEE, HIP_NO_LOAD_SPEED, KNEE_NO_LOAD_SPEED)
from xterra_loco.mjlab.tasks.velocity.mdp import bench_motor as bm, rewards  # noqa: E402


def t(*x):
    return torch.tensor([list(x)], dtype=torch.float)


class BenchMotorTest(unittest.TestCase):
    def test_curve_matches_the_evaluator_copy_and_is_mirrored(self):
        w = torch.linspace(-30.0, 30.0, 121)[None]
        hip = bm.bench_limit(w, torch.ones_like(w), torch.full_like(w, HIP_NO_LOAD_SPEED), torch.full_like(w, EFFORT_HIP))
        knee = bm.bench_limit(w, torch.full_like(w, 2.0), torch.full_like(w, KNEE_NO_LOAD_SPEED), torch.full_like(w, EFFORT_KNEE))
        np.testing.assert_allclose(hip[0].numpy(), probe.bench_torque(w[0].numpy()), atol=1e-4)
        np.testing.assert_allclose(knee[0].numpy(), 2.0 * probe.bench_torque(2.0 * w[0].numpy()), atol=1e-4)
        self.assertTrue(torch.equal(hip, hip.flip(1)))                       # same limit at +w and -w
        self.assertAlmostEqual(float(bm.bench_limit(t(8.6), t(2.0), t(KNEE_NO_LOAD_SPEED), t(EFFORT_KNEE))), 43.5, delta=0.5)

    def test_weak_battery_and_weak_motor_lower_the_limit(self):
        full = bm.bench_limit(t(15.0), t(1.0), t(HIP_NO_LOAD_SPEED), t(EFFORT_HIP))
        sag = bm.bench_limit(t(15.0), t(1.0), t(0.9 * HIP_NO_LOAD_SPEED), t(EFFORT_HIP))
        weak = bm.bench_limit(t(15.0), t(1.0), t(HIP_NO_LOAD_SPEED), t(0.85 * EFFORT_HIP))
        self.assertLess(float(sag), float(full))
        self.assertAlmostEqual(float(weak), 0.85 * float(full), places=4)

    def test_control_law_official_or_measured_per_robot(self):
        # Two robots, one knee each, turning at +8.6 rad/s; the PD demand is far past any limit, both ways.
        vel = torch.tensor([[8.6], [8.6]])
        params = {"stiffness": torch.full((2, 1), 40.0), "damping": torch.ones(2, 1),
                  "saturation_effort": torch.full((2, 1), EFFORT_KNEE), "velocity_limit_motor": torch.full((2, 1), KNEE_NO_LOAD_SPEED),
                  "force_limit": torch.full((2, 1), EFFORT_KNEE), "bench_gear": torch.tensor([[0.0], [2.0]])}
        for push, official in ((50.0, 7.7), (-50.0, -80.0)):                 # driving, then braking
            cmd = ActuatorCmd(position_target=torch.full((2, 1), push), velocity_target=torch.zeros(2, 1),
                              effort_target=torch.zeros(2, 1), pos=torch.zeros(2, 1), vel=vel)
            out = bm.BenchDcMotor.control_law(params, cmd)
            self.assertAlmostEqual(float(out[0]), official, delta=0.1)       # official curve: weak drive, full brake
            self.assertAlmostEqual(float(out[1]), 43.5 * (1 if push > 0 else -1), delta=0.5)   # measured: same both ways
        plain = dc_motor_clip(torch.full((2, 1), 2000.0), params["saturation_effort"], params["velocity_limit_motor"],
                              params["force_limit"], vel)
        self.assertAlmostEqual(float(plain[0]), 7.7, delta=0.1)

    def test_event_switches_all_leg_motors_of_a_robot_together(self):
        legs = NS(bench_gear=torch.zeros(400, 8), cfg=NS(effort_limit=EFFORT_HIP))
        knees = NS(bench_gear=torch.zeros(400, 4), cfg=NS(effort_limit=EFFORT_KNEE))
        wheels = NS(cfg=NS(effort_limit=14.0))
        env = NS(scene={"robot": NS(actuators=[legs, knees, wheels])}, device="cpu")
        torch.manual_seed(0)
        bm.bench_leg_motors(env, None, 0.5)
        on = legs.bench_gear[:, 0] > 0
        self.assertTrue(0.4 < on.float().mean() < 0.6)
        self.assertTrue(torch.equal(legs.bench_gear, on[:, None].float().expand(400, 8)))
        self.assertTrue(torch.equal(knees.bench_gear, 2.0 * on[:, None].float().expand(400, 4)))
        bm.bench_leg_motors(env, torch.arange(10), 0.0)                       # a reset with fraction 0 clears those robots
        self.assertEqual(float(legs.bench_gear[:10].sum() + knees.bench_gear[:10].sum()), 0.0)

    def test_headroom_is_read_against_each_robots_own_curve(self):
        # One knee per robot at 8.6 rad/s driving with 7.5 N.m: on the official curve that is the limit, on the measured one a sixth of it.
        knee = NS(target_ids=torch.tensor([0]), saturation_effort=torch.full((2, 1), EFFORT_KNEE),
                  velocity_limit_motor=torch.full((2, 1), KNEE_NO_LOAD_SPEED), force_limit=torch.full((2, 1), EFFORT_KNEE),
                  bench_gear=torch.tensor([[0.0], [2.0]]))
        robot = NS(data=NS(qfrc_actuator=torch.full((2, 1), 7.5), joint_vel=torch.full((2, 1), 8.6)), actuators=[knee])
        _, avail, _ = rewards.motor_load(robot, slice(None))
        self.assertAlmostEqual(float(avail[0]), 7.7, delta=0.1)
        self.assertAlmostEqual(float(avail[1]), 43.5, delta=0.5)
        env = NS(scene={"robot": robot})
        charge = rewards.torque_headroom(env, 0.85, NS(name="robot", joint_ids=slice(None)))
        self.assertGreater(float(charge[0]), 0.8)
        self.assertEqual(float(charge[1]), 0.0)


if __name__ == "__main__":
    unittest.main()
