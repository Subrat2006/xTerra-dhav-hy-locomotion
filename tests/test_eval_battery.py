"""Checks for the command battery of scripts/eval_policy_dhav1w.py: the combined and stand requests are in it, and their report shows falls and creep."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO)]
import eval_policy_dhav1w as ev  # noqa: E402


class EvalBatteryTest(unittest.TestCase):
    def test_battery_has_combined_and_stand_requests(self):
        battery = ev.make_battery(["forward", "mixed", "stand"], [8.0], [], [])
        self.assertEqual([b[0] for b in battery], ["forward"] + ["mixed"] * len(ev.MIXED_CMDS) + ["stand"])
        self.assertEqual(battery[-1][1], (0.0, 0.0, 0.0))
        for cmd in ev.MIXED_CMDS:                                   # combined means at least two parts asked at once
            self.assertGreaterEqual(sum(abs(c) > 0 for c in cmd), 2, cmd)
        self.assertEqual(max(c[0] for c in ev.MIXED_CMDS), 8.0)     # steering is checked up to the sprint ceiling

    def test_report_shows_a_fall_and_the_creep(self):
        base = dict(terrain="flat", cmd_vx=2.0, cmd_vy=0.5, cmd_wz=1.0, vx_mean=2.1, vy_mean=0.4, yaw_mean=0.7,
                    vx_err_rms=0.1, vy_err_rms=0.1, yaw_err_rms=0.3)
        stand = dict(terrain="flat", axis="stand", drift_m=0.138, speed_mean=0.015, yaw_turned_deg=2.0,
                     height_mean=0.42, height_std=0.001, action_rate_mean=0.0, wheel_speed_mean=0.2, fell=False)
        text = ev.mixed_and_stand_report([{**base, "axis": "mixed", "fell": True}, {**base, "axis": "forward"}, stand])
        self.assertEqual(text.count("FELL"), 1)
        self.assertIn("0.138", text)
        self.assertEqual(len(text.splitlines()), 7)                 # 2 headers + 1 mixed row, blank, 2 headers + 1 stand row
        self.assertEqual(ev.mixed_and_stand_report([{**base, "axis": "forward"}]), "")


if __name__ == "__main__":
    unittest.main()
