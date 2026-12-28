"""Checks for scripts/_policy_hud.py: each output lands in its joint's cell whatever the action order, and the window statistics are right."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _policy_hud import PolicyHud  # noqa: E402

LEGS = ("FL", "FR", "RL", "RR")


class PolicyHudTest(unittest.TestCase):
    def test_cells_follow_joint_names_and_stats_cover_the_window(self):
        # Legs first, then wheels: not the deploy order, so a wrong mapping shows.
        names = [f"{leg}_{part}_joint" for leg in LEGS for part in ("hip", "thigh", "calf")]
        names += [f"{leg}_wheel_joint" for leg in LEGS]
        hud = PolicyHud(names, step_dt=0.02, window_s=0.1)          # a 5-step window
        action = np.arange(16.0)                                     # FL legs 0 1 2, FL wheel 12
        for k in range(8):                                           # the 0.9 m/s error of step 0 leaves the window
            wobble = 0.5 * (k % 2)                                   # legs move 0.5 every step, wheels do not
            hud.push([3.0, 0.0, 0.0], [2.1 if k == 0 else 2.8, 0.0, 0.1],
                     action + wobble * (np.arange(16) < 12), [0.0, 0.0, -1.0])
        font, corner, left, right = hud.overlay()
        rows = dict(zip((r.strip() for r in left.split("\n")), right.split("\n")))
        self.assertEqual(len(left.split("\n")), len(right.split("\n")))
        self.assertEqual(rows["FL"].split(), ["+0.50", "+1.50", "+2.50", "+12.00"])
        self.assertEqual(rows["RR"].split(), ["+9.50", "+10.50", "+11.50", "+15.00"])
        self.assertEqual(rows["Error now"].split(), ["-0.20", "+0.00", "+0.10"])
        self.assertEqual(rows["Error RMS, last 0.1 s"].split(), ["0.20", "0.00", "0.10"])
        self.assertEqual(rows["Output change per step, last 0.1 s"], "legs 0.50   wheels 0.00")
        self.assertEqual(rows["Largest output now"], "legs 11.50   wheels 15.00")
        self.assertEqual(rows["Tilt"], "0.0 deg")
        hud.clear()
        hud.push([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], action, [0.0, 0.0, -1.0])
        self.assertEqual(hud.overlay()[3].split("\n")[3].split()[0], "1.00")   # the old window is gone


if __name__ == "__main__":
    unittest.main()
