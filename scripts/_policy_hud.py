"""On-screen readout for the policy viewers: the command the policy is given, the motion
measured, the policy's 16 outputs, and statistics over the last 2 s.

Used by ``scripts/mjlab/play.py``, ``scripts/eval_policy_dhav1w.py`` and
``scripts/sim2sim_mujoco_dhav1w.py`` when a MuJoCo window is open.
"""

from collections import deque

import mujoco
import numpy as np

_LEGS = ("FL", "FR", "RL", "RR")
_PARTS = ("hip", "thigh", "calf", "wheel")


class PolicyHud:
    """Call ``push`` once per policy step and give ``overlay()`` to ``viewer.set_texts``."""

    def __init__(self, action_names, step_dt: float, window_s: float = 2.0):
        # action_names[k] is the joint that output k drives, e.g. "FL_hip_joint".
        cells = [(_LEGS.index(n[:2]), _PARTS.index(n.split("_")[1])) for n in action_names]
        self._leg, self._part = (np.array(c) for c in zip(*cells))
        self._window_s = window_s
        steps = max(1, round(window_s / step_dt))
        self._error = deque(maxlen=steps)   # measured - command, per step
        self._change = deque(maxlen=steps)  # |output - previous output|, per step
        self._previous = None
        self._text = ("", "")

    def clear(self) -> None:
        """Forget the window, e.g. when another robot is selected."""
        self._error.clear()
        self._change.clear()
        self._previous = None

    def push(self, command, measured, action, gravity_b) -> None:
        """``command`` and ``measured`` are (vx, vy, wz) in the body frame, ``action`` the
        policy output in action units, ``gravity_b`` the unit gravity vector in the body frame."""
        command, measured, action = (np.asarray(x, dtype=float) for x in (command, measured, action))
        command, measured = command[:3], measured[:3]
        self._error.append(measured - command)
        if self._previous is not None:
            self._change.append(np.abs(action - self._previous))
        self._previous = action
        rms = np.sqrt(np.mean(np.square(self._error), axis=0))
        change = np.mean(self._change, axis=0) if self._change else np.zeros_like(action)
        wheel = self._part == 3
        grid = np.zeros((4, 4))
        grid[self._leg, self._part] = action
        tilt = np.degrees(np.arccos(np.clip(-float(gravity_b[2]), -1.0, 1.0)))
        last = f"last {self._window_s:g} s"

        def row(values, sign="+"):
            return "   ".join(f"{v:{sign}.2f}" for v in values)

        rows = [
            ("Command  vx, vy (m/s), wz (rad/s)", row(command)),
            ("Measured", row(measured)),
            ("Error now", row(measured - command)),
            (f"Error RMS, {last}", row(rms, "")),
            ("Policy output", "hip   thigh   calf   wheel"),
            *((f"   {leg}", row(grid[k])) for k, leg in enumerate(_LEGS)),
            ("Largest output now", f"legs {np.abs(action[~wheel]).max():.2f}   wheels {np.abs(action[wheel]).max():.2f}"),
            (f"Output change per step, {last}", f"legs {change[~wheel].mean():.2f}   wheels {change[wheel].mean():.2f}"),
            ("Tilt", f"{tilt:.1f} deg"),
        ]
        self._text = tuple("\n".join(column) for column in zip(*rows))

    def overlay(self) -> tuple:
        return (mujoco.mjtFontScale.mjFONTSCALE_150.value, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT.value, *self._text)
