#!/usr/bin/env python3
"""Play (visualize) a trained xTerra locomotion policy.

Usage:
    python scripts/mjlab/play.py xTerra-Mjlab-Velocity-Rough-Dhav1 --checkpoint-file logs/rsl_rl/dhav1_velocity/.../model_5000.pt
    python scripts/mjlab/play.py xTerra-Mjlab-Velocity-Flat-Dhav1 --agent zero  # test with zero actions
    python scripts/mjlab/play.py xTerra-Mjlab-Velocity-Rough-Dhav1 --agent random --num-envs 4

The MuJoCo window also shows, for the selected robot, the command it is given, the motion
measured, the policy's 16 outputs and statistics over the last 2 s (bottom left).
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import mjlab.tasks  # noqa: F401
import xterra_loco.mjlab.tasks  # noqa: F401

import mjlab.scripts.play as mjlab_play
from mjlab.viewer import NativeMujocoViewer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/, for the shared readout
from _policy_hud import PolicyHud  # noqa: E402


class HudViewer(NativeMujocoViewer):
    """The stock window plus the command and policy-output readout."""

    def setup(self) -> None:
        super().setup()
        env = self.env.unwrapped
        actions = env.action_manager
        names = [n for term in actions.active_terms for n in actions.get_term(term).target_names]
        self._hud = PolicyHud(names, env.step_dt)
        self._hud_env = self.env_idx

    def _execute_step(self) -> bool:
        ok = super()._execute_step()
        env, i = self.env.unwrapped, self.env_idx
        if i != self._hud_env:  # another robot was selected: start its statistics afresh
            self._hud.clear()
            self._hud_env = i
        robot = env.scene["robot"].data
        measured = (*robot.root_link_lin_vel_b[i, :2].tolist(), robot.root_link_ang_vel_b[i, 2].item())
        self._hud.push(
            env.command_manager.get_command("twist")[i].tolist(), measured,
            env.action_manager.action[i].tolist(), robot.projected_gravity_b[i].tolist(),
        )
        return ok

    def _set_status_overlay(self, viewer) -> None:
        # The stock method sends its own text straight to the window; catch it and send both.
        stock = []
        super()._set_status_overlay(SimpleNamespace(set_texts=stock.append))
        viewer.set_texts(stock + [self._hud.overlay()])


if __name__ == "__main__":
    mjlab_play.NativeMujocoViewer = HudViewer
    mjlab_play.main()
