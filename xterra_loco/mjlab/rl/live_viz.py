"""Live MuJoCo window onto the envs being trained (``train.py --viz``).

Mirrors one training env into mjlab's native viewer after env steps. It only
reads simulation state: mouse forces, the reset key and the pause key are
disabled so that watching cannot change what the policy learns.

The window is optional. If it cannot open, or it is closed, training
carries on without it. The robot pauses while PPO updates the networks, because
no env is stepping then.

Keys: ``,`` / ``.`` previous / next env, ``-`` / ``=`` previous / next terrain type,
``P`` reward plots, ``R`` command arrows.
"""

from __future__ import annotations

import os
import time
import traceback

import glfw
import mujoco
import torch

from mjlab.viewer import NativeMujocoViewer
from mjlab.viewer.base import ViewerAction
from mjlab.viewer.native.keys import KEY_EQUAL, KEY_MINUS

# Passed from train.py to the runner, which mjlab builds with a fixed signature.
VIZ_ENV_VAR = "XTERRA_VIZ"
VIZ_START_ENV_VAR = "XTERRA_VIZ_ENV"

_MAX_FPS = 30.0
_COMMAND_NAME = "twist"
_VIEW_ONLY_ACTIONS = {
    ViewerAction.PREV_ENV,
    ViewerAction.NEXT_ENV,
    ViewerAction.TOGGLE_PLOTS,
    ViewerAction.TOGGLE_DEBUG_VIS,
}


class _TrainingViewer(NativeMujocoViewer):
    """Native viewer driven by the training loop rather than its own loop."""

    def __init__(self, env) -> None:
        super().__init__(env, policy=None, enable_perturbations=False)
        self._terrain_jump = 0

    def setup(self) -> None:
        super().setup()
        # No secondary data means the stock viewer skips drawing the other envs,
        # which would otherwise cost one mj_forward per env on every frame.
        self.vd = None

    def _set_status_overlay(self, viewer: mujoco.viewer.Handle) -> None:
        # Replaces the stock pause/real-time readout, which only applies when
        # the viewer runs its own loop.
        env = self.env.unwrapped
        i = self.env_idx
        command = env.command_manager.get_command(_COMMAND_NAME)[i, 0].item()
        speed = env.scene["robot"].data.root_link_lin_vel_b[i, 0].item()
        terrain = env.scene.terrain
        names = list(terrain.cfg.terrain_generator.sub_terrains)
        ground = names[terrain.terrain_types[i].item()]
        level = terrain.terrain_levels[i].item()
        load = env.sim.model.body_mass[i, env.scene["payload"].indexing.body_ids[0]].item()
        viewer.set_texts((
            mujoco.mjtFontScale.mjFONTSCALE_150.value,
            mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
            "TRAINING\nEnv\nTerrain\nLevel\nPayload\nStep\nCommand vx\nActual vx",
            f"\n{i}  ({env.num_envs} total)\n{ground}\n{level}\n{load:.1f} kg\n"
            f"{self._step_count}\n{command:+.2f} m/s\n{speed:+.2f} m/s",
        ))

    def _safe_key_callback(self, key: int) -> None:
        # Runs on the viewer's thread, so the jump is only noted here. These two keys
        # are the stock speed controls, which do nothing during training.
        if key == KEY_MINUS:
            self._terrain_jump -= 1
        elif key == KEY_EQUAL:
            self._terrain_jump += 1
        else:
            super()._safe_key_callback(key)

    def _apply_terrain_jump(self) -> None:
        """Go to the first env on the previous or next terrain type."""
        jump, self._terrain_jump = self._terrain_jump, 0
        if jump == 0:
            return
        types = self.env.unwrapped.scene.terrain.terrain_types
        present = types.unique()
        here = (present == types[self.env_idx]).nonzero().item()
        target = present[(here + jump) % len(present)]
        self.env_idx = (types == target).nonzero()[0].item()
        self._clear_histories()

    def apply_view_keys(self) -> None:
        """Apply keys that change the view and drop those that would touch training."""
        while self._actions:
            action, payload = self._actions.popleft()
            if action in _VIEW_ONLY_ACTIONS:
                self._handle_custom_action(action, payload)
        self._apply_terrain_jump()


def attach_live_viewer(env) -> None:
    """Show ``env`` live by wrapping its ``step``; failures never stop training."""
    try:
        # Checked first: with no display, the viewer exits the whole process
        # instead of raising.
        if not glfw.init():
            raise RuntimeError("no display")
        viewer = _TrainingViewer(env)
        viewer.setup()
        viewer.env_idx = int(os.environ.get(VIZ_START_ENV_VAR, 0)) % env.unwrapped.num_envs
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] --viz: viewer unavailable, training without it: {e}")
        return

    env_step = env.step
    next_frame = 0.0

    def detach(message: str) -> None:
        env.step = env_step
        print(f"[INFO] --viz: {message}; training continues.")
        try:
            viewer.close()
        except Exception:  # noqa: BLE001
            pass

    def step(actions: torch.Tensor):
        nonlocal next_frame
        result = env_step(actions)
        viewer._step_count += 1
        now = time.perf_counter()
        if now < next_frame:
            return result
        next_frame = now + 1.0 / _MAX_FPS
        if not viewer.is_running():
            detach("viewer closed")
            return result
        try:
            viewer.apply_view_keys()
            viewer.sync_env_to_viewer()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            detach("viewer failed")
        return result

    env.step = step
    print("[INFO] --viz: live viewer on. Closing the window does not stop training.")
