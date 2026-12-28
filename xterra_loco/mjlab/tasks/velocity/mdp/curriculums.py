"""Terrain curriculum based on survival, and speed curricula."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def speed_from_terrain_level(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    x_min: float,
    x_max: float,
) -> dict[str, torch.Tensor]:
    """Raise the forward speed ceiling as the fleet earns harder terrain.

    One ceiling for the whole fleet, linear in the mean terrain level:
    ``cap = x_min + (x_max - x_min) * mean_level / (max_level - 1)``. Terrain
    levels are promoted per environment by the ``terrain_levels`` curriculum,
    so this ties "how fast may I be asked to go" to "how rough a surface the
    fleet has shown it can cross".
    """
    del env_ids  # fleet-wide

    terrain = env.scene.terrain
    assert terrain is not None
    command_term = env.command_manager.get_term(command_name)
    assert command_term is not None

    levels = terrain.terrain_levels.float()
    span = max(int(terrain.max_terrain_level) - 1, 1)
    frac = (levels.mean() / span).clamp(0.0, 1.0)
    cap = x_min + (x_max - x_min) * float(frac)

    command_term.cfg.ranges.lin_vel_x = (-cap, cap)

    return {
        "speed_cap_x": torch.tensor(cap),
        "terrain_level_mean": levels.mean(),
    }


def terrain_levels_survival(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    min_progress: float = 0.3,
) -> dict[str, torch.Tensor]:
    """Promote envs that survive and make progress; demote envs that fall.

    Replaces ``terrain_levels_vel``, which promotes only after half a tile of
    travel: 12 m in a 14 s episode, while the 0.5 m/s starting speed cap covers
    7 m. That leaves the fleet on row 0, and the speed cap with it.

    ``min_progress`` is a fraction of the commanded path. It is well below 1
    because a command can change heading mid-episode, which shortens the net
    displacement this measures.
    """
    terrain = env.scene.terrain
    assert terrain is not None
    levels_before_any_step = env.common_step_counter == 0
    if levels_before_any_step:
        return {"mean": terrain.terrain_levels.float().mean()}

    term = env.command_manager.get_term(command_name)
    requested = term.metrics["requested_path"][env_ids]
    tracked = term.metrics["tracked_path"][env_ids]
    # Stops/reversals at the end do not rewrite the preceding traversal exam.
    moved = (requested > 1.0) & (term.metrics["terrain_excursion"][env_ids] > 1.5)
    move_up = (env.reset_time_outs[env_ids] & ~env.reset_terminated[env_ids]
               & moved & (tracked >= min_progress * requested))
    names = list(terrain.cfg.terrain_generator.sub_terrains)
    if "drop" in names:
        on_drop = terrain.terrain_types[env_ids] == names.index("drop")
        move_up &= ~on_drop | (term.metrics["drop_landed"][env_ids] > 0)
    move_down = env.reset_terminated[env_ids]
    terrain.update_env_origins(env_ids, move_up, move_down)

    levels = terrain.terrain_levels.float()
    result = {"mean": levels.mean(), "max": levels.max()}
    for column, name in enumerate(names):
        mask = terrain.terrain_types == column
        if mask.any():
            result[name] = levels[mask].mean()
    return result


def speed_from_performance(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    x_start: float,
    x_max: float,
    x_reverse: float,
    step: float = 0.1,
    min_survival: float = 0.9,
    lower_survival: float = 0.75,
    max_tracking_rmse: float = 0.15,
    # 0.05 gave a 0.16 m/s tolerance at a 3.2 m/s cap, while field_v1 held
    # 0.34-0.44 m/s RMSE there with 0.87-0.89 survival, so the cap could never
    # rise whatever the survival. 0.12 allows 0.38 m/s at 3.2 m/s (12% of the cap).
    tracking_fraction: float = 0.12,
    min_exposure_s: float = 1.0,
    promotion_windows: int = 2,
    # A (warm) start resets every env at once on the easiest terrain, so the
    # first episodes end early: capcheck_tol012 (1024 envs) demoted 3.2 -> 2.6
    # on those windows alone. No demotion until a window reaches lower_survival
    # or this many episode lengths have passed since this process started.
    grace_episodes: float = 5.0,
) -> dict[str, torch.Tensor]:
    """Promote on sustained settled RMSE; demote even without successful samples.

    Version 2 discards old endpoint-ratio counters, retaining the saved cap.
    Per-step command metrics include earlier plateaus and failed episodes, not
    just the velocity on a surviving episode's final frame.
    """
    if getattr(env, "_xt_speed_state_version", None) != 2:
        env._xt_speed_state_version = 2
        env._xt_speed_cap = float(getattr(env, "_xt_speed_cap", x_start))
        env._xt_speed_ended = 0
        env._xt_speed_survived = 0
        env._xt_speed_atcap_n = 0
        env._xt_speed_atcap_sum = 0.0
        env._xt_speed_passing_windows = 0
        env._xt_speed_last_survival = 0.0
        env._xt_speed_last_tracking = 0.0
        env._xt_speed_last_exposure = 0.0
    env._xt_speed_cap = min(max(float(env._xt_speed_cap), x_start), x_max)

    term = env.command_manager.get_term(command_name)
    if env.common_step_counter > 0:
        # Not an `_xt_speed*` name, so it is not saved in checkpoints: a resume
        # gets its own grace, measured from its own first step.
        if not hasattr(env, "_xt_cap_grace_start"):
            env._xt_cap_grace_start = env.common_step_counter
            env._xt_cap_grace_open = True
        ended = env.reset_time_outs[env_ids] | env.reset_terminated[env_ids]
        survived = env.reset_time_outs[env_ids] & ~env.reset_terminated[env_ids]
        # Sprint envs are asked for more than the wheels give on purpose, and omni envs
        # side-step and turn; their falls say nothing about whether the cap itself is safe.
        sprint = getattr(term, "is_sprint_env", None)
        if sprint is not None:
            sprint = sprint | getattr(term, "is_omni_env", torch.zeros_like(sprint))
            survived = survived & ~sprint[env_ids]
            ended = ended & ~sprint[env_ids]
        env._xt_speed_ended += int(ended.sum())
        env._xt_speed_survived += int(survived.sum())

        count = term.metrics["settled_x_cnt"][env_ids]
        squared_error = term.metrics["settled_x_err2"][env_ids]
        env._xt_speed_atcap_n += int(count[ended].sum())
        env._xt_speed_atcap_sum += float(squared_error[ended].sum())

        if env._xt_speed_ended >= env.num_envs:
            survival = env._xt_speed_survived / env._xt_speed_ended
            n = env._xt_speed_atcap_n
            tracking = (env._xt_speed_atcap_sum / n) ** 0.5 if n else 0.0
            enough = n * env.step_dt >= max(min_exposure_s, env.num_envs * 0.1)
            tolerance = max(max_tracking_rmse, tracking_fraction * env._xt_speed_cap)
            env._xt_speed_last_survival = survival
            env._xt_speed_last_tracking = tracking
            env._xt_speed_last_exposure = n * env.step_dt
            grace_steps = grace_episodes * env.max_episode_length
            if survival >= lower_survival or (
                env.common_step_counter - env._xt_cap_grace_start >= grace_steps
            ):
                env._xt_cap_grace_open = False
            if survival < lower_survival:
                if not env._xt_cap_grace_open:
                    env._xt_speed_cap = max(env._xt_speed_cap - step, float(x_start))
                env._xt_speed_passing_windows = 0
            elif survival >= min_survival and enough and tracking <= tolerance:
                env._xt_speed_passing_windows += 1
                if env._xt_speed_passing_windows >= promotion_windows:
                    env._xt_speed_cap = min(env._xt_speed_cap + step, float(x_max))
                    env._xt_speed_passing_windows = 0
            else:
                env._xt_speed_passing_windows = 0
            env._xt_speed_ended = 0
            env._xt_speed_survived = 0
            env._xt_speed_atcap_n = 0
            env._xt_speed_atcap_sum = 0.0

    cap = env._xt_speed_cap
    term.cfg.ranges.lin_vel_x = (-min(cap, float(x_reverse)), cap)
    return {
        "speed_cap_x": torch.tensor(cap),
        "survival": torch.tensor(env._xt_speed_last_survival),
        "at_cap_rmse": torch.tensor(env._xt_speed_last_tracking),
        "at_cap_exposure_s": torch.tensor(env._xt_speed_last_exposure),
        "passing_windows": torch.tensor(env._xt_speed_passing_windows),
        "start_grace": torch.tensor(float(getattr(env, "_xt_cap_grace_open", True))),
    }

