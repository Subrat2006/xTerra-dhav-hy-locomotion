"""Register the blind DHAV-1W high-speed task and its stock PPO/MLP runner.

The adaptive forward cap ranges from 0.5 to 6 m/s for the field and sprint stages
and to 5 m/s otherwise. Smooth velocity references, terrain/payload curricula and
the training stages live in the builder.
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase1_highspeed_env_cfg import configure_training_stage, dhav1w_phase1_highspeed_env_cfg
from .rl_cfg import (
    Dhav1wVelocityRunner,
    dhav1w_phase1_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_highspeed_env_cfg(),
    play_env_cfg=dhav1w_phase1_highspeed_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

def _field_cfg(play=False):
    # The field viewer needs the same terrain/contact events as training.
    cfg = dhav1w_phase1_highspeed_env_cfg()
    configure_training_stage(cfg, "field")
    if play:
        cfg.recorders.pop("episode_end")   # training-only extra physics pass; nothing reads it in the viewer
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.max_init_terrain_level = 4
        cfg.curriculum.clear()
        twist = cfg.commands["twist"]
        twist.rel_dash_envs = 1.0
        twist.ranges.lin_vel_x = (5.0, 5.0)
    return cfg


register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Field",
    env_cfg=_field_cfg(),
    play_env_cfg=_field_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
