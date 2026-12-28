# Exercise real mjlab physics, all active rewards and deployment export without training.
"""Run from the repository root: .venv/bin/python tests/smoke_stability.py."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/xterra-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/xterra-cache")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import warp as wp
wp.config.kernel_cache_dir = "/tmp/xterra-warp-cache"
from mjlab.envs import ManagerBasedRlEnv
from xterra_loco.deploy.mjlab_writer import dump_deploy_descriptor
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import (
    dhav1w_phase1_highspeed_env_cfg, configure_training_stage,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("rolling", "robust", "field", "sprint", "stride", "sprint_dr", "polish", "polish_dr", "agile"), default="rolling")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--checkpoint", help="Also check strict warm-start/save/load; never trains.")
    args = parser.parse_args()
    cfg = dhav1w_phase1_highspeed_env_cfg()
    configure_training_stage(cfg, args.stage)
    cfg.scene.num_envs = 4
    cfg.scene.terrain.terrain_generator.num_rows = 2
    cfg.commands["twist"].debug_vis = False
    if args.stage == "agile":   # the terms that are off by default: switch them on so they run
        for name, weight in (("sprint_pair", 1.0), ("swing_height", -0.5), ("mean_tracking", -1.0),
                             ("forward_wobble", -2.0), ("fast_pay", 4.0), ("unasked_motion", -4.0), ("power_over_budget", -2.0)):
            cfg.rewards[name].weight = weight
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import add_wheel_top_speed
        add_wheel_top_speed(cfg, 33.0, 35.0, 0)   # train.py --wheel_top_speed: the slower hardware wheel, at once
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (4, 360)
        assert obs["critic"].shape == (4, 414)
        out = Path("analysis/stability_checks") / args.stage
        dump_deploy_descriptor(env, str(out), num_one_step_obs=60, raw_action_clip=100.)
        if args.checkpoint:
            from dataclasses import asdict
            from mjlab.rl import RslRlVecEnvWrapper
            from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import (
                Dhav1wVelocityRunner, dhav1w_phase1_ppo_runner_cfg,
            )
            runner = Dhav1wVelocityRunner(RslRlVecEnvWrapper(env, clip_actions=100.),
                                         asdict(dhav1w_phase1_ppo_runner_cfg()), device="cpu")
            twist = env.command_manager.get_term("twist")
            floor = cfg.curriculum["speed_levels"].params["x_start"]
            runner.warm_start(args.checkpoint)  # strict: raises if the networks differ
            runner._seed_speed_cap(args.checkpoint)  # --warm_start_keep_cap path
            donor = float(env._xt_speed_cap)
            assert donor > floor, f"donor cap {donor} not seeded"
            path = str(out / "checkpoint_contract.pt")
            runner.save(path)
            env._xt_speed_cap = floor
            runner.load(path)  # a resume must bring the saved cap back
            assert abs(env._xt_speed_cap - donor) < 1e-6
            assert abs(twist.cfg.ranges.lin_vel_x[1] - donor) < 1e-6
            env._xt_speed_cap = floor
            runner.warm_start(path)  # a plain warm start must not
            assert env._xt_speed_cap == floor
            print("WARM START / CAP SAVE-LOAD PASSED", donor)
        for _ in range(args.steps):
            obs, reward, _, _, _ = env.step(torch.zeros(4, 16))
            assert bool(torch.isfinite(reward).all())
            assert all(bool(torch.isfinite(v).all()) for v in obs.values())
        if args.stage == "agile":
            # rewards.pair_support reads the wheels as FL, FR, RL, RR; swing_height_excess reads axle height over the ground.
            from xterra_loco.mjlab.tasks.velocity.mdp.domain_randomization import wheel_damping_for_top_speed
            wheel_damping = env.sim.model.dof_damping[:, env.scene["robot"].indexing.joint_v_adr[[3, 7, 11, 15]].long()]
            assert bool(((wheel_damping >= wheel_damping_for_top_speed(35.0) - 1e-6)
                         & (wheel_damping <= wheel_damping_for_top_speed(33.0) + 1e-6)).all()), wheel_damping
            assert wheel_damping.shape == (4, 4) and wheel_damping.std() > 0, wheel_damping   # each robot its own wheel
            assert env.scene["wheels_ground_contact"].primary_names == [f"{leg}_wheel_collision" for leg in ("FL", "FR", "RL", "RR")]
            heights = env.scene["foot_height_scan"].data.heights
            assert heights.shape == (4, 4) and bool(((heights > 0.06) & (heights < 0.11)).all()), heights
        if args.stage == "field":
            # Verify actual solver contacts in a grass world use its reset draw.
            sim = env.sim
            wp_data = sim.wp_data
            n = int(wp_data.nacon.numpy()[0])
            pairs = wp_data.contact.geom.numpy()[:n]
            worlds = wp_data.contact.worldid.numpy()[:n]
            grip = wp_data.contact.friction.numpy()[:n, 0]
            wheel_ids = [sim.mj_model.geom(f"robot/{leg}_wheel_collision").id
                     for leg in ("FL", "FR", "RL", "RR")]
            on_grass = env.scene.terrain.terrain_types.cpu().numpy()[worlds] == 0
            on_ground = np.any(sim.mj_model.geom_group[pairs] == 0, axis=1)
            selected = np.isin(pairs, wheel_ids).any(axis=1) & on_grass & on_ground
            assert selected.any(), "Expected a wheel touching the grass"
            actual = grip[selected]
            drawn = sim.model.geom_friction[worlds[selected], wheel_ids[0], 0].cpu().numpy()
            np.testing.assert_allclose(actual, drawn)
            assert ((0.30 <= actual) & (actual <= 0.80)).all()
            print("Grass wheel/ground solver grip:", np.unique(actual))
            for motor in env.scene["robot"].actuators:
                ratio = motor.velocity_limit_motor / motor.cfg.velocity_limit
                assert bool(((ratio >= 0.81999) & (ratio <= 1.00001)).all())
                assert torch.allclose(ratio, motor.saturation_effort / motor.cfg.saturation_effort)
                assert ratio.std() > 0
        if args.stage == "polish_dr":
            # The hardware randomisation must reach the actuators and the model, per env.
            robot = env.scene["robot"]
            for motor in robot.actuators:
                strength = motor.force_limit / motor.cfg.effort_limit
                assert bool(((strength >= 0.84999) & (strength <= 1.05001)).all()) and strength.std() > 0
                kp_or_kd = motor.damping / motor.default_damping
                assert bool(((kp_or_kd >= 0.84999) & (kp_or_kd <= 1.15001)).all()) and kp_or_kd.std() > 0
            leg = robot.indexing.joint_v_adr[:12].long()
            friction = env.sim.model.dof_frictionloss[:, leg]
            assert bool(((friction >= 0.2) & (friction <= 0.6)).all()) and friction.std() > 0
            assert torch.isfinite(env.reward_manager._step_reward).all()
            print("polish_dr strength/gains/friction randomised:", float(strength.min()), float(friction.max()))
        # Explicitly exercise interval force expiry and a subset episode reset.
        impulse = env.event_manager.get_term_cfg("trunk_impulse").func
        impulse._interval_time_left[:] = 0
        impulse._quiet[:] = False
        env.step(torch.zeros(4, 16))
        assert bool(impulse._active.all())
        env.reset(env_ids=torch.tensor([0, 2]))
        assert not bool(impulse._active[[0, 2]].any())
        for _ in range(8):
            obs, reward, _, _, _ = env.step(torch.zeros(4, 16))
            assert bool(torch.isfinite(reward).all())
        assert not bool(impulse._active.any())
        root_body = env.scene["robot"].indexing.root_body_id
        assert bool((env.sim.data.xfrc_applied[:, root_body] == 0).all())
        result = {"stage": args.stage, "steps": args.steps+9,
                  "actor": list(obs["actor"].shape), "critic": list(obs["critic"].shape),
                  "finite": True, "force_reset": True}
        out.mkdir(parents=True, exist_ok=True)
        (out / "smoke.json").write_text(json.dumps(result, indent=2)+"\n")
        print("SMOKE PASSED", result)
    finally:
        env.close()


if __name__ == "__main__":
    main()
