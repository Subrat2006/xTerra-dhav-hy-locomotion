# Check the PPO mirror maps against physics: a mirrored state and mirrored actions must give mirrored observations.
"""Run from the repository root: .venv/bin/python tests/check_mirror_physics.py

One control step after a mirrored start every observation term must match its
mirror. Later steps drift apart as contacts resolve a step apart; that is
expected, so only step 1 is asserted."""
import os, torch
os.environ.setdefault("MPLCONFIGDIR", "/tmp/claude-1000/mpl")
from mjlab.envs import ManagerBasedRlEnv
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg, configure_training_stage
from xterra_loco.mjlab.rl.symmetry import mirror_group, mirror_actions, _JOINT_SWAP, _JOINT_SIGN

cfg = dhav1w_phase1_highspeed_env_cfg(); configure_training_stage(cfg, "rolling")
for k in ("encoder_bias", "base_inertia", "trunk_impulse", "surface"):
    cfg.events.pop(k)
cfg.events["payload"].params["empty_frac"] = 1.0
cfg.observations["actor"].enable_corruption = False
from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import get_dhav1w_robot_cfg
cfg.scene.entities["robot"] = get_dhav1w_robot_cfg(delayed=False)
cfg.scene.num_envs = 2; cfg.scene.terrain.terrain_generator.num_rows = 2
cfg.commands["twist"].debug_vis = False
env = ManagerBasedRlEnv(cfg=cfg, device="cpu"); env.reset()
robot = env.scene["robot"]
torch.manual_seed(3)
# Env 0: an asymmetric moving state. Env 1: its mirror about the world x-z plane
# through env 1's own origin.
root = torch.zeros(2, 13)
o = env.scene.env_origins
root[0, :3] = o[0] + torch.tensor([0.0, 0.0, 0.46])
q = torch.tensor([0.995, 0.03, 0.02, 0.09]); q = q / q.norm()          # w x y z
root[0, 3:7] = q
root[0, 7:10] = torch.tensor([1.2, 0.4, 0.05]); root[0, 10:13] = torch.tensor([0.3, -0.2, 0.6])
root[1] = root[0]
root[1, :3] = o[1] + (root[0, :3] - o[0]) * torch.tensor([1.0, -1.0, 1.0])
root[1, 3:7] = q * torch.tensor([1.0, -1.0, 1.0, -1.0])              # reflect: negate x, z of the axis
root[1, 7:10] = root[0, 7:10] * torch.tensor([1.0, -1.0, 1.0])
root[1, 10:13] = root[0, 10:13] * torch.tensor([-1.0, 1.0, -1.0])
robot.write_root_state_to_sim(root)
jp = robot.data.default_joint_pos.clone() + 0.1 * torch.randn(1, 16)
jv = 0.5 * torch.randn(2, 16)
idx = torch.tensor(_JOINT_SWAP); sgn = torch.tensor(_JOINT_SIGN, dtype=torch.float)
d = robot.data.default_joint_pos[0]
jp[1] = d + ((jp[0] - d)[idx] * sgn); jv[1] = jv[0][idx] * sgn
robot.write_joint_state_to_sim(jp, jv)
from xterra_loco.mjlab.tasks.velocity.mdp import payload as xp
env.sim.forward()
xp.reset_payload_on_robot(env, torch.arange(2))
env.sim.forward()
twist = env.command_manager.get_term("twist"); twist.time_left[:] = 100.0
# Plain lane for both envs: a standing env zeroes its command every step.
for lane in ("is_standing_env", "is_dash_env", "is_atcap_env", "is_probe_env", "is_lowspeed_env", "is_forward_env"):
    getattr(twist, lane)[:] = False
twist.vel_command_b[0] = torch.tensor([1.5, 0.3, 0.4]); twist.vel_command_b[1] = twist.vel_command_b[0] * torch.tensor([1.0, -1.0, -1.0])
pose = env.command_manager.get_term("base_pose"); pose.time_left[:] = 100.0
pose.pose_command_b[0] = torch.tensor([0.0, 0.05, 0.08]); pose.pose_command_b[1] = pose.pose_command_b[0] * torch.tensor([1.0, 1.0, -1.0])
a0 = 0.3 * torch.randn(16)
obs, *_ = env.step(torch.stack([a0, mirror_actions(a0)]))
failed = []
for g in ("actor", "critic"):
    err = (mirror_group(env, g, obs[g][0]) - obs[g][1]).abs()
    om = env.observation_manager; off = 0
    hist = cfg.observations[g].history_length or 1
    for name, dims in zip(om.active_terms[g], om.group_obs_term_dim[g]):
        block = err[off:off + dims[0]]; off += dims[0]
        if g == "actor":
            block = block[-dims[0] // hist:]          # newest frame only
        # base_lin_vel: the IMU sits 9 mm off the centre line.
        tol = 0.03 if name == "base_lin_vel" else 2e-3
        status = "ok" if float(block.max()) <= tol else "FAIL"
        print(f"{status:4s} {g:6s} {name:22s} max err {float(block.max()):.2e}")
        if status == "FAIL":
            failed.append(f"{g}/{name}")
env.close()
assert not failed, failed
print("MIRROR PHYSICS CHECK PASSED")
