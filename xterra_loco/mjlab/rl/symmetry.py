# Left-right mirror of DHAV-1W observations and actions, for rsl-rl symmetry augmentation.
"""Mirror augmentation for PPO (Mittal et al., ICRA 2024).

rsl-rl appends a mirrored copy of every mini-batch, so each update also learns
from the robot's mirror image: left/right turns and sideways motion are learned
from both sides at once. Inference is unchanged.

The mirror is a reflection of the whole world about a vertical x-z plane:

* body- or world-frame vectors (velocity, gravity, contact force): negate y;
* angular velocity (a pseudo-vector): negate x and z;
* twist command (vx, vy, wz): negate vy and wz; pose command: negate roll;
* 16-joint blocks (joint pos/vel, actions; FL, FR, RL, RR x hip, thigh, calf,
  wheel): swap left and right legs and negate the hips, whose axis is x;
* per-wheel blocks: swap FL<->FR and RL<->RR;
* ray patterns (height scan, wheel terrain patches): reindex each ray to the
  ray at the mirrored (x, -y) offset, read from the sensor's own pattern.

Index maps are built once from the live environment's observation layout.
Terms are mirrored by name; an unknown term raises instead of being guessed.
Actor history is term-major: each term holds its frames back to back.
"""

from __future__ import annotations

import torch

_JOINT_SWAP = [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11]
_JOINT_SIGN = [-1, 1, 1, 1] * 4
_WHEEL_SWAP = [1, 0, 3, 2]

# term name -> (permutation, sign) of ONE frame, or a callable building it.
_FIXED = {
    "command": ([0, 1, 2], [1, -1, -1]),
    "pose_commands": ([0, 1, 2], [1, 1, -1]),
    "base_ang_vel": ([0, 1, 2], [-1, 1, -1]),
    "projected_gravity": ([0, 1, 2], [1, -1, 1]),
    "base_lin_vel": ([0, 1, 2], [1, -1, 1]),
    "joint_pos": (_JOINT_SWAP, _JOINT_SIGN),
    "joint_vel": (_JOINT_SWAP, _JOINT_SIGN),
    "actions": (_JOINT_SWAP, _JOINT_SIGN),
    "foot_air_time": (_WHEEL_SWAP, [1] * 4),
    "foot_contact": (_WHEEL_SWAP, [1] * 4),
    "foot_contact_forces": (
        [3 * w + k for w in _WHEEL_SWAP for k in range(3)],
        [1, -1, 1] * 4,
    ),
}


def _pattern_mirror(env, sensor_name: str) -> list[int]:
    """Index of the ray at (x, -y) for each ray of a sensor's pattern."""
    sensor = env.scene[sensor_name]
    offsets, _ = sensor.cfg.pattern.generate_rays(env.sim.mj_model, "cpu")
    xy = offsets[:, :2]
    mirrored = xy * torch.tensor([1.0, -1.0])
    # Exact pairwise distances (cdist's matmul path rounds ~1e-3 near zero).
    dist = (mirrored[:, None, :].double() - xy[None, :, :].double()).norm(dim=-1)
    perm = dist.argmin(dim=1)
    if float(dist.min(dim=1).values.max()) > 1e-4:
        raise ValueError(f"{sensor_name}: ray pattern is not left-right symmetric")
    return perm.tolist()


def _frame_map(env, group: str, name: str, term_cfg, frame_dim: int):
    if name in _FIXED:
        perm, sign = _FIXED[name]
    elif name == "height_scan":
        perm = _pattern_mirror(env, term_cfg.params["sensor_name"])
        sign = [1] * len(perm)
    elif name == "foot_terrain_history":
        # [history][wheel][ray] newest-first; heights are relative, so only
        # the wheel and ray order change.
        rays = _pattern_mirror(env, term_cfg.params["sensor_name"])
        p = len(rays)
        perm = [w * p + r for w in _WHEEL_SWAP for r in rays]
        sign = [1] * len(perm)
        frames = frame_dim // len(perm)
        perm = [f * len(perm) + i for f in range(frames) for i in perm]
        sign = sign * frames
    else:
        raise KeyError(f"no mirror rule for {group} observation term {name!r}")
    if len(perm) != frame_dim:
        raise ValueError(f"{group}/{name}: mirror rule covers {len(perm)} values, term has {frame_dim}")
    return perm, sign


def _group_map(env, group: str):
    manager = env.observation_manager
    cfg = env.cfg.observations[group]
    history = cfg.history_length or 1
    index, sign, offset = [], [], 0
    for name, dims in zip(manager.active_terms[group], manager.group_obs_term_dim[group]):
        total = int(dims[0])
        frame_dim = total // history if name != "foot_terrain_history" else total
        frames = total // frame_dim
        perm, sgn = _frame_map(env, group, name, cfg.terms[name], frame_dim)
        for f in range(frames):
            base = offset + f * frame_dim
            index.extend(base + i for i in perm)
            sign.extend(sgn)
        offset += total
    return torch.tensor(index, dtype=torch.long), torch.tensor(sign, dtype=torch.float32)


def _maps(env):
    unwrapped = getattr(env, "unwrapped", env)
    cache = getattr(unwrapped, "_xt_mirror_maps", None)
    if cache is None:
        cache = {g: _group_map(unwrapped, g) for g in unwrapped.observation_manager.active_terms}
        unwrapped._xt_mirror_maps = cache
    return cache


def mirror_group(env, group: str, x: torch.Tensor) -> torch.Tensor:
    index, sign = _maps(env)[group]
    return x[..., index.to(x.device)] * sign.to(x.device, x.dtype)


def mirror_actions(actions: torch.Tensor) -> torch.Tensor:
    index = torch.tensor(_JOINT_SWAP, device=actions.device)
    sign = torch.tensor(_JOINT_SIGN, device=actions.device, dtype=actions.dtype)
    return actions[..., index] * sign


def mirror_augmentation(env, obs=None, actions=None):
    """rsl-rl ``data_augmentation_func``: [original; mirrored] along the batch."""
    obs_out = None
    if obs is not None:
        mirrored = obs.clone()
        for key in obs.keys():
            mirrored[key] = mirror_group(env, key, obs[key])
        obs_out = torch.cat([obs, mirrored], dim=0)
    act_out = None
    if actions is not None:
        act_out = torch.cat([actions, mirror_actions(actions)], dim=0)
    return obs_out, act_out
