"""A physical payload strapped to the robot's back.

The load is its own simulated body, joined to the trunk by a soft weld, so it lags,
bounces and pulls on the robot like a strapped load. The policy gets no signal about
it: it has to feel the load through the IMU and the joints, as it will on hardware.

Mass, centre of mass and strap stiffness are drawn per episode. The load does not
touch anything, because hitting the ground already ends the episode. Its geom group
keeps it out of the terrain height rays.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.entity import EntityCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

PAYLOAD_ENTITY = "payload"
_MOUNT_EQUALITY = "payload_mount"
_HALF_SIZE = (0.15, 0.10, 0.075)
_RGBA = (0.90, 0.45, 0.10, 1.0)
_TRUNK_HALF_HEIGHT = 0.057
MOUNT_POS = (0.0, 0.0, _TRUNK_HALF_HEIGHT + _HALF_SIZE[2])
"""Payload body origin in the trunk frame: resting on top of the trunk."""


def _nominal_robot_com_b(env, robot, env_ids):
    """Nominal-stance system COM, including this reset's trunk mass/COM changes.

    One host-side kinematics pass caches body transforms; no stale post-fall
    world positions are used during reset and no per-environment CPU loop runs.
    """
    cache = getattr(env, "_xt_payload_nominal_kinematics", None)
    if cache is None:
        model = env.sim.mj_model
        data = mujoco.MjData(model)
        qids = robot.indexing.joint_q_adr.cpu().numpy()
        free = robot.indexing.free_joint_q_adr.cpu().numpy()
        data.qpos[qids] = robot.data.default_joint_pos[0].cpu().numpy()
        data.qpos[free[:3]] = 0.0
        data.qpos[free[3:]] = (1, 0, 0, 0)
        mujoco.mj_kinematics(model, data)
        ids = robot.indexing.body_ids.cpu().numpy()
        root = robot.indexing.root_body_id
        rotation = data.xmat[root].reshape(3, 3)
        positions = (data.xipos[ids] - data.xpos[root]) @ rotation
        rotations = rotation.T[None] @ data.xmat[ids].reshape(-1, 3, 3)
        cache = tuple(torch.as_tensor(v.copy(), dtype=torch.float32, device=env.device)
                      for v in (positions, rotations, model.body_ipos[ids]))
        env._xt_payload_nominal_kinematics = cache
    positions, rotations, default_ipos = cache
    ids = robot.indexing.body_ids
    mass = env.sim.model.body_mass[env_ids[:, None], ids]
    ipos_delta = env.sim.model.body_ipos[env_ids[:, None], ids] - default_ipos
    shifted = positions + torch.einsum("fij,bfj->bfi", rotations, ipos_delta)
    return (mass[..., None] * shifted).sum(dim=1) / mass.sum(dim=1, keepdim=True)


def _payload_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="load", mass=10.0, inertia=[0.1, 0.1, 0.1])
    body.add_freejoint()
    body.add_geom(
        name="load_visual",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=_HALF_SIZE,
        rgba=_RGBA,
        contype=0,
        conaffinity=0,
        group=1,
        mass=0.0,
    )
    return spec


def payload_entity_cfg() -> EntityCfg:
    return EntityCfg(
        spec_fn=_payload_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.6)),
    )


def add_payload_mount(spec: mujoco.MjSpec) -> None:
    """Scene ``spec_fn``: weld the load to the trunk once both are in the scene."""
    weld = spec.add_equality(
        name=_MOUNT_EQUALITY,
        type=mujoco.mjtEq.mjEQ_WELD,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        name1="robot/base",
        name2="payload/load",
    )
    # anchor (3), pose of body2 relative to body1 (7), torque scale (1).
    weld.data[:11] = [0.0, 0.0, 0.0, *MOUNT_POS, 1.0, 0.0, 0.0, 0.0, 1.0]


@requires_model_fields(
    "body_mass",
    "body_ipos",
    "body_inertia",
    "eq_solref",
    recompute=RecomputeLevel.set_const,
)
def randomize_payload(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    mass_kg: tuple[float, float],
    empty_frac: float,
    empty_mass_kg: float,
    com_shift_xy_m: tuple[float, float],
    com_shift_z_m: tuple[float, float],
    max_offset_m: tuple[float, float, float],
    strap_timeconst_s: tuple[float, float],
    strap_dampratio: float,
    shift_ramp_cap_mps: tuple[float, float],
    shift_ramp_start: float,
) -> None:
    """Draw each env's load.

    ``com_shift_*`` is how far the load moves the COM of the whole robot, as the task
    specifies it, evaluated at the nominal stance. The offset compensates both
    the mount height and the robot's own COM, and is limited to ``max_offset_m``.
    Achieved-minus-requested shift is logged so clipping remains visible.
    Envs drawn as empty carry a token mass.

    The full shift tips over nearly half of the idle robots within 3 s, so it is
    earned. It starts at ``shift_ramp_start`` of its size and reaches all of it as
    the speed cap crosses ``shift_ramp_cap_mps``. The cap only rises while the fleet
    survives and falls when it does not, so this follows the fleet both ways.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    device = env.device
    uniform = lambda band: torch.empty(n, device=device).uniform_(*band)  # noqa: E731

    robot = env.scene["robot"]
    entity = env.scene[PAYLOAD_ENTITY]
    body_id = entity.indexing.body_ids[0]
    model = env.sim.model

    empty = torch.rand(n, device=device) < empty_frac
    mass = torch.where(empty, torch.full((n,), empty_mass_kg, device=device), uniform(mass_kg))
    robot_mass = model.body_mass[env_ids[:, None], robot.indexing.body_ids].sum(dim=1)
    lever = (robot_mass + mass) / mass

    shift = torch.stack(
        (uniform(com_shift_xy_m), uniform(com_shift_xy_m), uniform(com_shift_z_m)), dim=1
    )
    low, high = shift_ramp_cap_mps
    progress = (getattr(env, "_xt_speed_cap", low) - low) / (high - low)
    shift *= shift_ramp_start + (1.0 - shift_ramp_start) * min(max(progress, 0.0), 1.0)
    limit = torch.tensor(max_offset_m, device=device)
    robot_com = _nominal_robot_com_b(env, robot, env_ids)
    mount = torch.tensor(MOUNT_POS, device=device)
    offset = (robot_com + shift * lever[:, None] - mount).clamp(-limit, limit)
    offset[empty] = 0.0
    achieved = (mount + offset - robot_com) / lever[:, None]
    if not hasattr(env, "_xt_payload_shift_error"):
        env._xt_payload_shift_error = torch.zeros(env.num_envs, device=device)
    env._xt_payload_shift_error[env_ids] = (achieved - shift).norm(dim=1)

    sx, sy, sz = (2.0 * h for h in _HALF_SIZE)
    inertia = (mass / 12.0)[:, None] * torch.tensor(
        (sy**2 + sz**2, sx**2 + sz**2, sx**2 + sy**2), device=device
    )
    model.body_mass[env_ids, body_id] = mass
    model.body_ipos[env_ids, body_id] = offset
    model.body_inertia[env_ids, body_id] = inertia

    eq_id = mujoco.mj_name2id(env.sim.mj_model, mujoco.mjtObj.mjOBJ_EQUALITY, _MOUNT_EQUALITY)
    model.eq_solref[env_ids, eq_id, 0] = uniform(strap_timeconst_s)
    model.eq_solref[env_ids, eq_id, 1] = strap_dampratio


def reset_payload_on_robot(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None) -> None:
    """Put the load back on the trunk. Must run after the robot's own reset."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    robot = env.scene["robot"]
    qpos = env.sim.data.qpos[env_ids][:, robot.indexing.free_joint_q_adr]
    qvel = env.sim.data.qvel[env_ids][:, robot.indexing.free_joint_v_adr]
    pos, quat = qpos[:, :3], qpos[:, 3:7]
    mount = torch.tensor(MOUNT_POS, device=env.device).expand(len(env_ids), 3)
    lever = quat_apply(quat, mount)
    omega = quat_apply(quat, qvel[:, 3:])
    state = torch.cat(
        (pos + lever, quat, qvel[:, :3] + torch.cross(omega, lever, dim=1), omega),
        dim=1,
    )
    env.scene[PAYLOAD_ENTITY].write_root_state_to_sim(state, env_ids=env_ids)


def payload_shake(env: "ManagerBasedRlEnv", max_speed: float = 2.0) -> torch.Tensor:
    """Squared speed of the load relative to its mount; use a negative weight."""
    robot = env.scene["robot"].data
    load = env.scene[PAYLOAD_ENTITY].data
    lever = load.root_link_pos_w - robot.root_link_pos_w
    mount_vel = robot.root_link_lin_vel_w + torch.cross(
        robot.root_link_ang_vel_w, lever, dim=1
    )
    speed = torch.norm(load.root_link_lin_vel_w - mount_vel, dim=1).clamp(max=max_speed)
    return torch.square(speed)
