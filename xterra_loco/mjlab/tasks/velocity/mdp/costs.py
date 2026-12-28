"""Constraint costs for N-P3O (``xterra_loco/mjlab/rl/np3o.py``).

Each function returns, per env and step, the share of the selected joints that break
one limit: 0 when none do, 1/n per violating joint (the "probability" cost of the
KAIST constraints paper; N-P3O's Table IV finds it about as strict as an indicator).
They run as metrics terms named ``cost_<name>``: computed after the rewards and before
the reset, logged as ``Episode_Metrics/cost_<name>``, and read by NP3O as its costs.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.actuator.dc_actuator import DcMotorActuator, DcMotorActuatorCfg, dc_motor_clip
from mjlab.actuator.pd_actuator import pd_torque
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .rewards import motor_load


def joint_pos_violation(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Joints outside their soft position limits (the limits ``joint_pos_limits`` charges)."""
    robot = env.scene[asset_cfg.name]
    q = robot.data.joint_pos[:, asset_cfg.joint_ids]
    lim = robot.data.soft_joint_pos_limits[:, asset_cfg.joint_ids]
    return ((q < lim[..., 0]) | (q > lim[..., 1])).float().mean(dim=1)


def joint_vel_violation(env, asset_cfg: SceneEntityCfg, ratio: float = 0.95) -> torch.Tensor:
    """Joints turning faster than ``ratio`` of their motor's no-load speed."""
    robot = env.scene[asset_cfg.name]
    _, _, no_load = motor_load(robot, asset_cfg.joint_ids)
    return (robot.data.joint_vel[:, asset_cfg.joint_ids].abs() > ratio * no_load).float().mean(dim=1)


@dataclass(kw_only=True)
class MeasuredDcMotorCfg(DcMotorActuatorCfg):
    def build(self, entity, target_ids, target_names):
        return MeasuredDcMotor(self, entity, target_ids, target_names)


class MeasuredDcMotor(DcMotorActuator):
    # MJLab fuses motors with matching delay settings and aliases these buffers
    # back into each group. Reading them never consumes a second delay sample.
    param_names = (*DcMotorActuator.param_names, "demand_excess", "near_limit")

    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        self.demand_excess = torch.zeros_like(self.force_limit, dtype=torch.bool)
        self.near_limit = torch.zeros_like(self.demand_excess)

    @staticmethod
    def control_law(params, cmd):
        demand = pd_torque(params["stiffness"], params["damping"], cmd)
        force = params["force_limit"]
        curve = (params["saturation_effort"], params["velocity_limit_motor"], force, cmd.vel)
        lo, hi = dc_motor_clip(-force, *curve), dc_motor_clip(force, *curve)
        applied = demand.clamp(lo, hi)
        params["demand_excess"].copy_((demand - applied).abs() > 1e-6)
        margin = 0.02 * force
        params["near_limit"].copy_((applied <= lo + margin) | (applied >= hi - margin))
        return applied


def _motor_fraction(env, asset_cfg, attr):
    robot = env.scene[asset_cfg.name]
    flags = torch.zeros_like(robot.data.joint_pos, dtype=torch.bool)
    for actuator in robot.actuators:
        if hasattr(actuator, attr):
            flags[:, actuator.target_ids] = getattr(actuator, attr)
    return flags[:, asset_cfg.joint_ids].float().mean(dim=1)


def torque_demand_excess(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Share of selected joint-substeps whose delayed PD demand exceeded the envelope."""
    return _motor_fraction(env, asset_cfg, "demand_excess")


def torque_near_limit(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Share within 2% of the continuous rating of either torque-speed bound."""
    return _motor_fraction(env, asset_cfg, "near_limit")
