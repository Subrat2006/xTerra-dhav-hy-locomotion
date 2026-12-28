"""The leg motor torque-speed curve measured on the bench (shared 2026-11-21), as a second motor law in training.

Each episode a share of the robots follows it (``train.py --bench_motor_fraction``). The other robots keep the
official curve of ``dhav1w_constants.py``, which the hidden simulation evaluation uses. The official constants
and deploy.yaml are not touched. The evaluator's copy of the curve is
``analysis/experiments/2026-11-25_cot_speed_probe/bench_motor.py``; ``tests/test_bench_motor.py`` keeps the two equal.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.actuator.dc_actuator import DcMotorActuator, DcMotorActuatorCfg, dc_motor_clip
from mjlab.actuator.pd_actuator import pd_torque
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import EFFORT_HIP, HIP_NO_LOAD_SPEED

# Hip and thigh, joint side: flat at FLAT_NM up to 9.9 rad/s, then q0 - q1 w - q2 w^2, zero at 24.3 rad/s.
FLAT_NM = 38.71
CURVE = (53.34, 0.9759, 0.04997)


def bench_limit(vel: torch.Tensor, gear: torch.Tensor, vlim: torch.Tensor, flim: torch.Tensor) -> torch.Tensor:
    """Largest torque size [N.m] the measured leg motor gives at joint speed ``vel``, driving or braking.

    ``gear`` is 1 for a hip or thigh and 2 for a knee (twice the torque at half the speed). The bench has no
    braking data: by the team's decision of 2026-11-29 braking uses the driving curve mirrored, so the limit
    depends only on the size of the speed. Battery sag and motor strength act as on the official curve:
    ``vlim`` and ``flim`` are the robot's current no-load speed and torque limit, read against the official values.
    """
    gear = gear.clamp_min(1.0)                       # 0 marks a robot on the official curve; the result is not used there
    volt = vlim * gear / HIP_NO_LOAD_SPEED           # battery voltage ratio
    w = vel.abs() * gear / volt
    falling = volt * (CURVE[0] - CURVE[1] * w - CURVE[2] * w * w)
    return (flim / EFFORT_HIP) * falling.clamp(min=0.0, max=FLAT_NM)     # flim / EFFORT_HIP = gear x strength


@dataclass(kw_only=True)
class BenchDcMotorCfg(DcMotorActuatorCfg):
    def build(self, entity, target_ids, target_names):
        return BenchDcMotor(self, entity, target_ids, target_names)


class BenchDcMotor(DcMotorActuator):
    """The official DC motor, and the measured curve on the robots whose ``bench_gear`` is not 0."""

    # MJLab fuses motors of one type and aliases this buffer back into each of them, so write it in place.
    param_names = (*DcMotorActuator.param_names, "bench_gear")

    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        self.bench_gear = torch.zeros_like(self.force_limit)

    @staticmethod
    def control_law(params, cmd):
        torque = pd_torque(params["stiffness"], params["damping"], cmd)
        vlim, flim, gear = params["velocity_limit_motor"], params["force_limit"], params["bench_gear"]
        official = dc_motor_clip(torque, params["saturation_effort"], vlim, flim, cmd.vel)
        cap = bench_limit(cmd.vel, gear, vlim, flim)
        return torch.where(gear > 0, torque.clamp(-cap, cap), official)


def bench_leg_motors(env, env_ids, fraction: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> None:
    """Reset event: a share ``fraction`` of the robots gets the measured curve, all 12 leg joints of a robot together."""
    ids = slice(None) if env_ids is None else env_ids
    motors = [m for m in env.scene[asset_cfg.name].actuators if hasattr(m, "bench_gear")]
    on = (torch.rand(motors[0].bench_gear[ids].shape[0], 1, device=env.device) < fraction).float()
    for motor in motors:
        motor.bench_gear[ids] = on * (motor.cfg.effort_limit / EFFORT_HIP)      # 1 hip and thigh, 2 knee
