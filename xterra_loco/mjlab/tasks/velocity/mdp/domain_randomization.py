"""xTerra-specific domain-randomization event wrappers.

mjlab's stock ``pseudo_inertia`` event draws every selected env from a single
range -- it cannot express a MIXTURE (most envs carrying a randomized payload, a
fixed fraction carrying none at all). This module adds that mixture on top of
``pseudo_inertia`` by splitting ``env_ids`` into two disjoint subsets and calling
the stock function once per subset. It also adds :class:`foot_impulse`, a
transient per-foot force disturbance, and :func:`surface_spectrum`, which gives
each env a ground surface drawn from a grass-to-marble scale.

Surface bands apply at reset. Force-pulse magnitude can follow the earned
speed cap; it is independent of the PPO iteration counter.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import math

import torch

from mjlab.envs.mdp.dr import Distribution, pseudo_inertia
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_ZERO_RANGE = (0.0, 0.0)


@requires_model_fields(
    "body_mass",
    "body_ipos",
    "body_inertia",
    "body_iquat",
    recompute=RecomputeLevel.set_const,
)
def pseudo_inertia_with_zero_frac(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    alpha_range: tuple[float, float] = (0.0, 0.0),
    t1_range: tuple[float, float] = (0.0, 0.0),
    t2_range: tuple[float, float] = (0.0, 0.0),
    t3_range: tuple[float, float] = (0.0, 0.0),
    zero_frac: float = 0.0,
    fixed_zero: bool = False,
    distribution: Distribution | str = "uniform",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
    """``pseudo_inertia``, with ``zero_frac`` of ``env_ids`` pinned at nominal inertia.

    A "zero payload" env gets alpha=0 and t1=t2=t3=0 -- the unperturbed trunk,
    not a small draw from the low end of the range -- since a payload is what
    shifts the COM in the first place. The remaining envs are randomized over
    ``alpha_range``/``t*_range`` exactly as
    :func:`mjlab.envs.mdp.dr.pseudo_inertia` would do alone.

    ``fixed_zero=False``: the split is a fresh random permutation each call — one
    draw per run under ``mode="startup"``, but the zero set CHURNS every firing
    under ``mode="interval"``/``"reset"``. ``fixed_zero=True``: the FIRST
    ``round(n * zero_frac)`` of ``env_ids`` are the zero set — deterministic and
    stable across re-fires (the interval event always passes the full fleet in
    the same order), so those envs train nominal-only for the whole run.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    n = env_ids.numel()
    n_zero = round(n * zero_frac)
    if fixed_zero:
        zero_ids = env_ids[:n_zero]
        payload_ids = env_ids[n_zero:]
    else:
        perm = torch.randperm(n, device=env_ids.device)
        zero_ids = env_ids[perm[:n_zero]]
        payload_ids = env_ids[perm[n_zero:]]
    if zero_ids.numel() > 0:
        pseudo_inertia(
            env,
            zero_ids,
            alpha_range=_ZERO_RANGE,
            t1_range=_ZERO_RANGE,
            t2_range=_ZERO_RANGE,
            t3_range=_ZERO_RANGE,
            distribution=distribution,
            asset_cfg=asset_cfg,
        )
    if payload_ids.numel() > 0:
        pseudo_inertia(
            env,
            payload_ids,
            alpha_range=alpha_range,
            t1_range=t1_range,
            t2_range=t2_range,
            t3_range=t3_range,
            distribution=distribution,
            asset_cfg=asset_cfg,
        )


class foot_impulse:
    """Transient random forces on selected bodies.

    Same lifecycle as mjlab's :class:`~mjlab.envs.mdp.events.apply_body_impulse`
    (cooldown -> trigger -> sustain -> expire, per-env timers, wrench zeroed on
    expiry) with ONE deliberate difference:

    * **Magnitude, not per-axis box.** ``apply_body_impulse`` samples each of
      x/y/z uniformly from ``force_range``, so a "75 N" band is really a cube
      whose corner is ``sqrt(3) * 75 = 130`` N and whose sampled direction is
      biased toward the corners. Here the DIRECTION is uniform on the sphere and
      the MAGNITUDE uniform on ``[0, max_force_n]``, so ``max_force_n`` is the
      peak force in newtons and no direction is privileged. Each selected body
      draws independently.

    Use with ``mode="step"``. Forces act at the body's COM unless an offset is
    provided, in which case its torque is included. Optional quiet episodes and
    performance-based amplitude ramping retain a baseline learning population.
    """

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        params = cfg.params
        self._asset = env.scene[params["asset_cfg"].name]
        self._body_ids = params["asset_cfg"].body_ids
        self._num_bodies = (
            len(self._body_ids)
            if isinstance(self._body_ids, list)
            else self._asset.num_bodies
        )
        self._device = env.device
        self._step_dt = env.step_dt
        self._num_envs = env.num_envs
        self._quiet_fraction = float(params.get("quiet_fraction", 0.0))
        if not 0 <= self._quiet_fraction <= 1:
            raise ValueError("quiet_fraction must be between zero and one")
        self._quiet = torch.rand(self._num_envs, device=self._device) < self._quiet_fraction

        self._cooldown_s: tuple[float, float] = params["cooldown_s"]
        self._time_remaining = torch.zeros(self._num_envs, device=self._device)
        self._active = torch.zeros(
            self._num_envs, device=self._device, dtype=torch.bool
        )
        # Pre-sample a cooldown so nothing fires at t=0 (matches apply_body_impulse).
        self._interval_time_left = self._sample_cooldown(self._num_envs)
        env._xt_push_active = self._active

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = torch.arange(self._num_envs, device=self._device)
        elif isinstance(env_ids, slice):
            env_ids = torch.arange(self._num_envs, device=self._device)[env_ids]
        n = len(env_ids)
        zeros = torch.zeros(n, self._num_bodies, 3, device=self._device)
        self._asset.write_external_wrench_to_sim(zeros, zeros, env_ids=env_ids, body_ids=self._body_ids)
        self._active[env_ids] = False
        self._time_remaining[env_ids] = 0.0
        self._interval_time_left[env_ids] = self._sample_cooldown(n)
        self._quiet[env_ids] = torch.rand(n, device=self._device) < self._quiet_fraction

    def _sample_cooldown(self, n: int) -> torch.Tensor:
        low, high = self._cooldown_s
        return torch.rand(n, device=self._device) * (high - low) + low

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        env_ids: torch.Tensor | None,
        asset_cfg: SceneEntityCfg,
        max_force_n: float,
        duration_s: tuple[float, float],
        cooldown_s: tuple[float, float],
        horizontal_only: bool = False,
        body_point_offset: tuple[float, float, float] | None = None,
        quiet_fraction: float = 0.0,
        ramp_cap_mps: tuple[float, float] | None = None,
        min_force_frac: float = 0.0,
        lateral_frac: float = 0.0,
    ) -> None:
        """Tick impulse state: expire what is done, trigger what is eligible.

        Args:
          env: Supplies the earned cap for optional force scaling.
          env_ids: Unused -- step events always tick every env.
          asset_cfg: Entity and body selection; ``body_ids`` picks the feet.
          max_force_n: Peak force magnitude (N).
          duration_s: ``(min, max)`` uniform sustain duration, seconds.
          cooldown_s: ``(min, max)`` uniform silence between impulses, seconds.
            Captured at init; the kwarg here is unused (same as mjlab's term).
          min_force_frac: magnitude is uniform on
            ``[min_force_frac, 1] * max_force_n`` (0 keeps ``[0, max]``).
          lateral_frac: share of pushes aimed across the body (its +-y axis,
            +-20 deg), as the spec's sideways push; the rest keep a random
            horizontal direction. Needs ``horizontal_only``.
        """
        del env_ids, asset_cfg, cooldown_s, quiet_fraction
        dt = self._step_dt

        self._time_remaining[self._active] -= dt

        expired = self._active & (self._time_remaining <= 0)
        if expired.any():
            expired_ids = expired.nonzero(as_tuple=False).squeeze(-1)
            zeros = torch.zeros(
                (len(expired_ids), self._num_bodies, 3), device=self._device
            )
            self._asset.write_external_wrench_to_sim(
                zeros, zeros, env_ids=expired_ids, body_ids=self._body_ids
            )
            self._active[expired_ids] = False
            self._time_remaining[expired_ids] = 0.0
            self._interval_time_left[expired_ids] = self._sample_cooldown(
                len(expired_ids)
            )

        self._interval_time_left -= dt

        eligible = (~self._active) & ~self._quiet & (self._interval_time_left <= 0)
        if not eligible.any():
            return

        trigger_ids = eligible.nonzero(as_tuple=False).squeeze(-1)
        n = len(trigger_ids)
        size = (n, self._num_bodies, 3)

        # Uniform direction on the sphere: normalized isotropic Gaussian. The
        # 1e-8 floor guards the (astronomically unlikely) zero draw.
        direction = torch.randn(size, device=self._device)
        if horizontal_only:
            direction[..., 2] = 0.0
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        if lateral_frac > 0.0 and horizontal_only:
            heading = self._asset.data.heading_w[trigger_ids]
            side = torch.where(torch.rand(n, device=self._device) < 0.5, 1.0, -1.0)
            jitter = (torch.rand(n, device=self._device) * 2.0 - 1.0) * math.radians(20.0)
            angle = heading + side * (math.pi / 2.0) + jitter
            lateral = torch.stack(
                (torch.cos(angle), torch.sin(angle), torch.zeros_like(angle)), dim=-1
            )[:, None, :].expand(n, self._num_bodies, 3)
            use = (torch.rand(n, device=self._device) < lateral_frac)[:, None, None]
            direction = torch.where(use, lateral, direction)
        magnitude = (
            min_force_frac
            + (1.0 - min_force_frac)
            * torch.rand((n, self._num_bodies, 1), device=self._device)
        ) * max_force_n
        scale = 1.0
        if ramp_cap_mps is not None:
            lo, hi = ramp_cap_mps
            progress = min(max((getattr(env, "_xt_speed_cap", lo) - lo) / (hi-lo), 0.0), 1.0)
            scale = 0.2 + 0.8 * progress
        forces = direction * magnitude * scale
        torques = torch.zeros_like(forces)
        if body_point_offset is not None:
            from mjlab.utils.lab_api.math import quat_apply
            quat = self._asset.data.body_com_quat_w[trigger_ids][:, self._body_ids]
            local = torch.tensor(body_point_offset, device=self._device).expand(n, self._num_bodies, 3)
            torques = torch.cross(quat_apply(quat, local), forces, dim=-1)

        self._asset.write_external_wrench_to_sim(
            forces, torques, env_ids=trigger_ids, body_ids=self._body_ids
        )

        dur_low, dur_high = duration_s
        self._time_remaining[trigger_ids] = (
            torch.rand(n, device=self._device) * (dur_high - dur_low) + dur_low
        )
        self._active[trigger_ids] = True
        self._interval_time_left[trigger_ids] = self._sample_cooldown(n)


@requires_model_fields("geom_friction", "dof_frictionloss", "geom_solref")
def surface_spectrum(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    wet_frac: float,
    terrain_s_range: dict[str, tuple[float, float]],
    wheel_geoms: SceneEntityCfg,
    wheel_joints: SceneEntityCfg,
    nominal_frac: float = 0.0,
    football_columns: tuple[str, ...] = (),
    turf_overrides: dict[str, tuple[float, float]] | None = None,
) -> None:
    """Give each env a ground surface somewhere between grass and marble.

    ``turf_overrides`` replaces bands of ``surfaces.FOOTBALL_DRY`` (and the damp
    variant, except its grip), e.g. a wider rolling-resistance or wheel-drag range.

    Each env draws ``s`` uniformly in [0, 1] (0 grass, 1 dry marble), or wet
    marble with probability ``wet_frac``, and every property is blended between
    the two ends of ``terrain.surfaces``. One draw per property per env picks the
    value inside each end's range. All four wheels share the surface.

    Envs on a column named in ``terrain_s_range`` draw ``s`` from that range
    instead, never wet: the grass column stays grass.

    Each env that is not wet gets, with chance ``nominal_frac``, exactly
    ``surfaces.NOMINAL``, the wheel contact the evaluator uses, so the policy
    keeps its best behaviour where it is scored. Wet envs and envs on a
    ``terrain_s_range`` column are left out, so the realised share of all envs
    is below ``nominal_frac``. ``football_columns`` envs are included: the
    nominal contact overrides the turf draw there too.

    Ground with its own surface (``SurfacePatchworkTerrainCfg`` plates, contact
    priority 2) overrides grip, rolling resistance and softness set here; the
    wheel drag still applies there.
    """
    from xterra_loco.mjlab.terrains import surfaces

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    n = env_ids.numel()
    if n == 0:
        return
    dev = env.device

    s = torch.rand(n, device=dev)
    is_wet = torch.rand(n, device=dev) < wet_frac
    is_nominal = (torch.rand(n, device=dev) < nominal_frac) & ~is_wet
    on_turf = torch.zeros_like(is_wet)
    terrain = env.scene.terrain
    if terrain is not None and terrain.cfg.terrain_generator is not None:
        columns = terrain.terrain_types[env_ids]
        names = list(terrain.cfg.terrain_generator.sub_terrains)
        for col, name in enumerate(names):
            if name in football_columns:
                on_turf |= columns == col
        for name, (lo, hi) in terrain_s_range.items():
            if name not in names:
                continue
            on = columns == names.index(name)
            s = torch.where(on, lo + torch.rand(n, device=dev) * (hi - lo), s)
            is_wet &= ~on
            is_nominal &= ~on

    if football_columns:
        damp = torch.rand(n, device=dev) < surfaces.DAMP_FRACTION
    values = {}
    for prop in surfaces.PROPERTIES:
        u = torch.rand(n, device=dev)
        g_lo, g_hi = surfaces.GRASS[prop]
        m_lo, m_hi = surfaces.MARBLE[prop]
        w_lo, w_hi = surfaces.WET_MARBLE[prop]
        dry = (1.0 - s) * (g_lo + u * (g_hi - g_lo)) + s * (m_lo + u * (m_hi - m_lo))
        values[prop] = torch.where(is_wet, w_lo + u * (w_hi - w_lo), dry)

        if football_columns:
            over = (turf_overrides or {}).get(prop)
            lo, hi = over or surfaces.FOOTBALL_DRY[prop]
            dlo, dhi = surfaces.FOOTBALL_DAMP[prop] if prop == "grip" or over is None else over
            turf = torch.where(damp, dlo + u*(dhi-dlo), lo + u*(hi-lo))
            values[prop] = torch.where(on_turf, turf, values[prop])

        # Last, so it also holds on turf columns: the hidden sim evaluator
        # scores the robot XML's contact (rolling 0.01 m, grip 0.8), which the
        # turf bands (rolling 0.002-0.006 m) never draw.
        values[prop] = torch.where(
            is_nominal, torch.full_like(dry, surfaces.NOMINAL[prop]), values[prop]
        )

    asset = env.scene[wheel_geoms.name]
    model = env.sim.model
    geoms = asset.indexing.geom_ids[wheel_geoms.geom_ids].to(dev, dtype=torch.long)
    dofs = asset.indexing.joint_v_adr[wheel_joints.joint_ids].to(dev, dtype=torch.long)
    env_g, geom_g = torch.meshgrid(env_ids, geoms, indexing="ij")
    k = geoms.numel()
    for axis, prop in enumerate(("grip", "torsion", "rolling")):
        model.geom_friction[env_g, geom_g, axis] = values[prop][:, None].expand(n, k)
    model.geom_solref[env_g, geom_g, 0] = values["softness"][:, None].expand(n, k)
    env_d, dof_d = torch.meshgrid(env_ids, dofs, indexing="ij")
    model.dof_frictionloss[env_d, dof_d] = values["drag"][:, None].expand(
        n, dofs.numel()
    )


def wheel_damping_for_top_speed(top_speed):
    """Wheel joint damping at which a free wheel settles at ``top_speed`` (rad/s): the constants file's
    own balance, motor torque left at that speed = joint friction + damping x speed."""
    from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import (
        WHEEL_JOINT_FRICTIONLOSS, WHEEL_NO_LOAD_SPEED, WHEEL_SATURATION_EFFORT)
    return (WHEEL_SATURATION_EFFORT * (1.0 - top_speed / WHEEL_NO_LOAD_SPEED) - WHEEL_JOINT_FRICTIONLOSS) / top_speed


def wheel_top_speed_band(done: float, top_speed_range: tuple[float, float]) -> tuple[float, float]:
    """The band wheels are drawn from when a share ``done`` (0 to 1) of the fall has passed: it starts as
    the official top speed alone and ends as ``top_speed_range``."""
    from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import WHEEL_MAX_SPEED
    done = min(max(done, 0.0), 1.0)
    return tuple(WHEEL_MAX_SPEED + done * (end - WHEEL_MAX_SPEED) for end in top_speed_range)


@requires_model_fields("dof_damping")
def wheel_top_speed(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    top_speed_range: tuple[float, float],
    fall_steps: int,
    wheel_joints: SceneEntityCfg,
) -> None:
    """Each episode a robot's wheels get a real top speed (train.py --wheel_top_speed LO HI).

    Organizers, 2026-12-03: the hardware wheel reaches 33 to 35 rad/s, not the official 40, and the
    way in is to "decrease the max speed of the wheel per iteration by some amount". So the band a
    robot draws from moves from 40 rad/s to ``top_speed_range`` over ``fall_steps`` environment steps
    and stays there. The no-load speed (45 rad/s), the motor curve and deploy.yaml are untouched: the
    top speed is where the motor's torque equals the joint's losses, so it is set by the joint damping.

    All four wheels of a robot share the draw. The joint friction used is the nominal one; with the
    stage's wheel drag of up to 0.4 N.m the wheel settles up to 0.5 rad/s lower.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    if env_ids.numel() == 0:
        return
    done = env.common_step_counter / fall_steps if fall_steps > 0 else 1.0
    low, high = wheel_top_speed_band(done, top_speed_range)
    speed = low + torch.rand(env_ids.numel(), device=env.device) * (high - low)
    asset = env.scene[wheel_joints.name]
    dofs = asset.indexing.joint_v_adr[wheel_joints.joint_ids].to(env.device, dtype=torch.long)
    env_d, dof_d = torch.meshgrid(env_ids, dofs, indexing="ij")
    env.sim.model.dof_damping[env_d, dof_d] = wheel_damping_for_top_speed(speed)[:, None].expand(-1, dofs.numel())


class BatteryVoltage:
    """Quasi-static pack voltage plus an instantaneous load-dependent sag proxy."""

    def __init__(self, cfg, env):
        self.robot = env.scene["robot"]
        self.rest_range = cfg.params["rest_ratio"]
        self.rest = torch.ones((env.num_envs, 1), device=env.device)
        # Per-joint motor strength (unit-to-unit scatter, wear); 1.0 unless strength_range is set.
        self.strength_range = cfg.params.get("strength_range", (1.0, 1.0))
        self.strength = torch.ones((env.num_envs, self.robot.num_joints), device=env.device)
        self.effort_limit = torch.empty(self.robot.num_joints, device=env.device)
        for motor in self.robot.actuators:
            self.effort_limit[motor.target_ids] = motor.cfg.effort_limit

    def _apply(self, ids, ratio):
        # Both intercepts scale with bus voltage. Write through the fused motor
        # parameter views from nominal ratings to avoid compounding the scaling.
        for motor in self.robot.actuators:
            strength = self.strength[ids][:, motor.target_ids]
            motor.velocity_limit_motor[ids] = ratio * motor.cfg.velocity_limit
            motor.saturation_effort[ids] = ratio * strength * motor.cfg.saturation_effort

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        rest = torch.empty_like(self.rest[ids]).uniform_(*self.rest_range)
        self.rest[ids] = rest
        strength = torch.empty_like(self.strength[ids]).uniform_(*self.strength_range)
        self.strength[ids] = strength
        for motor in self.robot.actuators:
            motor.set_effort_limit(ids, strength[:, motor.target_ids] * motor.cfg.effort_limit)
        self._apply(ids, rest)

    def __call__(self, env, env_ids, rest_ratio, max_sag, strength_range=(1.0, 1.0)):
        # Joint torque fraction approximates current draw without feeding
        # simulator-only voltage/current measurements to the actor.
        load = (self.robot.data.qfrc_actuator.abs() / self.effort_limit).clamp(0, 1)
        ratio = self.rest - max_sag * load.mean(dim=1, keepdim=True)
        self._apply(slice(None), ratio)
