"""Base-pose (height / pitch / roll) command generator.

Extends the task command interface from the 3-D velocity command to a 6-D
``[v_x, v_y, ω_z, h, pitch, roll]`` command WITHOUT widening the velocity
command tensor: the pose triplet is a separate command term (``base_pose``)
with its own observation term, so the HIM obs contract (``command`` first,
3-dim) and the estimator's command-drop slice stay untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from xterra_loco.velocity_reference import VelocityReference, VelocityReferenceCfg

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand,
    UniformVelocityCommandCfg,
)

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class UniformBasePoseCommand(CommandTerm):
    """Uniform base-pose command ``(height, pitch, roll)``.

    * ``height`` is TERRAIN-RELATIVE (metres above the local ground) — the
      tracking reward measures it against a terrain-clearance sensor, so the
      same command semantics carry from flat to uneven terrain.
    * ``pitch``/``roll`` are gravity-referenced (rad): the commanded trunk
      attitude relative to the world horizontal. Sign convention: positive
      ``pitch`` tips the base ``+x`` axis DOWNWARD (projected-gravity x goes
      positive); positive ``roll`` tips ``+y`` downward.

    Sampling lanes per resample (in precedence order):

    1. ``rel_default_envs`` pinned to the nominal pose ``(default_height, 0, 0)``.
    2. Of the rest, ``rel_level_envs`` get zero pitch/roll (pure height cmd).
    3. The remainder sample all three uniformly from ``ranges``.
    """

    cfg: UniformBasePoseCommandCfg

    def __init__(self, cfg: UniformBasePoseCommandCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        # command[:, 0] is a DEVIATION from cfg.default_height (nominal); 0 = nominal.
        self.pose_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.metrics["error_height"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_orientation"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        return (
            f"UniformBasePoseCommand:\n"
            f"\theight range: {self.cfg.ranges.height} (default {self.cfg.default_height})\n"
            f"\tpitch range: {self.cfg.ranges.pitch}\n"
            f"\troll range: {self.cfg.ranges.roll}"
        )

    @property
    def command(self) -> torch.Tensor:
        """The commanded base pose ``[N, 3] = (height, pitch, roll)``."""
        return self.pose_command_b

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        r = torch.empty(len(env_ids), device=self.device)
        self.pose_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.height)
        self.pose_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.pitch)
        self.pose_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.roll)
        # Lane 2: zero pitch/roll (pure height commands).
        level = torch.empty(len(env_ids), device=self.device).uniform_(0.0, 1.0) <= self.cfg.rel_level_envs
        self.pose_command_b[env_ids[level], 1:] = 0.0
        # Lane 1: pinned nominal pose.
        nominal = torch.empty(len(env_ids), device=self.device).uniform_(0.0, 1.0) <= self.cfg.rel_default_envs
        nominal_ids = env_ids[nominal]
        self.pose_command_b[nominal_ids, 0] = 0.0  # 0 deviation = nominal height
        self.pose_command_b[nominal_ids, 1:] = 0.0

    def _update_command(self) -> None:
        pass

    def _update_metrics(self) -> None:
        # Terrain-relative height from the base clearance sensor; world z is
        # the flat-ground-exact fallback.
        base_z = self.robot.data.root_link_pos_w[:, 2]
        if self.cfg.height_sensor_name is not None:
            sensor = self._env.scene[self.cfg.height_sensor_name]
            height = sensor.data.heights.mean(dim=1)
        else:
            height = base_z
        # command[:, 0] is a deviation; target height = nominal + deviation.
        target_h = self.cfg.default_height + self.pose_command_b[:, 0]
        self.metrics["error_height"] = torch.abs(height - target_h)
        # Projected gravity vs the commanded-attitude gravity target
        # (derivation in mdp.rewards.orientation_command).
        pitch_cmd, roll_cmd = self.pose_command_b[:, 1], self.pose_command_b[:, 2]
        g_target_x = torch.sin(pitch_cmd)
        g_target_y = -torch.sin(roll_cmd) * torch.cos(pitch_cmd)
        g = self.robot.data.projected_gravity_b
        self.metrics["error_orientation"] = torch.sqrt(
            torch.square(g[:, 0] - g_target_x) + torch.square(g[:, 1] - g_target_y)
        )


@dataclass(kw_only=True)
class UniformBasePoseCommandCfg(CommandTermCfg):
    """Config for :class:`UniformBasePoseCommand`."""

    entity_name: str = "robot"

    @dataclass
    class Ranges:
        height: tuple[float, float] = (0.20, 0.45)
        """Height command bounds [m] — a DEVIATION from ``default_height``
        (see :attr:`height_is_deviation`); 0 = the nominal stance height."""
        pitch: tuple[float, float] = (-0.3, 0.3)
        """Pitch command bounds [rad]; positive tips +x downward."""
        roll: tuple[float, float] = (-0.2, 0.2)
        """Roll command bounds [rad]; positive tips +y downward."""

    ranges: Ranges = field(default_factory=Ranges)

    default_height: float = 0.38
    """Nominal terrain-relative stance height [m] the height command deviates
    from. NOT itself a command value — the nominal command is 0."""

    rel_default_envs: float = 0.3
    """Fraction of envs pinned to the nominal pose each resample."""

    rel_level_envs: float = 0.5
    """Fraction of non-pinned envs with zero pitch/roll (pure height cmd)."""

    height_sensor_name: str | None = None
    """``TerrainHeightSensor`` used for the measured-height metric (terrain-
    relative). None falls back to world z — exact on flat ground."""

    def build(self, env: ManagerBasedRlEnv) -> UniformBasePoseCommand:
        return UniformBasePoseCommand(self, env)


class XTerraVelocityCommand(UniformVelocityCommand):
    """mjlab's velocity command with the xTerra command lanes and metrics.

    Adds the at-cap, dash, sprint, omni, low-speed and probe lanes, a jerk-limited
    reference for rewards and the critic (``command``), and the settled at-cap
    tracking metrics the speed curriculum reads before each episode reset.
    """

    def __init__(self, cfg: "XTerraVelocityCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.reference = (VelocityReference(cfg.reference, self.num_envs, self.device)
                          if cfg.reference is not None else None)
        self._reference_dt = 0.0
        z = lambda: torch.zeros(self.num_envs, device=self.device)  # noqa: E731
        for name in ("requested_path", "tracked_path", "terrain_excursion",
                     "drop_landed", "settled_x_err2", "settled_x_cnt",
                     "invalid_contact_reads", "payload_shift_error"):
            self.metrics[name] = z()
        self.settled_age = z()
        # PROBE lane (E2): a small fraction of envs get a command ABOVE their own
        # cap on ONE axis. They train normally but never certify, so the cap is
        # not a hard ceiling on experience. Bounded by ``probe_gain``/``probe_abs``;
        # one axis per env, so probing cannot walk the box to a 3-axis corner.
        self.is_probe_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.is_lowspeed_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.is_atcap_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.is_dash_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        """Dash episodes: from rest, forward at the cap for the whole episode."""
        self.is_sprint_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        """Sprint episodes: from rest, forward ABOVE the wheels' top speed."""
        self.is_omni_env = torch.zeros_like(self.is_sprint_env)
        """Omni episodes: sideways, turning and mixed requests at low forward speed."""
        if self.reference is not None and cfg.init_velocity_prob:
            raise ValueError("velocity-reference training must reset from rest")
        if float(getattr(cfg, "rel_probe_envs", 0.0)) > 0.0 and cfg.init_velocity_prob:
            # Desync: the probe (and the per-env rescale) rewrite vel_command_b
            # after super()._resample_command seeded the root velocity in sim.
            raise ValueError(
                "XTerraVelocityCommand: rel_probe_envs and init_velocity_prob "
                "cannot both be enabled."
            )
        if cfg.rel_atcap_envs > 0.0 and cfg.init_velocity_prob:
            raise ValueError("at-cap sampling cannot initialize root velocity")

    @property
    def command(self) -> torch.Tensor:
        """The smoothed reference, used by the rewards and the critic.

        The actor reads the raw request ``vel_command_b`` instead (see
        ``mdp.observations.generated_commands``), as at deployment.
        """
        return self.reference.value if self.reference is not None else self.vel_command_b

    def compute(self, dt: float) -> None:
        self._reference_dt = float(dt)
        super().compute(dt)

    def reset(self, env_ids):
        # Dash lane, drawn per EPISODE (not per resample): the scored 100 m run
        # is rest -> top speed -> hold, so a share of episodes is exactly that.
        dash_frac = float(getattr(self.cfg, "rel_dash_envs", 0.0))
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        sprint_frac = float(getattr(self.cfg, "rel_sprint_envs", 0.0))
        # One draw per episode, split into ranges, so each lane gets exactly its
        # configured share: [0, sprint) is a sprint, [sprint, sprint + dash) a dash.
        u = torch.rand(len(env_ids), device=self.device)
        self.is_sprint_env[env_ids] = u < sprint_frac
        self.is_dash_env[env_ids] = (u >= sprint_frac) & (u < sprint_frac + dash_frac)
        start = sprint_frac + dash_frac
        self.is_omni_env[env_ids] = (u >= start) & (u < start + self.cfg.rel_omni_envs)
        if self.reference is not None:
            self.reference.reset(env_ids)
        return super().reset(env_ids)

    def _update_command(self) -> None:
        super()._update_command()
        if self.reference is not None:
            self.reference.update(self.vel_command_b, self._reference_dt)

    def _axis_caps(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The current per-axis command ceiling, broadcast to ``[num_envs]``.

        One ceiling for the whole fleet: the curriculum (``commands_vel``)
        widens ``cfg.ranges`` on a step schedule.
        """
        rng = self.cfg.ranges
        one = torch.ones(self.num_envs, device=self.device)
        return (
            one * float(rng.lin_vel_x[1]),
            one * float(rng.lin_vel_y[1]),
            one * float(rng.ang_vel_z[1]),
        )

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        if env_ids.numel() == 0:
            return
        self.settled_age[env_ids] = 0.0
        caps = self._axis_caps()
        n = env_ids.numel()

        # ---- at-cap lane ----
        # Uniform sampling on (-x_reverse_abs, +cap_x) barely reaches the forward
        # edge the promotion gate certifies: at cap 5 with reverse 2 only ~7% of
        # samples land above 0.9*cap. This lane pins a fixed share of
        # non-standing envs to +cap_x each resample. Forward x only (the reverse
        # edge is fixed at -x_reverse_abs and does not ramp); y and yaw keep
        # their sampled values. These envs DO certify (unlike probe envs): they
        # sit inside the high band. ``atcap_band_frac`` widens the lane from the
        # cap point to uniform on [(1-f)*cap_x, cap_x] so the policy cannot learn
        # a point solution with a hole just beneath it; f=0 pins the cap exactly.
        self.is_atcap_env[env_ids] = False
        cap_frac = float(getattr(self.cfg, "rel_atcap_envs", 0.0))
        if cap_frac > 0.0:
            sel = (
                torch.rand(n, device=self.device) <= cap_frac
            ) & ~self.is_standing_env[env_ids]
            ids = env_ids[sel]
            if ids.numel() > 0:
                cap_ids = caps[0][ids]
                band = float(getattr(self.cfg, "atcap_band_frac", 0.0))
                if band > 0.0:
                    u = torch.rand_like(cap_ids)
                    self.vel_command_b[ids, 0] = cap_ids * (1.0 - band * u)
                else:
                    self.vel_command_b[ids, 0] = cap_ids
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_atcap_env[ids] = True

        # ---- dash lane ----
        # Rest -> forward at the cap, no sideways or yaw, held all episode.
        # Counted as at-cap, so it certifies the cap, and every other lane
        # skips it (they all exclude at-cap envs).
        ids = env_ids[self.is_dash_env[env_ids]]
        if ids.numel() > 0:
            self.is_standing_env[ids] = False
            self.vel_command_b[ids, 0] = caps[0][ids]
            self.vel_command_b[ids, 1:] = 0.0
            self.vel_command_w[ids] = self.vel_command_b[ids]
            self.is_atcap_env[ids] = True

        # ---- sprint lane ----
        # A joystick-like run above what the wheels alone reach (about
        # 3.1-3.4 m/s), whatever the cap. The cap rises only on certified
        # tracking, so without this lane training never asks for more than
        # the wheels give and the legs are never needed. Sprint envs never
        # certify and are left out of the cap's survival statistics.
        # The request is NOT held: the first segment launches from rest into
        # sprint_range, later segments (every sprint_hold_s) mix sprinting,
        # easing off and braking, with small steering corrections, because an
        # operator never gives one constant velocity.
        ids = env_ids[self.is_sprint_env[env_ids]]
        if ids.numel() > 0:
            m = ids.numel()
            lo, hi = self.cfg.sprint_range
            ease_lo, ease_hi = self.cfg.sprint_ease_range
            p_ease, p_brake = self.cfg.sprint_ease_prob, self.cfg.sprint_brake_prob
            u = torch.rand(m, device=self.device)
            first = self.command_counter[ids] == 0
            vx = lo + torch.rand(m, device=self.device) * (hi - lo)
            ease = ~first & (u < p_ease)
            brake = ~first & (u >= p_ease) & (u < p_ease + p_brake)
            vx = torch.where(ease, ease_lo + torch.rand(m, device=self.device) * (ease_hi - ease_lo), vx)
            vx = torch.where(brake, torch.zeros_like(vx), vx)
            wz_max = float(self.cfg.sprint_steer_wz)
            wz = (2.0 * torch.rand(m, device=self.device) - 1.0) * wz_max
            wz = torch.where(first | brake, torch.zeros_like(wz), wz)
            self.is_standing_env[ids] = False
            self.vel_command_b[ids, 0] = vx
            self.vel_command_b[ids, 1] = 0.0
            self.vel_command_b[ids, 2] = wz
            self.vel_command_w[ids] = self.vel_command_b[ids]
            self.is_atcap_env[ids] = True  # keeps the other lanes off these envs
            h_lo, h_hi = self.cfg.sprint_hold_s
            self.time_left[ids] = h_lo + torch.rand(m, device=self.device) * (h_hi - h_lo)

        # ---- omni lane ----
        # Sideways, turning on the spot and mixed requests. Uniform sampling over the
        # (vx, vy, wz) box almost never asks for a pure side-step or a turn at rest, and
        # the sprint and dash lanes never do: on 2026-11-22 three checkpoints answered
        # every such request by standing still (2026-11-22_policy_defects_probe).
        # Each segment switches each axis on by chance, so pure, paired and three-axis
        # requests all occur, and a segment with every axis off is a stop.
        ids = env_ids[self.is_omni_env[env_ids]]
        if ids.numel() > 0:
            cfg, m = self.cfg, ids.numel()
            rand = lambda: torch.rand(m, device=self.device)  # noqa: E731
            span = lambda band: band[0] + rand() * (band[1] - band[0])  # noqa: E731
            flip = lambda p: 1.0 - 2.0 * (rand() < p).float()  # noqa: E731  -1 with chance p
            on_x, on_y, on_z = cfg.omni_axis_prob
            vx = span(cfg.omni_vx) * flip(cfg.omni_reverse_prob) * (rand() < on_x)
            self.is_forward_env[ids] = self.is_heading_env[ids] = self.is_world_env[ids] = False
            self.is_standing_env[ids] = False
            self.vel_command_b[ids, 0] = vx.clamp_min(float(cfg.ranges.lin_vel_x[0]))
            self.vel_command_b[ids, 1] = span(cfg.omni_vy) * flip(0.5) * (rand() < on_y)
            self.vel_command_b[ids, 2] = span(cfg.omni_wz) * flip(0.5) * (rand() < on_z)
            self.vel_command_w[ids] = self.vel_command_b[ids]
            self.is_atcap_env[ids] = True  # keeps the other lanes off these envs
            self.time_left[ids] = span(cfg.omni_hold_s)

        # ---- low-speed lane ----
        # Commands are uniform on [-cap, cap], so the slow band THINS OUT as the
        # curriculum widens: |cmd_x| < 0.5 is 50% of samples at cap 1.0, 12% at
        # cap 4.1, 5.7% at cap 7. This lane holds a fixed share of envs in the
        # slow band regardless of cap, rescaling the xy MAGNITUDE only (direction
        # preserved), so the forward-only and heading lanes keep their contracts.
        self.is_lowspeed_env[env_ids] = False
        lo_frac = float(getattr(self.cfg, "rel_lowspeed_envs", 0.0))
        if lo_frac > 0.0:
            sel = (torch.rand(n, device=self.device) <= lo_frac) & ~self.is_standing_env[
                env_ids
            ]
            sel &= ~self.is_atcap_env[env_ids]  # lanes are disjoint
            ids = env_ids[sel]
            if ids.numel() > 0:
                xy = self.vel_command_b[ids, :2]
                cur = torch.norm(xy, dim=1, keepdim=True).clamp(min=1e-3)
                lo, hi = self.cfg.lowspeed_range
                tgt = lo + torch.rand_like(cur) * (hi - lo)
                self.vel_command_b[ids, :2] = xy / cur * tgt
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_lowspeed_env[ids] = True

        # ---- probe lane ----
        self.is_probe_env[env_ids] = False
        frac = float(getattr(self.cfg, "rel_probe_envs", 0.0))
        if frac <= 0.0:
            return
        sel = torch.rand(n, device=self.device) <= frac
        sel &= ~self.is_standing_env[env_ids]
        sel &= ~self.is_lowspeed_env[env_ids]   # every lane is disjoint
        sel &= ~self.is_atcap_env[env_ids]
        axis = torch.randint(0, 3, (n,), device=self.device)
        # Forward-only envs zero y and yaw, so only an x probe survives them.
        sel &= ~(self.is_forward_env[env_ids] & (axis != 0))
        # Heading envs' yaw command is overwritten every step by the heading
        # controller, so a yaw probe there is discarded.
        sel &= ~(self.is_heading_env[env_ids] & (axis == 2))
        ids, ax = env_ids[sel], axis[sel]
        if ids.numel() == 0:
            return
        cap_sel = torch.stack([c[ids] for c in caps], dim=1).gather(
            1, ax.unsqueeze(1)
        ).squeeze(1)
        hi = torch.minimum(
            float(self.cfg.probe_gain) * cap_sel, cap_sel + float(self.cfg.probe_abs)
        )
        lo = torch.minimum(cap_sel, hi)
        mag = lo + torch.rand_like(lo) * (hi - lo)
        # keep the forward lane's positive-x contract
        neg = (torch.rand_like(mag) < 0.5) & ~(self.is_forward_env[ids] & (ax == 0))
        mag = torch.where(neg, -mag, mag)
        # Reverse x must use its own signed limit, not the larger forward cap.
        mag = torch.where((ax == 0) & neg,
                          mag.clamp_min(float(self.cfg.ranges.lin_vel_x[0])), mag)
        self.vel_command_b[ids] = self.vel_command_b[ids].scatter(
            1, ax.unsqueeze(1), mag.unsqueeze(1)
        )
        self.vel_command_w[ids] = self.vel_command_b[ids]
        self.is_probe_env[ids] = True

    def _update_metrics(self) -> None:
        dt = self._reference_dt
        payload_error = getattr(self._env, "_xt_payload_shift_error", None)
        if payload_error is not None:
            self.metrics["payload_shift_error"] += payload_error * dt
        invalid = getattr(self._env.scene["wheels_ground_contact"], "xt_invalid_force_count", None)
        if invalid is not None:
            previous = getattr(self, "_invalid_reads_seen", torch.zeros_like(invalid))
            self.metrics["invalid_contact_reads"] += (invalid - previous).clamp_min(0).float()
            self._invalid_reads_seen = invalid.clone()
        cmd = self.command
        v_xy = self.robot.data.root_link_lin_vel_b[:, :2]
        cmd_xy = cmd[:, :2]
        err = torch.norm(cmd_xy - v_xy, dim=1)
        norm_steps = self.cfg.resampling_time_range[1] / self._env.step_dt
        self.metrics["error_vel_xy"] += err / norm_steps
        self.metrics["error_vel_yaw"] += (cmd[:, 2] - self.robot.data.root_link_ang_vel_b[:, 2]).abs() / norm_steps
        magnitude = torch.norm(cmd_xy, dim=1)
        self.metrics["requested_path"] += magnitude * dt
        direction = cmd_xy / magnitude.clamp_min(1e-3)[:, None]
        self.metrics["tracked_path"] += (v_xy * direction).sum(dim=1) * dt
        terrain = self._env.scene.terrain
        if terrain is not None:
            root = self.robot.data.root_link_pos_w
            distance = torch.norm(root[:, :2] - self._env.scene.env_origins[:, :2], dim=1)
            self.metrics["terrain_excursion"] = torch.maximum(self.metrics["terrain_excursion"], distance)
            generator = terrain.cfg.terrain_generator
            if generator is not None and "drop" in generator.sub_terrains:
                drop = generator.sub_terrains["drop"]
                lo, hi = generator.difficulty_range
                d = lo + (hi - lo) * terrain.terrain_levels.float() / max(generator.num_rows - 1, 1)
                h = drop.min_drop + d * (drop.drop_height - drop.min_drop)
                force = self._env.scene["wheels_ground_contact"].data.force
                down = (force.norm(dim=-1) > 5.0).sum(dim=1) >= 2
                landed = (distance > drop.platform_size / 2) & down & (
                    root[:, 2] < self._env.scene.env_origins[:, 2]
                    + self.cfg.nominal_base_height - 0.5 * h)
                self.metrics["drop_landed"] = torch.maximum(self.metrics["drop_landed"], landed.float())
        target = self.reference.goal if self.reference is not None else self.vel_command_b
        at_target = (cmd - target).abs().amax(dim=1) < 0.02
        if self.reference is not None:
            at_target &= self.reference.acceleration.abs().amax(dim=1) < 0.05
        self.settled_age = torch.where(at_target, self.settled_age + dt, torch.zeros_like(self.settled_age))
        certifies = ~self.is_probe_env & ~self.is_sprint_env & ~self.is_omni_env
        settled = certifies & self.is_atcap_env & (target[:, 0] > 0.1) & (self.settled_age >= self.cfg.settle_time)
        x_error = cmd[:, 0] - v_xy[:, 0]
        self.metrics["settled_x_err2"] += torch.where(settled, x_error.square(), torch.zeros_like(x_error))
        self.metrics["settled_x_cnt"] += settled.float()


@dataclass(kw_only=True)
class XTerraVelocityCommandCfg(UniformVelocityCommandCfg):
    """``UniformVelocityCommandCfg`` bound to :class:`XTerraVelocityCommand`."""

    reference: VelocityReferenceCfg | None = None
    settle_time: float = 0.5
    rel_omni_envs: float = 0.0
    """Share of EPISODES that are joystick-like sideways, turning and mixed requests:
    every ``omni_hold_s`` each axis is switched on with its ``omni_axis_prob`` and drawn
    from its band; all three off is a stop. Never certifies the forward cap."""
    omni_axis_prob: tuple[float, float, float] = (0.4, 0.5, 0.5)
    """Chance that a segment asks for forward, sideways and yaw motion."""
    omni_vx: tuple[float, float] = (0.3, 2.0)
    """Forward part of a mixed request, m/s: slow enough that side-stepping is possible."""
    omni_reverse_prob: float = 0.2
    omni_vy: tuple[float, float] = (0.2, 0.5)
    """Sideways request, m/s, either side. Fixed wheel axles cannot roll sideways, so this is
    a stepping gait; about 0.4 m/s is a 0.15 m side step 2.5 times a second."""
    omni_wz: tuple[float, float] = (0.3, 1.5)
    """Yaw request, rad/s, either way."""
    omni_hold_s: tuple[float, float] = (3.0, 6.0)
    rel_sprint_envs: float = 0.0
    """Share of EPISODES that are sprints: from rest, forward in
    ``sprint_range`` (above the wheels' top speed), held, never certifying."""
    sprint_range: tuple[float, float] = (3.5, 5.5)
    """Forward request of the sprint lane's sprint segments, m/s."""
    sprint_hold_s: tuple[float, float] = (2.0, 5.0)
    """How long each sprint-lane request lasts before the next one, s."""
    sprint_ease_prob: float = 0.25
    """After the launch: chance a segment eases off to ``sprint_ease_range``."""
    sprint_ease_range: tuple[float, float] = (1.0, 3.0)
    sprint_brake_prob: float = 0.15
    """After the launch: chance a segment asks for a full stop."""
    sprint_steer_wz: float = 0.25
    """Small steering on sprint and ease segments, uniform in +/- this, rad/s."""
    rel_dash_envs: float = 0.0
    """Share of EPISODES that are a dash: from rest, forward at the current cap,
    vy = yaw = 0, held for the whole episode, as the timed 100 m run."""
    nominal_base_height: float = 0.44049
    """Base height over flat ground in the default stance, m (drop landings)."""

    rel_probe_envs: float = 0.0
    """Chance that a resampled env still free after every other lane is
    commanded ABOVE its cap on one axis; the realised share of all envs is
    smaller (about 5% at 0.15 in the field stage).

    Probe envs train but never certify the cap. 0.0 disables the lane.
    """
    probe_gain: float = 1.2
    """Multiplicative reach of a probe command over the env's own cap."""
    probe_abs: float = 0.5
    """Absolute reach (m/s or rad/s) of a probe over the cap. The tighter of
    ``probe_gain*cap`` and ``cap+probe_abs`` wins, and the axis max clips both."""

    rel_atcap_envs: float = 0.0
    """Fraction of non-standing envs pinned to the TOP of the forward envelope
    each resample — ``+cap_x``, or the top ``atcap_band_frac`` slice of it.

    x only (the reverse edge does not ramp); y and yaw keep their sampled
    values. Unlike the probe lane these envs DO certify. 0.0 disables the lane."""
    atcap_band_frac: float = 0.0
    """Width of the at-cap lane as a FRACTION of ``cap_x``, sampled uniformly on
    ``[(1 - f) * cap_x, cap_x]``. 0.0 pins every lane env to the cap exactly.

    Every lane env still certifies at every ``f``: the band floor
    ``(1-f)*cap_x`` stays inside the high band ``|cmd_x| > max(0.75*cap_x, 0.5)``
    for any ``f <= 0.25``."""

    rel_lowspeed_envs: float = 0.0
    """Chance that a resampled env still free after the standing, at-cap, dash
    and sprint lanes is held in the SLOW band regardless of cap (the band thins
    out as the envelope widens). The realised share of all envs is smaller.
    0.0 disables the lane."""
    lowspeed_range: tuple[float, float] = (0.15, 0.5)
    """Commanded ``||cmd_xy||`` range for the low-speed lane (m/s)."""

    def build(self, env: ManagerBasedRlEnv) -> XTerraVelocityCommand:
        return XTerraVelocityCommand(self, env)


def upgrade_twist_command_cfg(env_cfg) -> None:
    """Swap an inherited ``UniformVelocityCommandCfg`` twist term for the XTerra
    subclass IN PLACE, preserving every configured field. The subclass's own
    fields (the probe lane) keep their defaults. Idempotent."""
    import dataclasses as _dc

    old = env_cfg.commands["twist"]
    if isinstance(old, XTerraVelocityCommandCfg):
        return
    env_cfg.commands["twist"] = XTerraVelocityCommandCfg(
        **{f.name: getattr(old, f.name) for f in _dc.fields(old)}
    )
