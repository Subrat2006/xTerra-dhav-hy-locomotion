# Turn sudden velocity requests into smooth, bounded-acceleration targets for training rewards.
"""Stateful cubic velocity references, with bounded acceleration and jerk.

Training only. The policy observes the RAW request, exactly as the evaluator
and the robot's driver send it (a step when the stick moves). The rewards and
the critic use this reference instead, so the policy is paid for answering a
step with a gradual ramp it produces itself. Nothing here runs at deployment,
and deploy.yaml stays schema 2.

The polynomial interpolates *commanded velocity*, preserving its derivative
(commanded acceleration) when a goal changes. Bounds are certified over the
whole polynomial, including interior acceleration extrema. A sudden reversal
can briefly continue the previous motion; snapping to a goal would violate
the derivative bounds.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch


@dataclass(frozen=True)
class VelocityReferenceCfg:
    # Forward / lateral / yaw. A cubic's peak acceleration is 1.5x its mean, so
    # 2.5 m/s^2 takes 0 -> 3 m/s in about 1.8 s. That is under the ~3.9 m/s^2
    # at which braking tips a 10 kg-loaded robot (COM ~0.55 m over a ~0.22 m
    # half wheelbase) and close to the 1.2 s the submitted policy needs off the
    # line, so the timed dash from standing does not pay much for stability.
    acceleration: tuple[float, float, float] = (2.5, 1.0, 2.0)
    braking: tuple[float, float, float] = (2.5, 1.2, 2.5)
    jerk: tuple[float, float, float] = (8.0, 4.0, 8.0)
    max_lateral_acceleration: float | None = 2.0

    def __post_init__(self):
        for name in ("acceleration", "braking", "jerk"):
            band = getattr(self, name)
            if len(band) != 3 or any(not math.isfinite(x) or x <= 0 for x in band):
                raise ValueError(f"{name} must contain three finite positive limits")
        if self.max_lateral_acceleration is not None and (
            not math.isfinite(self.max_lateral_acceleration)
            or self.max_lateral_acceleration <= 0
        ):
            raise ValueError("max_lateral_acceleration must be positive or None")

    def descriptor(self) -> dict:
        values = asdict(self)
        for name in ("acceleration", "braking", "jerk"):
            values[name] = list(values[name])
        return {"version": 1, "type": "cubic_velocity", **values}


class VelocityReference:
    def __init__(self, cfg: VelocityReferenceCfg, num_envs=1, device="cpu"):
        self.cfg = cfg
        self.value = torch.zeros(num_envs, 3, device=device)
        self.acceleration = torch.zeros_like(self.value)
        self.goal = torch.zeros_like(self.value)
        self._raw_goal = torch.zeros_like(self.value)
        self._start = torch.zeros_like(self.value)
        self._start_a = torch.zeros_like(self.value)
        self._elapsed = torch.zeros_like(self.value)
        self._duration = torch.ones_like(self.value)
        self._fresh = torch.ones_like(self.value, dtype=torch.bool)
        self._a_limit = torch.tensor(cfg.acceleration, device=device)
        self._brake_limit = torch.tensor(cfg.braking, device=device)
        self._j_limit = torch.tensor(cfg.jerk, device=device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for field in (self.value, self.acceleration, self.goal, self._raw_goal,
                      self._start, self._start_a, self._elapsed):
            field[ids] = 0.0
        self._duration[ids] = 1.0
        self._fresh[ids] = True

    def update(self, request: torch.Tensor, dt: float) -> torch.Tensor:
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("reference dt must be finite and nonnegative")
        raw = request.to(self.value).clone()
        if raw.shape != self.value.shape:
            raise ValueError(f"expected command shape {self.value.shape}, got {raw.shape}")
        # Checked on CPU only (evaluation, deployment): on the training GPU the
        # check would stall every step, and the sampler's requests are finite.
        if raw.device.type == "cpu" and not bool(torch.isfinite(raw).all()):
            raise ValueError("velocity request must be finite")
        target = self.goal.clone()
        request_changed = (raw != self._raw_goal).any(dim=1) | self._fresh.any(dim=1)
        target = torch.where(request_changed[:, None], raw, target)
        # Bound nominal centripetal demand without using privileged friction.
        # The limit uses the larger of the goal and the current forward speed,
        # so braking from speed while turning is bounded too. It is re-checked
        # only when the request changes or the forward ramp finishes, never every
        # step: a goal that moved every step would restart the trajectory.
        if self.cfg.max_lateral_acceleration is not None:
            forward_done = (self._elapsed[:, 0] >= self._duration[:, 0]) & (self.value[:, 0] == self.goal[:, 0])
            recheck = request_changed | forward_done
            speed = torch.maximum(target[:, 0].abs(), self.value[:, 0].abs()).clamp_min(0.1)
            yaw_limit = self.cfg.max_lateral_acceleration / speed
            clamped = raw[:, 2].clamp(-yaw_limit, yaw_limit)
            target[:, 2] = torch.where(recheck, clamped, target[:, 2])
        self._raw_goal.copy_(raw)
        changed = (target != self.goal)
        ids = changed.any(dim=1).nonzero(as_tuple=True)[0]
        if ids.numel():
            changed_axes = changed[ids]
            delta = target[ids] - self.value[ids]
            acceleration = self.acceleration[ids]
            braking = self.value[ids] * delta < 0
            limit = torch.where(braking, self._brake_limit, self._a_limit)
            # Acceleration is continuous: a new lower mode limit cannot erase a
            # previously legal acceleration instantly. It remains below the larger
            # of this axis's configured acceleration and braking bounds.
            limit = torch.maximum(limit, acceleration.abs())
            duration = torch.maximum(1.5 * delta.abs() / limit,
                                     torch.sqrt(6.0 * delta.abs() / self._j_limit))
            duration = torch.maximum(duration, 4.0 * acceleration.abs() / self._j_limit)
            duration = duration.clamp_min(max(dt, 1e-3))
            # All operations are batched on the training device. End-point jerk is
            # sufficient because jerk is affine; acceleration also has one possible
            # interior extremum. Increasing T preserves the initial derivative.
            # Stops as soon as no duration needs to grow (usually after 1-3 rounds,
            # about 3x faster than always running 16); the result is identical.
            for _ in range(16):
                b = 3.0 * delta - 2.0 * acceleration * duration
                c = -2.0 * delta + acceleration * duration
                denom = torch.where(c.abs() > 1e-12, 3.0 * c, torch.ones_like(c))
                s = (-b / denom).clamp(0, 1)
                interior = acceleration + (2.0 * b * s + 3.0 * c * s.square()) / duration
                peak_a = torch.maximum(acceleration.abs(), interior.abs())
                peak_j = torch.maximum((2.0 * b).abs(), (2.0 * b + 6.0 * c).abs()) / duration.square()
                grow = (peak_a > limit * (1 + 1e-6)) | (peak_j > self._j_limit * (1 + 1e-6))
                grow &= changed_axes
                if not bool(grow.any()):
                    break
                duration = torch.where(grow, duration * 1.5, duration)
            self._duration[ids] = torch.where(changed_axes, duration, self._duration[ids])
        self._start = torch.where(changed, self.value, self._start)
        self._start_a = torch.where(changed, self.acceleration, self._start_a)
        self._elapsed = torch.where(changed, torch.zeros_like(self._elapsed), self._elapsed)
        self.goal.copy_(target)
        self._elapsed += torch.where(self._fresh, 0.0, dt)
        self._fresh[:] = False
        s = (self._elapsed / self._duration).clamp(0, 1)
        d = self.goal - self._start
        b = 3.0 * d - 2.0 * self._start_a * self._duration
        c = -2.0 * d + self._start_a * self._duration
        self.value = self._start + self._start_a * self._duration * s + b * s.square() + c * s.pow(3)
        self.acceleration = self._start_a + (2.0 * b * s + 3.0 * c * s.square()) / self._duration
        done = self._elapsed >= self._duration
        self.value = torch.where(done, self.goal, self.value)
        self.acceleration = torch.where(done, torch.zeros_like(self.acceleration), self.acceleration)
        return self.value


def reference_from_descriptor(descriptor: dict | None, num_envs=1, device="cpu"):
    """Legacy descriptors have no reference: preserve their original behavior."""
    block = (descriptor or {}).get("command_reference")
    if block is None:
        if (descriptor or {}).get("schema_version") == 3:
            raise ValueError("schema 3 requires command_reference metadata")
        return None
    block = dict(block)
    if block.pop("version", None) != 1 or block.pop("type", None) != "cubic_velocity":
        raise ValueError("unsupported command_reference version/type")
    return VelocityReference(VelocityReferenceCfg(**block), num_envs, device)


def command_segment_changed(env, command_name, cache_key, command):
    """Detect resampling, not every sample of a continuously moving reference."""
    manager = env.command_manager
    term = manager.get_term(command_name) if hasattr(manager, "get_term") else None
    counter = getattr(term, "command_counter", None)
    current = counter if counter is not None else command
    previous = getattr(env, cache_key, None)
    fresh = env.episode_length_buf <= 1
    if previous is None or previous.shape != current.shape:
        changed = torch.ones_like(fresh)
    else:
        changed = (current != previous)
        if changed.ndim > 1:
            changed = changed.any(dim=1)
    setattr(env, cache_key, current.clone())
    return changed | fresh


def averaged_velocity_pair(env, command_name, command, velocity, window_s, tag=""):
    """Filter measured and reference velocity equally, once per control step.
    ``tag`` keeps a caller that filters other columns apart from the xy terms."""
    step = getattr(env, "common_step_counter", None)
    key = (command_name, float(window_s), tag)
    cache = getattr(env, "_xt_velocity_pairs", None)
    if cache is None:
        cache = env._xt_velocity_pairs = {}
    previous = cache.get(key)
    if previous is not None and step is not None and previous[0] == step:
        return previous[1], previous[2]
    boundary = command_segment_changed(env, command_name, f"_xt_avg_segment_{key}", command)
    alpha = min(float(env.step_dt) / max(float(window_s), 1e-3), 1.0)
    if previous is None:
        v_avg, c_avg = velocity.clone(), command.clone()
    else:
        v_avg = torch.where(boundary[:, None], velocity, (1-alpha)*previous[1]+alpha*velocity)
        c_avg = torch.where(boundary[:, None], command, (1-alpha)*previous[2]+alpha*command)
    cache[key] = (step, v_avg.detach(), c_avg.detach())
    return v_avg, c_avg
