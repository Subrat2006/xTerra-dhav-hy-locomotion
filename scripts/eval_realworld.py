"""Independent, realistic evaluation of a checkpoint: 100 m dashes (open-loop and operator-steered), a push at speed and a joystick course.

It shares NOTHING with the training environment except the organizers' robot XML and the deploy.yaml
contract (read through eval_policy_dhav1w). It does not import any training terrain, surface band,
noise generator or reward code, so a policy cannot pass it for the reasons it passes training.

Each seed is one "test day": one football pitch and one physical robot build, used for every trial of
that seed, so trials compare like with like. On top of the evaluator physics it adds effects training
never saw, or saw only in milder form:

* sensors: IMU mounted 0.5-2 deg off, gyro bias and noise, a lagging attitude filter, 14-bit encoders
  with a +-0.02 rad offset, filtered and noisy joint velocity.
* motors: 85-100% of nominal strength per joint, a 88-97% battery under load, kp/kd off by +-15%
  (wheel kd never above nominal), a fixed 10-25 ms command latency on ALL joints (training: legs
  5-20 ms, wheels none), more joint friction.
* payload: 9-11 kg with its centre of mass 4-7 cm off-centre in x and y and up to 6 cm higher.
* pitch: its own turf model (long undulations, random-wave unevenness, divots, a drainage camber),
  grip that changes every 10 m with damp patches, more rolling resistance and wheel drag.
* operator: a thumb ramp on the stick, a human-like steering loop with a 0.25 s reaction time, and
  the stick released at the finish line: the robot must brake to a stop without falling.

``--ground plane`` runs the same days on one flat plane (the day's mean grip, softness and rolling
resistance). A wheel on a heightfield loses 0.6-1.4 m/s to the triangle mesh even when the field is
flat (analysis/experiments/2026-11-25_cot_speed_probe), so on the default ground every checkpoint
cruises near 4 m/s. Use the plane for the 100 m TIME and the default ground for FALLS (grip patches
and relief exist only there). Plane rows carry suite version ``realworld_v2_plane``; never mix the two.

Usage:
  .venv/bin/python scripts/eval_realworld.py CKPT [CKPT ...] --out analysis/experiments/<exp>/realworld.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO)]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import eval_policy_dhav1w as ev  # noqa: E402
import sim2sim_mujoco_dhav1w as drv  # noqa: E402
from _contacts import ContactProbe  # noqa: E402
from _scene_builder import ROBOT_XML_DIR, ROBOT_XML_NAME  # noqa: E402
from _scene_load import set_wheel_top_speed  # noqa: E402
from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import HIP_NO_LOAD_SPEED, KNEE_NO_LOAD_SPEED  # noqa: E402

SUITE_VERSION = "realworld_v2"
TRACK_M = 100.0
LANE_M = 4.0                 # same +-4 m lane as validate_field
BRAKE_WINDOW_S = 6.0         # time allowed after the finish line to come to rest
DX = 0.1                     # pitch grid [m]
SEGMENT_M = 10.0             # grip changes every SEGMENT_M
HALF_WIDTH_M = 6.0
COURSE_HALF_M = 120.0       # the joystick course is a 240 m square: 40 s of raw turns never reach the edge
G = 9.81
LEG = ev.LEG_COLS
WHEEL = list(ev.WHEEL_COLS)


@dataclass(frozen=True)
class Trial:
    name: str
    kind: str          # 'dash' | 'course'
    speed: float = 0.0
    steered: bool = False
    push_n: float = 0.0
    plane: bool = False  # --ground plane


TRIALS = (
    Trial("dash_open@4", "dash", 4.0),
    Trial("dash_open@5", "dash", 5.0),
    Trial("dash_open@6", "dash", 6.0),
    Trial("dash_steered@5", "dash", 5.0, steered=True),
    Trial("dash_steered@6", "dash", 6.0, steered=True),
    Trial("push@5", "dash", 5.0, steered=True, push_n=250.0),
    Trial("joystick_course", "course"),
)


# --------------------------------------------------------------------------- #
# The test day: one pitch and one robot build per seed.
# --------------------------------------------------------------------------- #
def _streams(seed):
    """Independent random streams, so changing one effect never reshuffles another."""
    names = ("pitch", "grip", "robot", "motors", "sensor", "operator")
    return dict(zip(names, (np.random.default_rng(s)
                            for s in np.random.SeedSequence([seed, 2026]).spawn(len(names)))))


def pitch_heights(rng, x, y):
    """Turf height grid (len(y), len(x)) [m]: a real pitch, not the training generator."""
    X, Y = np.meshgrid(x, y)
    h = np.zeros_like(X)
    for _ in range(3):                                   # long undulations along the pitch
        h += rng.uniform(0.02, 0.04) * np.sin(2 * np.pi * X / rng.uniform(10, 30) + rng.uniform(0, 2 * np.pi))
    n = 80                                               # unevenness: random plane waves 0.3-4 m
    lam = rng.uniform(0.3, 4.0, n)
    theta = rng.uniform(0, 2 * np.pi, n)
    phase = rng.uniform(0, 2 * np.pi, n)
    rough = np.zeros_like(X)
    for i in range(n):
        k = 2 * np.pi / lam[i]
        rough += lam[i] * np.sin(k * (X * np.cos(theta[i]) + Y * np.sin(theta[i])) + phase[i])
    rough *= rng.uniform(0.010, 0.020) / rough.std()     # 1-2 cm RMS
    h += rough
    area = (x[-1] - x[0]) * (y[-1] - y[0])
    dx, dy = x[1] - x[0], y[1] - y[0]
    for _ in range(int(0.03 * area)):                    # divots (70%) and clumps, 3 per 100 m^2
        cx, cy = rng.uniform(x[0], x[-1]), rng.uniform(y[0], y[-1])
        r = rng.uniform(0.08, 0.20)
        depth = rng.uniform(0.015, 0.04) * (-1 if rng.random() < 0.7 else 1)
        i0, i1 = np.searchsorted(x, [cx - 4 * r, cx + 4 * r])   # only the cells it touches
        j0, j1 = np.searchsorted(y, [cy - 4 * r, cy + 4 * r])
        h[j0:j1, i0:i1] += depth * np.exp(-((X[j0:j1, i0:i1] - cx) ** 2 + (Y[j0:j1, i0:i1] - cy) ** 2) / (2 * r * r))
    slope = rng.uniform(0.008, 0.015)                    # drainage: crowned or tilted
    h += -slope * np.abs(Y) if rng.random() < 0.5 else slope * Y
    # Level start: flat within 0.5 m of the spawn, full relief from 2 m, so every checkpoint starts the same.
    return h * np.clip((np.hypot(X, Y) - 0.5) / 1.5, 0, 1)


def build_world(seed, course=False, plane=False):
    """Compile pitch + robot + payload for one test day. Returns (model, info).
    ``plane``: one flat plane instead of the heightfield segments (see the module docstring)."""
    r = _streams(seed)
    dx = 0.25 if course else DX
    if course:
        x = np.arange(round(2 * COURSE_HALF_M / dx) + 1) * dx - COURSE_HALF_M
        half_w = COURSE_HALF_M
    else:
        x = np.arange(round((TRACK_M + 24) / dx) + 1) * dx - 4
        half_w = HALF_WIDTH_M
    y = np.arange(round(2 * half_w / dx) + 1) * dx - half_w
    h = pitch_heights(r["pitch"], x, y)
    span = float(np.ptp(h))

    spec = mujoco.MjSpec.from_file(str(ROBOT_XML_DIR / ROBOT_XML_NAME))
    # Turf: one heightfield per segment, sliced from the same grid so the seams match exactly.
    grips = r["grip"].uniform(0.55, 0.85, int(np.ceil((x[-1] - x[0]) / SEGMENT_M)))
    damp = r["grip"].choice(np.arange(1, len(grips)), size=2, replace=False)
    grips[damp] = r["grip"].uniform(0.30, 0.45, 2)
    rolling = r["grip"].uniform(0.004, 0.010)
    softness = r["grip"].uniform(0.03, 0.06)
    per_seg = round(SEGMENT_M / dx)
    if plane:
        span = 0.0
        spec.worldbody.add_geom(name="turf_0", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1], priority=2, condim=6,
                                friction=[float(grips.mean()), 0.02, rolling], solref=[softness, 1.0],
                                rgba=[0.2, 0.6, 0.2, 1])
    for k, grip in enumerate(() if plane else grips):
        c0 = k * per_seg
        c1 = min(c0 + per_seg, len(x) - 1)
        if c1 <= c0:
            break
        block = h[:, c0:c1 + 1]
        # MuJoCo rescales every heightfield to [0, 1], so each segment gets its own
        # range and offset; a shared one would stretch each segment differently.
        b_low, b_span = float(block.min()), float(max(np.ptp(block), 1e-4))
        hf = spec.add_hfield(name=f"turf_{k}", nrow=block.shape[0], ncol=block.shape[1],
                             size=[(x[c1] - x[c0]) / 2, half_w, b_span, 0.2],
                             userdata=((block - b_low) / b_span).ravel().tolist())
        spec.worldbody.add_geom(name=f"turf_{k}", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=hf.name,
                                pos=[(x[c0] + x[c1]) / 2, 0, b_low], priority=2, condim=6,
                                friction=[grip, r["grip"].uniform(0.01, 0.03), rolling],
                                solref=[softness, 1.0], rgba=[0.2, 0.45 + 0.4 * (grip - 0.3), 0.2, 1])
    for gx in (0.0, TRACK_M):
        for gy in (-LANE_M, LANE_M):
            spec.worldbody.add_site(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[gx, gy, 0.25],
                                    size=[0.06, 0.25, 0], rgba=[1, 0.7, 0.1, 1])

    # The physical robot of the day.
    rb = r["robot"]
    leg_friction = rb.uniform(0.3, 0.6)
    wheel_drag = rb.uniform(0.25, 0.40)
    for leg in ("FL", "FR", "RL", "RR"):
        for j in ("hip", "thigh", "calf"):
            spec.joint(f"{leg}_{j}_joint").frictionloss = leg_friction
        spec.joint(f"{leg}_wheel_joint").frictionloss = wheel_drag
    kg = rb.uniform(9.0, 11.0)
    com = [rb.choice([-1, 1]) * rb.uniform(0.04, 0.07), rb.choice([-1, 1]) * rb.uniform(0.04, 0.07),
           0.14 + rb.uniform(0.0, 0.06)]
    body = spec.body("base").add_body(name="rw_payload", pos=com)
    geom = body.add_geom(name="rw_payload_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.10, 0.08, 0.05],
                         contype=0, conaffinity=0, rgba=[0.9, 0.4, 0.1, 1])
    geom.mass = float(kg)
    # shortcut: payload is rigid (training straps it with 20-60 ms compliance); add a sprung mount if
    # hardware shows payload sway matters.
    info = dict(payload_kg=kg, payload_com=com, leg_friction=leg_friction, wheel_drag=wheel_drag,
                grip_min=float(grips.min()), grip_mean=float(grips.mean()), rolling=rolling,
                softness=softness, relief_span_m=span)
    return set_wheel_top_speed(spec.compile()), info


def robot_build(seed, rt):
    """Per-day motor strength, battery, gain errors and latency, applied to a copy of the runtime."""
    rb = _streams(seed)["motors"]
    n = len(rt.kp)
    strength = rb.uniform(0.85, 1.0, n)
    battery = rb.uniform(0.88, 0.97)
    kp_err = rb.uniform(0.85, 1.15, n)
    kd_err = rb.uniform(0.85, 1.15, n)
    kd_err[WHEEL] = np.minimum(kd_err[WHEEL], 1.0)   # wheel kd never above nominal (organizer limit 1.5)
    latency = rb.uniform(0.010, 0.025)
    out = copy(rt)
    out.kp = rt.kp * kp_err
    out.kd = rt.kd * kd_err
    act = out.actuator = copy(rt.actuator)
    act.effort = rt.actuator.effort * strength
    act.sat = rt.actuator.sat * strength * battery
    act.v_nl = rt.actuator.v_nl * battery
    with np.errstate(invalid="ignore", divide="ignore"):
        act.v_corner = np.where(act.active, act.v_nl * (1 + act.effort / act.sat), np.inf)
    return out, dict(strength_min=float(strength.min()), battery=battery, latency_s=latency,
                     kp_err_max=float(np.abs(kp_err - 1).max()))


class Sensors:
    """What the real IMU and encoders report instead of the true state (policy input only)."""

    def __init__(self, seed):
        s = _streams(seed)["sensor"]
        self.rng = np.random.default_rng(s.integers(1 << 31))
        axis = np.r_[s.normal(size=2), 0.0]
        axis /= np.linalg.norm(axis)
        ang = math.radians(s.uniform(0.5, 2.0))
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        self.mount = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
        self.gyro_bias = s.uniform(-0.05, 0.05, 3)
        self.enc_bias = s.uniform(-0.02, 0.02, ev.NUM_JOINTS)
        self.enc_step = 2 * np.pi / 2 ** 14
        self.grav = self.jvel = None
        self.t = None

    def __call__(self, jpos, jvel, grav, gyro, t):
        dt = 0.02 if self.t is None else max(t - self.t, 1e-4)
        self.t = t
        g = self.mount @ grav
        self.grav = g if self.grav is None else self.grav + dt / (0.03 + dt) * (g - self.grav)
        self.jvel = jvel if self.jvel is None else self.jvel + dt / (0.01 + dt) * (jvel - self.jvel)
        n = self.rng.normal
        return (np.round((jpos + self.enc_bias) / self.enc_step) * self.enc_step,
                (self.jvel + n(0, 0.3, jvel.shape)).astype(np.float32),
                (self.grav + n(0, 0.01, 3)).astype(np.float32),
                (self.mount @ gyro + self.gyro_bias + n(0, 0.03, 3)).astype(np.float32))


class Latency:
    """Motors act on the targets the policy sent `delay` seconds ago (bus + driver latency)."""

    def __init__(self, delay):
        self.delay = delay
        self.queue = []          # (time sent, targets)

    def __call__(self, targets, t):
        if not self.queue or not np.array_equal(self.queue[-1][1], targets):
            self.queue.append((t, targets.copy()))
        due = t - self.delay
        while len(self.queue) > 1 and self.queue[1][0] <= due:
            self.queue.pop(0)
        return self.queue[0][1]


# --------------------------------------------------------------------------- #
# Operator and judge.
# --------------------------------------------------------------------------- #
def _pose(data, idx):
    a = idx.floating_base_qadr
    w, qx, qy, qz = data.qpos[a + 3:a + 7]
    return float(data.qpos[a]), float(data.qpos[a + 1]), math.atan2(2 * (w * qz + qx * qy),
                                                                     1 - 2 * (qy * qy + qz * qz))


class DashOperator:
    """Thumb ramp to the requested speed, optional human steering, stick released at the line."""

    def __init__(self, data, idx, speed, steered, judge):
        self.data, self.idx, self.speed, self.steered, self.judge = data, idx, speed, steered, judge
        self.seen = []           # (t, y, heading) the operator has observed
        self.wz = 0.0

    def __call__(self, t):
        x, y, yaw = _pose(self.data, self.idx)
        if self.judge.finish_t is not None:
            return (self.speed * max(0.0, 1 - (t - self.judge.finish_t) / 0.3), 0.0, 0.0)
        vx = self.speed * min(1.0, t / 0.6)
        if not self.steered:
            return (vx, 0.0, 0.0)
        self.seen.append((t, y, yaw))
        while len(self.seen) > 1 and self.seen[1][0] <= t - 0.25:   # 0.25 s reaction time
            self.seen.pop(0)
        _, y_seen, yaw_seen = self.seen[0]
        want = float(np.clip(-(0.4 * y_seen + 1.0 * yaw_seen), -0.5, 0.5))
        want = 0.0 if abs(want) < 0.05 else want                    # stick deadband
        self.wz += float(np.clip(want - self.wz, -0.04, 0.04))      # thumb: 2 rad/s^2 at 50 Hz
        return (vx, 0.0, self.wz)


class Judge:
    """Ends a rollout on failure, or once the robot has stopped after the finish line."""

    def __init__(self, idx, lane=LANE_M, course=False):
        self.idx, self.lane, self.course = idx, lane, course
        self.status, self.finish_t, self.stop_x = "timeout", None, None
        self.pair = None   # the two bodies of the first self-collision
        self.peak_tilt = self.max_drift = self.x = self.t = 0.0
        self.still_since = None

    def __call__(self, model, data):
        a = self.idx.floating_base_qadr
        x, y = data.qpos[a:a + 2]
        self.t, self.x = float(data.time), float(x)
        _, qa, qb, _ = data.qpos[a + 3:a + 7]
        self.peak_tilt = max(self.peak_tilt, float(ev.tilt_deg(-(1 - 2 * (qa * qa + qb * qb)))))
        self.max_drift = max(self.max_drift, abs(float(y)))
        con = data.contact
        live = (con.dist <= 0) & (con.efc_address >= 0)
        b1, b2 = model.geom_bodyid[con.geom1[live]], model.geom_bodyid[con.geom2[live]]
        if self.peak_tilt >= ev.FALL_TILT_DEG:
            self.status = "tilt"
        elif np.any((b1 != 0) & (b2 != 0)):
            self.status = "self_collision"
            i = np.flatnonzero((b1 != 0) & (b2 != 0))[0]
            self.pair = "+".join(sorted((model.body(b1[i]).name, model.body(b2[i]).name)))
        elif np.any((b1 == self.idx.base_id) | (b2 == self.idx.base_id)):
            self.status = "trunk_contact"
        elif self.course:
            if max(abs(x), abs(y)) > COURSE_HALF_M - 2:
                self.status = "left_field"
            else:
                return False
        elif abs(y) > self.lane or x < -3:
            self.status = "left_lane"
        elif self.finish_t is None:
            if x >= TRACK_M:
                self.finish_t = self.t
            return False
        else:
            moving = abs(data.qvel[0]) > 0.2
            self.still_since = None if moving else (self.still_since or self.t)
            if self.still_since is not None and self.t - self.still_since >= 0.5:
                self.status, self.stop_x = "finished", self.x
            elif self.t - self.finish_t > BRAKE_WINDOW_S:
                self.status = "no_stop"
            else:
                return False
        return True


def course_profile(seed):
    """Raw joystick steps like the hidden evaluator: 40 s of 3-6 s segments."""
    o = _streams(seed)["operator"]
    t, segs = 0.0, []
    while t < 40.0:
        d = o.uniform(3.0, 6.0)
        vx = float(o.choice([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        vy = float(o.uniform(-0.5, 0.5)) if vx <= 2.0 and o.random() < 0.4 else 0.0
        wz = float(o.uniform(-0.6, 0.6)) if o.random() < 0.5 else 0.0
        segs.append((t, t + d, (vx, vy, wz)))
        t += d
    return segs


# --------------------------------------------------------------------------- #
# One rollout.
# --------------------------------------------------------------------------- #
_RT = {}


def _runtime(ckpt):
    if ckpt not in _RT:
        import argparse as ap
        import torch
        torch.set_num_threads(1)
        rt = ev.build_runtime(Path(ckpt).stem, ckpt, None, False, None,
                              actuator_args=ap.Namespace(actuator_model="auto", actuator_report=False))
        rt.spawn_yaw = 0.0
        _RT[ckpt] = rt
    return _RT[ckpt]


def run(job):
    ckpt, seed, trial = job
    course = trial.kind == "course"
    model, world = build_world(seed, course=course, plane=trial.plane)
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    rt, robot = robot_build(seed, _runtime(str(REPO / ckpt)))
    judge = Judge(idx, course=course)
    if course:
        segs = course_profile(seed)
        def cmd(t):
            for t0, t1, c in segs:
                if t0 <= t < t1:
                    return c
            return segs[-1][2]
        duration = segs[-1][1]
    else:
        cmd = DashOperator(data, idx, trial.speed, trial.steered, judge)
        duration = TRACK_M / max(trial.speed * 0.4, 1.0) + BRAKE_WINDOW_S + 5
    push_at = {}

    def push(model_, data_, t):
        data_.xfrc_applied[idx.base_id, :3] = 0.0
        if "t" not in push_at and data_.qpos[idx.floating_base_qadr] >= 40.0:
            push_at["t"] = t
        if "t" in push_at and push_at["t"] <= t < push_at["t"] + 0.1:
            side = 1.0 if seed % 2 else -1.0
            data_.xfrc_applied[idx.base_id, :3] = side * trial.push_n * data_.xmat[idx.base_id].reshape(3, 3)[:, 1]

    try:
        log = ev.rollout(model, data, rt, idx, (0.0, 0.0, 0.0), duration, cmd_fn=cmd,
                         perturb_fn=push if trial.push_n else None, stop_after_step=judge,
                         motor_metrics=True, probe=ContactProbe(model, drv.FOOT_GEOM_NAMES, None),
                         sense_fn=Sensors(seed), ctrl_fn=Latency(robot["latency_s"]))
    except ev.InvalidRollout as exc:
        judge.status = exc.status
        log = {"jvel": np.empty((0, ev.NUM_JOINTS))}
    if course and judge.status == "timeout":
        judge.status = "completed"
    weight = G * float(mujoco.mj_getTotalmass(model))
    jv = log["jvel"]
    no_load = np.array([HIP_NO_LOAD_SPEED, HIP_NO_LOAD_SPEED, KNEE_NO_LOAD_SPEED] * 4)  # hip, thigh, calf per leg
    row = dict(checkpoint=ckpt, seed=seed, trial=trial.name, status=judge.status,
               progress_m=round(judge.x, 2),
               time_100m_s=round(judge.finish_t, 2) if judge.finish_t else None,
               avg_speed_mps=round(TRACK_M / judge.finish_t, 3) if judge.finish_t else None,
               stop_dist_m=round(judge.stop_x - TRACK_M, 2) if judge.stop_x else None,
               peak_tilt_deg=round(judge.peak_tilt, 1), max_drift_m=round(judge.max_drift, 2),
               collision_pair=judge.pair,
               impact_peak_bw=round(float(np.nanmax(log["grf_foot_max"])) / weight, 2) if len(jv) else None,
               impact_p99_bw=round(float(np.nanpercentile(log["grf_foot_max"], 99)) / weight, 2) if len(jv) else None,
               leg_speed_over85_pct=round(100 * float((np.abs(jv[:, LEG]) / no_load > 0.85).mean()), 2) if len(jv) else None,
               leg_torque_sat_pct=log.get("leg_torque_near_limit_pct"),
               leg_torque_demand_excess_pct=log.get("leg_torque_demand_excess_pct"),
               suite_version=SUITE_VERSION + ("_plane" if trial.plane else ""),
               **{k: round(v, 4) if isinstance(v, float) else v
                                                for k, v in {**world, **robot}.items() if k != "payload_com"})
    if course and len(jv):
        c = np.c_[log["cmd_vx"], log["cmd_vy"], log["cmd_wz"]]
        settled = np.ones(len(c), bool)
        for t0, _, _ in course_profile(seed):                # skip 1.5 s after each step
            settled &= ~((log["t"] >= t0) & (log["t"] < t0 + 1.5))
        if not settled.any():
            return row
        row["course_vx_rmse"] = round(float(np.sqrt(np.mean((log["vx"] - c[:, 0])[settled] ** 2))), 3)
        row["course_wz_rmse"] = round(float(np.sqrt(np.mean((log["yaw"] - c[:, 2])[settled] ** 2))), 3)
    return row


def summarize(rows):
    """One line per checkpoint: the numbers that decide whether it is fit for the real dash."""
    out = []
    for ck in dict.fromkeys(r["checkpoint"] for r in rows):
        rs = [r for r in rows if r["checkpoint"] == ck]
        def reduce_metric(items, key, fn=np.mean, digits=2):
            values = [r[key] for r in items if r.get(key) is not None and np.isfinite(r[key])]
            return round(float(fn(values)), digits) if values else None

        def share(prefix, ok=("finished",)):
            sel = [r for r in rs if r["trial"].startswith(prefix)]
            return f"{sum(r['status'] in ok for r in sel)}/{len(sel)}"
        dash = [r for r in rs if r["trial"].startswith("dash") and r["status"] == "finished" and r["time_100m_s"]]
        crs = [r for r in rs if r["trial"] == "joystick_course"]
        falls = sum(r["status"] in ("tilt", "trunk_contact", "self_collision") for r in rs)
        out.append(dict(
            checkpoint=ck, suite_version=rs[0].get("suite_version", SUITE_VERSION),
            open_dash=share("dash_open"), steered_dash=share("dash_steered"),
            push=share("push"), course=share("joystick_course", ("completed",)), falls=falls,
            invalid_trials=sum(r["status"].startswith("invalid_") for r in rs),
            median_100m_s=round(float(np.median([r["time_100m_s"] for r in dash])), 2) if dash else None,
            best_100m_s=round(min(r["time_100m_s"] for r in dash), 2) if dash else None,
            median_stop_m=round(float(np.median([r["stop_dist_m"] for r in rs if r["stop_dist_m"] is not None])), 2)
            if any(r["stop_dist_m"] is not None for r in rs) else None,
            median_drift_open_m=reduce_metric([r for r in rs if r["trial"].startswith("dash_open") and
                                              not r["status"].startswith("invalid_")], "max_drift_m", np.median),
            impact_p99_bw=reduce_metric(rs, "impact_p99_bw", np.median),
            leg_speed_over85_pct=reduce_metric(rs, "leg_speed_over85_pct"),
            leg_torque_sat_pct=reduce_metric(rs, "leg_torque_sat_pct"),
            leg_torque_demand_excess_pct=reduce_metric(rs, "leg_torque_demand_excess_pct"),
            course_vx_rmse=reduce_metric(crs, "course_vx_rmse", digits=3),
            course_wz_rmse=reduce_metric(crs, "course_wz_rmse", digits=3),
        ))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103, 104, 105],
                   help="Test days (default 101-105; never the training or validate_field seeds).")
    p.add_argument("--trials", nargs="+", choices=[t.name for t in TRIALS])
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--ground", choices=("heightfield", "plane"), default="heightfield",
                   help="plane: one flat plane, for the 100 m time only (see the top of this file).")
    p.add_argument("--out", type=Path, required=True, help="Per-rollout CSV; a *_summary.csv is written beside it.")
    a = p.parse_args()
    trials = [replace(t, plane=a.ground == "plane") for t in TRIALS if not a.trials or t.name in a.trials]
    jobs = [(os.path.relpath(Path(c).resolve(), REPO), s, t) for c in a.checkpoints for s in a.seeds for t in trials]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        rows = []
        for row in pool.map(run, jobs):
            rows.append(row)
            print(f"{Path(row['checkpoint']).parent.name[-28:]}/{Path(row['checkpoint']).stem} "
                  f"seed {row['seed']} {row['trial']}: {row['status']} at {row['progress_m']} m"
                  + (f", 100 m in {row['time_100m_s']} s" if row["time_100m_s"] else ""), flush=True)
    for r in rows:
        r["sha256"] = hashlib.sha256((REPO / r["checkpoint"]).read_bytes()).hexdigest()[:16]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    with a.out.with_name(a.out.stem + "_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
