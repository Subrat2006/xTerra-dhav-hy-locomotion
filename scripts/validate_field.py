"""Run repeatable loaded dashes and separate robustness trials in CPU MuJoCo."""
from __future__ import annotations

import argparse
import csv
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import mujoco
import numpy as np
import torch

import eval_policy_dhav1w as ev
from _scene_builder import ROBOT_XML_DIR, ROBOT_XML_NAME
from _scene_load import VALIDATION_PAYLOAD_COM_Z, VALIDATION_PAYLOAD_KG, mount_payload, set_wheel_top_speed
from xterra_loco.mjlab.terrains import surfaces
from xterra_loco.mjlab.terrains.outdoor_terrain import _smooth_noise


@dataclass(frozen=True)
class Trial:
    name: str
    terrain: str
    distance: float
    timeout: float
    voltage: float = 1.0
    push_n: float = 0.0
    damp: bool = False


SUITE_VERSION = "field_v2"

TRIALS = (
    Trial("grass_dash", "grass", 100, 90),
    Trial("grass_dash_damp", "grass", 100, 90, damp=True),
    Trial("marble_dash", "marble", 100, 90),
    Trial("marble_low_battery", "marble", 100, 90, voltage=0.85),
    Trial("rough_course", "course", 18, 30),
    Trial("grass_push_left", "grass", 12, 20, push_n=250),
    Trial("grass_push_right", "grass", 12, 20, push_n=-250),
)


def make_scene(trial, seed):
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML_DIR / ROBOT_XML_NAME))
    mount_payload(spec, VALIDATION_PAYLOAD_KG, VALIDATION_PAYLOAD_COM_Z)
    rng = np.random.default_rng(seed)
    marble = trial.terrain == "marble"
    bands = surfaces.MARBLE if marble else (surfaces.FOOTBALL_DAMP if trial.damp else surfaces.FOOTBALL_DRY)
    contact = {k: rng.uniform(*bands[k]) for k in surfaces.PROPERTIES}
    surface = dict(priority=2, condim=6, friction=[contact[k] for k in ("grip", "torsion", "rolling")],
                   solref=[contact["softness"], 1.0], rgba=surfaces.color(float(marble)))
    if marble:
        spec.worldbody.add_geom(name="marble", type=mujoco.mjtGeom.mjGEOM_PLANE,
                                size=[0, 0, 0.1], **surface)
    else:
        # Full-width continuous collision relief with two spatial scales. A
        # level metre at the start gives every checkpoint the same stance.
        dx = 0.20
        left, right, half_width = -4, trial.distance + 4, 5
        x = np.arange(round((right - left) / dx) + 1) * dx + left
        shape = (round(2 * half_width / dx) + 1, len(x))
        relief = 0.018 * _smooth_noise(rng, shape, 3) + 0.035 * _smooth_noise(rng, shape, 17)
        relief *= np.clip(x - 1, 0, 1)
        if trial.terrain == "course":
            relief *= 1.7
            # Rise 2 m along a 12-degree grade, then descend the opposite face.
            relief += math.tan(math.radians(12)) * np.clip(2 - np.abs(x - 4), 0, 2)
            # Level landing under a separate, sharp-edged 10 cm platform.
            relief *= np.clip(np.abs(x - 11) - 2.0, 0, 1)
            spec.worldbody.add_geom(name="ledge", type=mujoco.mjtGeom.mjGEOM_BOX,
                                    pos=[11, 0, 0.05], size=[1, half_width, 0.05], **surface)
        elif trial.distance == 100:
            # Repeat independent features along the full track. The flat patch
            # under each solid shelf gives it the same vertical lip across lanes.
            for start in (0, 25, 50, 75):
                crest = start + rng.uniform(6, 10)
                run = rng.uniform(1.4, 2.1)
                slope = math.tan(math.radians(rng.uniform(4, 9)))
                relief += slope * np.maximum(run - np.abs(x - crest), 0)
                centre = start + rng.uniform(15, 20)
                half = rng.uniform(0.6, 1.0)
                height = rng.uniform(0.03, 0.08)
                relief *= np.clip((np.abs(x - centre) - half - dx) / 0.7, 0, 1)
                spec.worldbody.add_geom(name=f"turf_lip_{start}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                        pos=[centre, 0, height/2], size=[half, half_width, height/2],
                                        **surface)
        low = relief.min()
        span = np.ptp(relief)
        field = spec.add_hfield(name="turf", nrow=shape[0], ncol=shape[1],
                                size=[(right-left)/2, half_width, span, 0.2],
                                userdata=((relief-low)/span).ravel().tolist())
        spec.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_HFIELD,
                                hfieldname=field.name, pos=[(right+left)/2, 0, low], **surface)
    for x in (0, trial.distance):
        for y in (-4, 4):
            spec.worldbody.add_site(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[x, y, 0.25],
                                    size=[0.06, 0.25, 0], rgba=[1, 0.7, 0.1, 1])
    for leg in ("FL", "FR", "RL", "RR"):
        spec.joint(f"{leg}_wheel_joint").frictionloss = contact["drag"]
    return set_wheel_top_speed(spec.compile()), contact


class FinishGate:
    """Check failure before finish on every physics step, including contact transients."""

    def __init__(self, trial, idx):
        self.trial = trial
        self.idx = idx
        self.status = "timeout"
        self.peak_angle = self.max_drift = self.x = self.time = 0.0

    def __call__(self, model, data):
        adr = self.idx.floating_base_qadr
        x, y = data.qpos[adr:adr+2]
        # The strict rollout raises InvalidRollout on bad physics before this gate runs.
        self.time, self.x = float(data.time), float(x)
        _, a, b, _ = data.qpos[adr+3:adr+7]
        # Tilt of the body z-axis from world up: cos(tilt) = R[2,2] = 1 - 2(x^2 + y^2).
        self.peak_angle = max(self.peak_angle, float(ev.tilt_deg(-(1 - 2*(a*a + b*b)))))
        self.max_drift = max(self.max_drift, abs(y))
        contacts = data.contact
        active = (contacts.dist <= 0) & (contacts.efc_address >= 0)
        body1 = model.geom_bodyid[contacts.geom1[active]]
        body2 = model.geom_bodyid[contacts.geom2[active]]
        if self.peak_angle >= ev.FALL_TILT_DEG:
            self.status = "tilt"
        elif np.any((body1 != 0) & (body2 != 0)):
            self.status = "self_collision"
        elif np.any((body1 == self.idx.base_id) | (body2 == self.idx.base_id)):
            self.status = "trunk_contact"
        elif self.max_drift > 4 or x < -3:
            self.status = "left_lane"
        elif x >= self.trial.distance:
            self.status = "finished"
        else:
            return False
        return True


def forward_speed_metrics(t, x):
    """Measure down-course body speed from successive base positions (50 Hz)."""
    metrics = {"peak_forward_mps": None, "best_1s_forward_mps": None, "longest_at_5_s": 0.0}
    if len(t) < 2:
        return metrics
    dt = np.diff(t)
    speed = np.diff(x) / dt
    metrics["peak_forward_mps"] = float(speed.max())
    ends = t[t >= t[0] + 1.0 - 1e-9]
    if ends.size:
        # Interpolation accounts for the final, possibly partial, policy tick.
        distance = np.interp(ends, t, x) - np.interp(ends - 1.0, t, x)
        metrics["best_1s_forward_mps"] = float(distance.max())
    held = 0.0
    for interval, velocity in zip(dt, speed):
        held = held + interval if velocity >= 5.0 - 1e-9 else 0.0
        metrics["longest_at_5_s"] = max(metrics["longest_at_5_s"], float(held))
    return metrics


def run_trial(rt, trial, seed, dash_cmd, viz=False):
    model, surface = make_scene(trial, seed)
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    gate = FinishGate(trial, idx)

    def push(model, data, t):
        data.xfrc_applied[idx.base_id, :3] = 0.0
        if 2.0 <= t < 2.1:
            data.xfrc_applied[idx.base_id, :3] = trial.push_n * data.xmat[idx.base_id].reshape(3, 3)[:, 1]

    cmd = dash_cmd if trial.distance == 100 else 1.5
    # Each trial owns its motor curve, so order and repeated runs are independent.
    rt = copy(rt)
    motor = rt.actuator = copy(rt.actuator)
    motor.sat = motor.sat * trial.voltage
    motor.v_nl = motor.v_nl * trial.voltage
    motor.v_corner = motor.v_nl * (1 + motor.effort / motor.sat)
    view = nullcontext()
    if viz:
        from mujoco.viewer import launch_passive
        view = launch_passive(model, data)
    try:
        with view as viewer:
            if viewer is not None:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = idx.base_id
                viewer.cam.distance = 3.5
            log = ev.rollout(model, data, rt, idx, (cmd, 0, 0), trial.timeout,
                             viewer=viewer, perturb_fn=push if trial.push_n else None,
                             stop_after_step=gate)
            if gate.status == "timeout" and gate.time + model.opt.timestep < trial.timeout:
                gate.status = "interrupted"
        t, x = log["t"], log["px"]
        if gate.status in ("finished", "timeout") and gate.time > t[-1]:
            t, x = np.append(t, gate.time), np.append(x, gate.x)
        measured = forward_speed_metrics(t, x)
        work = float(log["power"].sum() * rt.policy_dt)
    except ev.InvalidRollout as exc:
        gate.status = exc.status
        work = None
        measured = forward_speed_metrics([], [])
    finished = gate.status == "finished"
    progress_cot = work/(idx.mass*9.81*gate.x) if work is not None and gate.x > 0.01 else None
    return dict(trial=trial.name, seed=seed, status=gate.status, progress_m=gate.x,
                elapsed_s=gate.time, finish_speed_mps=trial.distance/gate.time if finished else None,
                cot=work/(idx.mass*9.81*trial.distance) if finished else None,
                progress_cot=progress_cot, progress_speed_mps=gate.x/gate.time if gate.time else None,
                abs_joint_work_j=work, peak_tilt_deg=gate.peak_angle,
                max_lateral_drift_m=gate.max_drift, payload_kg=VALIDATION_PAYLOAD_KG, total_mass_kg=idx.mass,
                command_mps=cmd, bus_voltage_ratio=trial.voltage, push_n=trial.push_n, **measured, **surface)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7301, 7302])
    parser.add_argument("--viz", "--watch", dest="viz", action="store_true", help="Watch a trial in the MuJoCo viewer.")
    parser.add_argument("--trials", nargs="+", choices=[t.name for t in TRIALS])
    parser.add_argument("--dash-cmd", type=float, nargs="+", default=[4.0, 5.0, 6.0], metavar="MPS",
                        help="Forward speeds tested from standing on each 100 m course (default: 4 5 6).")
    parser.add_argument("--out", type=Path, required=True,
                        help="CSV to write, e.g. analysis/experiments/<folder>/field/<label>.csv")
    args = parser.parse_args()
    if any(not math.isfinite(v) or v <= 0 for v in args.dash_cmd) or min(args.seeds) < 0:
        parser.error("Use a positive finite dash command and nonnegative seeds.")
    torch.set_num_threads(1)
    rt = ev.build_runtime(args.checkpoint.stem, str(args.checkpoint), None, False, None,
                          actuator_args=argparse.Namespace(actuator_model="auto", actuator_report=False))
    rt.spawn_yaw = 0.0
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    rows = []
    for seed in args.seeds:
        for trial in TRIALS:
            if args.trials and trial.name not in args.trials:
                continue
            for cmd in (args.dash_cmd if trial.distance == 100 else [1.5]):
                row = run_trial(rt, trial, seed, cmd, viz=args.viz)
                rows.append(dict(checkpoint=str(args.checkpoint), sha256=digest, suite_version=SUITE_VERSION, **row))
                best = row["best_1s_forward_mps"]
                speed = f"{best:.2f} m/s" if best is not None else "under 1 s of data"
                print(f"{trial.name} [{seed}] request {cmd:g} m/s, best 1 s {speed}, "
                      f"{row['status']} at {row['progress_m']:.2f} m, "
                      f"progress CoT {row['progress_cot']}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{sum(r['status'] == 'finished' for r in rows)}/{len(rows)} finished. {args.out}")


if __name__ == "__main__":
    main()
