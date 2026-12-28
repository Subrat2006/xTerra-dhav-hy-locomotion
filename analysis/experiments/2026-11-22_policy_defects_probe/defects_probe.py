# Non-training probe for the eight defects reported on 2026-11-22: sideways and mixed commands, stance,
# hip use, holding a command and standing still, wheel placement, and behaviour while accelerating.
# Flat evaluator scene, deterministic policy; every rollout logs tracking, hip angles and where the four
# axles sit under the body (read every physics step). Writes defects.csv next to this file.
# Usage (repo root): .venv/bin/python analysis/experiments/2026-11-22_policy_defects_probe/defects_probe.py CKPT...
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "scripts"), str(REPO)]
HERE = Path(__file__).resolve().parent
LEGS = ("FL", "FR", "RL", "RR")


def _step(v, t0=1.0):
    return lambda t: (v if t >= t0 else 0.0, 0.0, 0.0)


# name, constant command or None, command profile or None, duration [s], time the measurement starts [s]
TESTS = (
    [(f"vx{v:g}", (v, 0.0, 0.0), None, 10.0, 6.0) for v in (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)]
    + [(f"vy{v:+g}", (0.0, v, 0.0), None, 8.0, 4.0) for v in (0.3, -0.3, 0.5, -0.5, 1.0, -1.0)]
    + [(f"wz{w:+g}", (0.0, 0.0, w), None, 8.0, 4.0) for w in (0.5, -0.5, 1.0, -1.0, 1.5, -1.5)]
    + [(f"mix{c[0]:g}_{c[1]:+g}_{c[2]:+g}", c, None, 8.0, 4.0) for c in (
        (1.0, 0.5, 0.0), (2.0, 0.5, 0.0), (2.0, 0.0, 1.0), (2.0, 0.5, 1.0), (1.0, -0.5, -1.0),
        (3.0, 0.3, 0.5), (0.0, 0.5, 0.5), (4.0, 0.0, 0.6), (5.0, 0.0, -0.6))]
    + [("stand", (0.0, 0.0, 0.0), None, 10.0, 2.0),
       ("stop_from3", None, lambda t: (3.0 if t < 5.0 else 0.0, 0.0, 0.0), 12.0, 8.0),
       ("accel0to3", None, _step(3.0), 6.0, 1.0),
       ("accel0to6", None, _step(6.0), 6.0, 1.0)]
)
TEST = {t[0]: t for t in TESTS}


def run(job):
    ckpt, payload, name = job
    _, cmd, cmd_fn, dur, t0 = TEST[name]
    import mujoco
    import torch
    torch.set_num_threads(1)
    import _scene_builder as sb
    import eval_policy_dhav1w as ev
    import sim2sim_mujoco_dhav1w as drv
    from _contacts import ContactProbe
    from _scene_load import VALIDATION_PAYLOAD_COM_Z, load_model

    rt = ev.build_runtime("probe", ckpt, None, False, None,
                          actuator_args=argparse.Namespace(actuator_model="auto", actuator_report=False))
    rt.spawn_yaw = 0.0
    model = load_model(str(sb.resolve_scene("flat")), payload, VALIDATION_PAYLOAD_COM_Z)
    idx = ev.index_model(model)
    sid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{n}_axle") for n in LEGS]
    axle, times, hits = [], [], [0]

    def record(m, d, t):
        R = d.xmat[idx.base_id].reshape(3, 3)
        axle.append((d.site_xpos[sid] - d.xpos[idx.base_id]) @ R)        # axles in the base frame
        times.append(t)
        c = d.contact
        active = (c.dist <= 0) & (c.efc_address >= 0)
        hits[0] += bool(np.any((m.geom_bodyid[c.geom1[active]] != 0) & (m.geom_bodyid[c.geom2[active]] != 0)))

    label = Path(ckpt).parent.name.split("_", 2)[-1][:28] + "/" + Path(ckpt).stem
    row = {"checkpoint": label, "payload_kg": payload, "test": name}
    try:
        log = ev.rollout(model, mujoco.MjData(model), rt, idx, cmd or cmd_fn(0.0), dur, cmd_fn=cmd_fn,
                         probe=ContactProbe(model, drv.FOOT_GEOM_NAMES, None), perturb_fn=record)
    except ev.InvalidRollout as exc:
        return {**row, "fell": 1, "invalid": exc.status}
    t = np.asarray(log["t"])
    w = t >= t0
    axle, times = np.asarray(axle), np.asarray(times)
    aw = axle[times >= t0]
    a0 = axle[0]                                                           # default stance (spawn pose)
    q, qd = np.asarray(log["jpos"]), np.asarray(log["jvel"])
    names = drv.POLICY_JOINT_NAMES
    col = lambda key: [i for i, n in enumerate(names) if key in n]         # noqa: E731
    hip, thigh, calf, wheel = col("_hip_"), col("_thigh_"), col("_calf_"), col("_wheel_")
    gx, gy = np.asarray(log["gx"]), np.asarray(log["gy"])
    pitch = np.degrees(np.arcsin(np.clip(gx, -1, 1)))
    roll = np.degrees(np.arcsin(np.clip(gy, -1, 1)))
    dt = float(np.median(np.diff(t)))
    grf = np.asarray(log["grf_per_foot"])
    up = grf[w] < 5.0 if grf.size else np.zeros((int(w.sum()), 4), bool)
    track = lambda a, i, j: a[:, i, 1] - a[:, j, 1]                         # noqa: E731  left minus right
    gap = lambda a, i, j: np.linalg.norm(a[:, i] - a[:, j], axis=1)       # noqa: E731
    target = np.array([cmd_fn(float(x)) if cmd_fn else cmd for x in t[w]])
    vel = np.stack([np.asarray(log["vx"]), np.asarray(log["vy"]), np.asarray(log["yaw"])], 1)[w]
    row.update(
        fell=int(ev.tilted_over(log["gz"]) or bool((np.asarray(log["pz"]) < 0.15).any())), invalid="",
        self_contact_steps=hits[0],
        cmd_vx=target[-1, 0], cmd_vy=target[-1, 1], cmd_wz=target[-1, 2],
        vx=vel[:, 0].mean(), vy=vel[:, 1].mean(), wz=vel[:, 2].mean(),
        vx_rmse=np.sqrt(((vel[:, 0] - target[:, 0]) ** 2).mean()),
        vy_rmse=np.sqrt(((vel[:, 1] - target[:, 1]) ** 2).mean()),
        wz_rmse=np.sqrt(((vel[:, 2] - target[:, 2]) ** 2).mean()),
        vx_std=vel[:, 0].std(), vy_std=vel[:, 1].std(), wz_std=vel[:, 2].std(),
        # hips: mean angle per leg (rad), how far they move, how fast
        hip_FL=q[w][:, hip[0]].mean(), hip_FR=q[w][:, hip[1]].mean(),
        hip_RL=q[w][:, hip[2]].mean(), hip_RR=q[w][:, hip[3]].mean(),
        hip_absdev=np.abs(q[w][:, hip] - q[0, hip]).mean(), hip_peakdev=np.abs(q[w][:, hip] - q[0, hip]).max(),
        hip_vel_rms=np.sqrt((qd[w][:, hip] ** 2).mean()), thigh_vel_rms=np.sqrt((qd[w][:, thigh] ** 2).mean()),
        calf_vel_rms=np.sqrt((qd[w][:, calf] ** 2).mean()),
        thigh_absdev=np.abs(q[w][:, thigh] - q[0, thigh]).mean(), calf_absdev=np.abs(q[w][:, calf] - q[0, calf]).mean(),
        wheel_speed_abs=np.abs(qd[w][:, wheel]).mean(),
        # wheel placement in the base frame [m]; *_0 is the default stance
        track_front_0=a0[0, 1] - a0[1, 1], track_rear_0=a0[2, 1] - a0[3, 1],
        track_front=track(aw, 0, 1).mean(), track_front_min=track(aw, 0, 1).min(),
        track_rear=track(aw, 2, 3).mean(), track_rear_min=track(aw, 2, 3).min(),
        gap_left_0=gap(axle[:1], 0, 2)[0], gap_left_min=gap(aw, 0, 2).min(), gap_right_min=gap(aw, 1, 3).min(),
        gap_side_mean=0.5 * (gap(aw, 0, 2).mean() + gap(aw, 1, 3).mean()),
        front_x_0=a0[0, 0], rear_x_0=a0[2, 0],
        front_x=aw[:, :2, 0].mean(), rear_x=aw[:, 2:, 0].mean(),
        front_x_range=np.ptp(aw[:, 0, 0]), rear_x_range=np.ptp(aw[:, 2, 0]),
        height=np.asarray(log["pz"])[w].mean(),
        pitch_mean=pitch[w].mean(), pitch_peak=np.abs(pitch[w]).max(), roll_peak=np.abs(roll[w]).max(),
        pitch_rate_peak=np.abs(np.gradient(pitch, dt))[w].max(),
        tilt_peak=float(ev.tilt_deg(np.asarray(log["gz"]))[w].max()),
        lift_pct=100.0 * up.any(1).mean(), air4_pct=100.0 * up.all(1).mean(),
        landings_hz=(up[:-1] & ~up[1:]).sum() / max(t[w][-1] - t[w][0], 1e-6),
        drift_m=float(np.hypot(log["px"][-1] - np.asarray(log["px"])[w][0], log["py"][-1] - np.asarray(log["py"])[w][0])),
        action_rate=np.abs(np.diff(np.asarray(log["actions"])[w], axis=0)).mean(),
    )
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--payloads", type=float, nargs="+", default=[10.0, 0.0])
    ap.add_argument("--jobs", type=int, default=14)
    ap.add_argument("--out", type=Path, default=HERE / "defects.csv")
    args = ap.parse_args()
    jobs = [(str(Path(c).resolve()), p, t[0]) for c in args.checkpoints for p in args.payloads for t in TESTS]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(run, jobs))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")  # relative_to(REPO) raised on a relative --out
