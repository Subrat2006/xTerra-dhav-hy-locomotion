#!/usr/bin/env python3
"""Score DHAV-1W checkpoints on one fixed test set and print a comparison table.

Every checkpoint gets the same deterministic tests in plain MuJoCo on the CPU,
with the deploy.yaml contract of ``eval_policy_dhav1w.py`` (whose rollout this
reuses), so the numbers are comparable between runs whose training rewards
differ. Tests, all on flat ground unless named:

* top speed: command ``--top-cmd`` m/s for 10 s; speed held over the last 4 s,
  plus the wheel lift pattern (is it skating or chattering?).
* top speed without payload: command 8 m/s for 12 s with the payload removed;
  the best 1 s average. This is the public leaderboard's number: it matched two
  submissions within 0.01 m/s (analysis/experiments/2026-11-17_leaderboard_proxy).
  Its rollout is left out of the joint-limit counts, so those stay comparable
  with earlier ``stability_v3`` rows.
* cruise: 3 m/s for 8 s; tracking error and cost of transport.
* accel / brake: 0 -> 3 m/s at t=1 s, back to 0 at t=6 s.
* yaw at speed: 2 m/s with wz = +-1 rad/s.
* lateral: vy = +-0.5 m/s.
* sideways and yaw speed (added 2026-11-22), measured like the forward top speed: a
  1.0 m/s sideways request and a 1.5 rad/s turn-on-the-spot request, both ways, with
  the payload and without it; the speed held over the last 4 s of 8 s, in the requested
  direction, averaged over the two ways.
* mixed requests (added 2026-11-22): seven (vx, vy, wz) requests that combine forward,
  sideways and yaw; the mean linear and yaw tracking error after 3 s.
  These two blocks stay out of ``falls`` and of the joint-limit counts (their falls are in
  ``agile_falls``), so every older ``stability_v4`` column keeps its meaning.
* push: a sideways shove at 2 m/s (a 0.1 s force worth 1.0 and 1.5 m/s of
  base speed, both sides); survival and recovery time.
* terrain: 6 cm uneven field at 1.5 m/s, 8 cm stairs at 1.0 m/s.

Over every test it also counts joint-limit violations: ticks where a leg joint
is outside its range or a joint exceeds its speed limit (19.03 rad/s hip and
thigh, 9.52 knee, 45 wheel: the motor's no-load speed; 40 rad/s is only where a
free wheel settles, and faster policies pass it on purpose).

Every test but the no-payload one carries the shared validation payload (10 kg,
14 cm above the base, ``_scene_load.VALIDATION_PAYLOAD_*``) unless
``--payload-kg`` says otherwise. A
test counts as a fall when the base tilts 70 degrees on any tick or sits below
0.15 m (``eval_policy_dhav1w.tilted_over``).

    .venv/bin/python scripts/scorecard_dhav1w.py submission/final.pt \\
        logs/him_rsl_rl/mjlab/highspeed/phase1/<run>/model_3000.pt
    .venv/bin/python scripts/scorecard_dhav1w.py logs/.../<run> --jobs 3

A run directory means its newest ``model_*.pt``. Results are printed as a
table and merged into ``analysis/scorecard/scorecard.csv`` (one row per
checkpoint; rerunning a checkpoint replaces its row).
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

_SCRIPT_DIR = Path(__file__).resolve().parent
# Repo root first, so xterra_loco comes from this checkout (see eval_policy_dhav1w.py).
sys.path.insert(0, str(_SCRIPT_DIR.parent))
sys.path.insert(0, str(_SCRIPT_DIR))

import numpy as np  # noqa: E402

from _scene_load import VALIDATION_PAYLOAD_COM_Z, VALIDATION_PAYLOAD_KG  # noqa: E402
from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import (  # noqa: E402
    HIP_NO_LOAD_SPEED as HIP_SPEED,
    KNEE_NO_LOAD_SPEED as KNEE_SPEED,
    WHEEL_NO_LOAD_SPEED as WHEEL_SPEED,
)

SUITE_VERSION = "stability_v4"   # strict numerical validity and signed lateral response
G = 9.81
CONTACT_N = 5.0          # wheel normal force above this counts as ground contact [N]
POS_MARGIN = 0.01        # rad inside the joint range still counts as inside
DIAGONALS = ((0, 3), (1, 2))   # FL+RR, FR+RL in FOOT_GEOM_NAMES order
EMPTY_CMD = 8.0          # forward request of the no-payload (leaderboard) speed test [m/s]
SIDE_CMD = 1.0           # sideways request of the sideways speed test [m/s]
TURN_CMD = 1.5           # yaw request of the turn-on-the-spot speed test [rad/s]
MIXED_CMDS = ((1.0, 0.5, 0.0), (2.0, 0.0, 1.0), (2.0, 0.5, 1.0), (1.0, -0.5, -1.0),
              (0.0, 0.5, 0.5), (3.0, 0.3, 0.5), (4.0, 0.0, 0.6))   # (vx m/s, vy m/s, wz rad/s)

COLUMNS = [
    # key, header, format, better ("hi" / "lo" / None)
    ("top_speed", "top v m/s", "{:.2f}", "hi"),
    ("top_speed_empty", "v 0kg", "{:.2f}", "hi"),
    ("top_vy", "top vy", "{:.2f}", "hi"),
    ("top_vy_empty", "vy 0kg", "{:.2f}", "hi"),
    ("top_wz", "top wz", "{:.2f}", "hi"),
    ("top_wz_empty", "wz 0kg", "{:.2f}", "hi"),
    ("mix_lin_err", "mix err", "{:.2f}", "lo"),
    ("mix_yaw_err", "mix yaw", "{:.2f}", "lo"),
    ("agile_falls", "ag falls", "{:d}", "lo"),
    ("cruise_err", "v@3 err", "{:.2f}", "lo"),
    ("cot", "CoT@3", "{:.2f}", "lo"),
    ("accel_s", "settle@3 s", "{:.2f}", "lo"),
    ("overshoot", "oversh", "{:.2f}", "lo"),
    ("brake_s", "brake s", "{:.2f}", "lo"),
    ("peak_accel", "peak acc", "{:.1f}", "lo"),
    ("peak_brake", "peak dec", "{:.1f}", "lo"),
    ("step_tilt_deg", "tilt deg", "{:.1f}", "lo"),
    ("yaw_err", "yaw err@2", "{:.2f}", "lo"),
    ("lat_err", "lat err", "{:.2f}", "lo"),
    ("push_ok", "push ok", "{}", "hi"),
    ("recover_s", "recov s", "{:.2f}", "lo"),
    ("terrain_ok", "terrain ok", "{}", "hi"),
    ("falls", "falls", "{:d}", "lo"),
    ("vel_viol_pct", "vel viol%", "{:.2f}", "lo"),
    ("pos_viol_pct", "pos viol%", "{:.2f}", "lo"),
    ("peak_leg_vel", "leg qd/lim", "{:.2f}", "lo"),
    ("lift_pct", "lift%", "{:.0f}", None),
    ("diag_lift_pct", "diag%", "{:.0f}", None),
    ("landings_hz", "land/s", "{:.1f}", None),
]


# --------------------------------------------------------------------------- #
# Test helpers.
# --------------------------------------------------------------------------- #
def _fell(log):
    """True if the base reached the 70-degree fall tilt or sat down."""
    import eval_policy_dhav1w as ev
    return ev.tilted_over(log["gz"]) or bool((log["pz"] < 0.15).any())


def _contacts(log):
    per = log["grf_per_foot"]
    return per > CONTACT_N if per.size else np.ones((len(log["t"]), 4), bool)


def _gait(log, t0):
    """Wheel lift pattern after ``t0``: % ticks with a wheel up, % of those
    where exactly one diagonal pair is up, and touch-downs per second."""
    c = _contacts(log)
    w = log["t"] >= t0
    c = c[w]
    if len(c) < 2:
        return dict(lift_pct=np.nan, diag_lift_pct=np.nan, landings_hz=np.nan)
    up = ~c
    any_up = up.any(axis=1)
    diag = np.zeros(len(c), bool)
    for a, b in DIAGONALS:
        other = [i for i in range(4) if i not in (a, b)]
        diag |= up[:, a] & up[:, b] & c[:, other[0]] & c[:, other[1]]
    landings = (up[:-1] & c[1:]).sum()
    dur = log["t"][w][-1] - log["t"][w][0]
    return dict(
        lift_pct=100.0 * any_up.mean(),
        diag_lift_pct=100.0 * diag[any_up].mean() if any_up.any() else 0.0,
        landings_hz=landings / dur if dur > 0 else np.nan,
    )


def _first_time(t, mask, after):
    idx = np.nonzero(mask & (t >= after))[0]
    return float(t[idx[0]]) if len(idx) else np.nan


# --------------------------------------------------------------------------- #
# One checkpoint.
# --------------------------------------------------------------------------- #
def score_checkpoint(path: str, opts: dict) -> dict:
    import eval_policy_dhav1w as ev

    try:
        return _score_checkpoint(path, opts)
    except ev.InvalidRollout as exc:
        return {"checkpoint": path, "status": exc.status, "invalid_reason": str(exc)}


def _score_checkpoint(path: str, opts: dict) -> dict:
    import torch
    torch.set_num_threads(1)
    import mujoco
    import eval_policy_dhav1w as ev
    import sim2sim_mujoco_dhav1w as drv
    import _scene_builder as sb
    from _scene_load import load_model
    from _contacts import ContactProbe

    actuator_args = argparse.Namespace(actuator_model="auto", actuator_report=False)
    rt = ev.build_runtime(Path(path).stem, path, None, False, None,
                          actuator_args=actuator_args)
    rt.spawn_yaw = 0.0

    scenes = {}

    def scene(name):
        if name not in scenes:
            tok = {"flat": "flat", "uneven": "uneven", "stairs": "stairs"}[name]
            model = load_model(str(sb.resolve_scene(tok)), opts["payload_kg"],
                               VALIDATION_PAYLOAD_COM_Z)
            scenes[name] = (model, mujoco.MjData(model), ev.index_model(model),
                            ContactProbe(model, drv.FOOT_GEOM_NAMES, None))
        return scenes[name]

    logs = []

    def run(name, cmd, dur, cmd_fn=None, perturb_fn=None):
        model, data, idx, probe = scene(name)
        log = ev.rollout(model, data, rt, idx, cmd, dur, probe=probe,
                         cmd_fn=cmd_fn, perturb_fn=perturb_fn)
        logs.append((name, log))
        return log, idx

    out = {"checkpoint": path, "status": "ok"}
    falls = 0

    # Top speed and gait.
    log, _ = run("flat", (opts["top_cmd"], 0.0, 0.0), 10.0)
    w = log["t"] >= 6.0
    fell = _fell(log)
    # Speed after a fall is tumbling, not running.
    out["top_speed"] = np.nan if fell else float(log["vx"][w].mean())
    out.update(_gait(log, 6.0))
    falls += fell

    # Top speed with the payload removed: the public leaderboard's measurement.
    empty = load_model(str(sb.resolve_scene("flat")), 0.0, VALIDATION_PAYLOAD_COM_Z)
    log = ev.rollout(empty, mujoco.MjData(empty), rt, ev.index_model(empty),
                     (EMPTY_CMD, 0.0, 0.0), 12.0)
    fell = _fell(log)
    win = int(round(1.0 / rt.policy_dt))
    out["top_speed_empty"] = np.nan if fell else float(
        np.convolve(log["vx"], np.ones(win) / win, "valid").max())
    falls += fell

    # Sideways and yaw speed, then mixed requests. Kept out of `falls` and `logs`.
    loaded = scene("flat")[0]
    agile_falls = 0

    def free_run(model, cmd):
        log = ev.rollout(model, mujoco.MjData(model), rt, ev.index_model(model), cmd, 8.0)
        return log, _fell(log)

    for key, column, axis in (("top_vy", "vy", 1), ("top_wz", "yaw", 2)):
        for suffix, model in (("", loaded), ("_empty", empty)):
            held = []
            for sign in (1.0, -1.0):
                cmd = [0.0, 0.0, 0.0]
                cmd[axis] = sign * (SIDE_CMD if axis == 1 else TURN_CMD)
                log, fell = free_run(model, tuple(cmd))
                agile_falls += fell
                held.append(np.nan if fell else sign * float(log[column][log["t"] >= 4.0].mean()))
            out[key + suffix] = float(np.mean(held))
    idx = ev.index_model(loaded)
    lin, yaw = [], []
    for cmd in MIXED_CMDS:
        log, fell = free_run(loaded, cmd)
        agile_falls += fell
        s = ev.summarize(log, cmd, idx.mass, idx.wheel_radius, rt.policy_dt, 3.0)
        lin.append(float(np.hypot(s["vx_err_rms"], s["vy_err_rms"])))
        yaw.append(s["yaw_err_rms"])
    out["mix_lin_err"], out["mix_yaw_err"] = float(np.mean(lin)), float(np.mean(yaw))
    out["agile_falls"] = int(agile_falls)

    # Cruise at 3 m/s.
    log, idx = run("flat", (3.0, 0.0, 0.0), 8.0)
    s = ev.summarize(log, (3.0, 0.0, 0.0), idx.mass, idx.wheel_radius,
                     rt.policy_dt, 3.0)
    out["cruise_err"] = s["vx_err_rms"]
    out["cot"] = s["cot"]
    out["cruise_vy"] = s["vy_mean"]
    out["cruise_vy_rmse"] = s["vy_err_rms"]
    falls += _fell(log)

    # Acceleration and braking.
    def profile(t):
        return (3.0 if 1.0 <= t < 9.0 else 0.0, 0.0, 0.0)

    log, _ = run("flat", (0.0, 0.0, 0.0), 14.0, cmd_fn=profile)
    t, vx = log["t"], log["vx"]
    # Never settling is the worst result, so it scores the whole window
    # (8 s to accelerate, 5 s to brake) instead of a blank that looks neutral.
    accel_s = ev.sustained_settling_time(t, vx, 3.0, 1.0, 9.0)
    brake_s = ev.sustained_settling_time(t, vx, 0.0, 9.0, 14.0)
    out["accel_s"] = 8.0 if np.isnan(accel_s) else accel_s
    out["brake_s"] = 5.0 if np.isnan(brake_s) else brake_s
    out["overshoot"] = float(max(0.0, vx[(t >= 1.0) & (t < 9.0)].max() - 3.0))
    out["accel_cross90_s"] = _first_time(t, vx >= 2.7, 1.0) - 1.0
    out["brake_cross_s"] = _first_time(t, np.abs(vx) < 0.3, 9.0) - 9.0
    cruise = (t >= 6.0) & (t < 9.0)
    out["cruise_bias"] = float((vx[cruise] - 3.0).mean())
    out["cruise_std"] = float(vx[cruise].std())
    out["reverse_excursion"] = float(max(0.0, -vx[t >= 9].min()))
    # How hard it lunges at a step request: 100 ms smoothed forward
    # acceleration, and the largest body tilt, over the whole profile.
    dt = float(np.median(np.diff(t)))
    smooth = np.convolve(vx, np.ones(5) / 5.0, mode="same")
    accel = np.gradient(smooth, dt)[2:-2]
    out["peak_accel"] = float(max(0.0, accel.max()))
    out["peak_brake"] = float(max(0.0, -accel.min()))
    out["step_tilt_deg"] = float(ev.tilt_deg(log["gz"]).max())
    falls += _fell(log)

    # Yaw at speed.
    errs = []
    for wz in (1.0, -1.0):
        log, idx = run("flat", (2.0, 0.0, wz), 8.0)
        s = ev.summarize(log, (2.0, 0.0, wz), idx.mass, idx.wheel_radius,
                         rt.policy_dt, 3.0)
        errs.append(s["yaw_err_rms"])
        falls += _fell(log)
    out["yaw_err"] = float(np.mean(errs))

    # Lateral.
    errs = []
    for vy in (0.5, -0.5):
        log, idx = run("flat", (0.0, vy, 0.0), 6.0)
        s = ev.summarize(log, (0.0, vy, 0.0), idx.mass, idx.wheel_radius,
                         rt.policy_dt, 2.5)
        side = "pos" if vy > 0 else "neg"
        out[f"lat_vy_{side}"] = s["vy_mean"]
        out[f"lat_rmse_{side}"] = s["vy_err_rms"]
        errs.append(s["vy_err_rms"])
        falls += _fell(log)
    out["lat_err"] = float(np.mean(errs))

    # Push recovery: a 0.1 s sideways force at t=4 s while cruising at 2 m/s.
    ok, rec = 0, []
    push_t, push_len = 4.0, 0.1
    pushes = [(dv, side) for dv in (1.0, 1.5) for side in (1.0, -1.0)]
    for dv, side in pushes:
        model, data, idx, _ = scene("flat")
        force = side * idx.mass * dv / push_len

        def shove(m, d, t, base=idx.base_id, f=force):
            d.xfrc_applied[base, :] = 0.0
            if push_t <= t < push_t + push_len:
                # Lateral in the body frame, applied in the world frame.
                R = d.xmat[base].reshape(3, 3)
                d.xfrc_applied[base, :3] = R @ np.array([0.0, f, 0.0])

        log, _ = run("flat", (2.0, 0.0, 0.0), 8.0, perturb_fn=shove)
        survived = not _fell(log)
        ok += survived
        falls += not survived
        if survived:
            t = log["t"]
            good = (np.abs(log["vy"]) < 0.25) & (np.abs(log["vx"] - 2.0) < 0.3)
            # Recovered = the first time it stays good for 0.5 s.
            after = t >= push_t + push_len
            n_hold = max(1, int(round(0.5 / rt.policy_dt)))
            rt_s = np.nan
            for i in np.nonzero(after)[0]:
                if good[i:i + n_hold].all() and i + n_hold <= len(t):
                    rt_s = float(t[i] - push_t)
                    break
            rec.append(rt_s)
    out["push_ok"] = f"{ok}/{len(pushes)}"
    # Worst case over the survived pushes; a push it never recovered from
    # makes it NaN. n_recovered says how many pushes settled at all.
    out["n_recovered"] = int(np.isfinite(rec).sum())
    out["recover_s"] = float(max(rec)) if rec and np.isfinite(rec).all() else np.nan

    # Terrain.
    ok = 0
    for name, cmd, dur in (("uneven", (1.5, 0.0, 0.0), 5.0),
                           ("stairs", (1.0, 0.0, 0.0), 8.0)):
        log, _ = run(name, cmd, dur)
        survived = not _fell(log)
        ok += survived
        falls += not survived
    out["terrain_ok"] = f"{ok}/2"
    out["falls"] = int(falls)

    # Joint limits over every tick of every test.
    names = drv.POLICY_JOINT_NAMES
    vlim = np.array([WHEEL_SPEED if "wheel" in n else
                     KNEE_SPEED if "calf" in n else HIP_SPEED for n in names])
    model = scene("flat")[0]
    lo, hi, limited = [], [], []
    for n in names:
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        limited.append(bool(model.jnt_limited[j]))
        lo.append(model.jnt_range[j][0]); hi.append(model.jnt_range[j][1])
    lo, hi, limited = np.array(lo), np.array(hi), np.array(limited)
    leg = np.array(["wheel" not in n for n in names])
    q = np.concatenate([lg["jpos"] for _, lg in logs])
    qd = np.concatenate([lg["jvel"] for _, lg in logs])
    vel_bad = (np.abs(qd) > vlim).any(axis=1)
    pos_bad = (limited & ((q < lo - POS_MARGIN) | (q > hi + POS_MARGIN))).any(axis=1)
    out["vel_viol_pct"] = 100.0 * vel_bad.mean()
    out["pos_viol_pct"] = 100.0 * pos_bad.mean()
    out["peak_leg_vel"] = float((np.abs(qd[:, leg]) / vlim[leg]).max())
    out["peak_wheel_vel"] = float((np.abs(qd[:, ~leg]) / vlim[~leg]).max())
    return out


# --------------------------------------------------------------------------- #
# Table and CSV.
# --------------------------------------------------------------------------- #
def _label(path: str) -> str:
    p = Path(path)
    run = p.parent.name
    m = re.match(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_(.*)", run)
    return f"{m.group(1) if m else run}/{p.stem}"


def _num(v):
    if isinstance(v, str) and "/" in v:
        a, b = v.split("/")
        return float(a) / float(b)
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def print_table(rows):
    heads = ["model", "status"] + [h for _, h, _, _ in COLUMNS]
    best = {}
    for key, _, _, better in COLUMNS:
        vals = [_num(r.get(key)) for r in rows]
        finite = [v for v in vals if np.isfinite(v)]
        if better and len(rows) > 1 and finite:
            best[key] = max(finite) if better == "hi" else min(finite)
    table = []
    for r in rows:
        line = [_label(r["checkpoint"]), r.get("status", "legacy")]
        for key, _, fmt, _ in COLUMNS:
            v = r.get(key)
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                cell = "-"
            else:
                cell = fmt.format(int(v) if fmt == "{:d}" else v)
                if key in best and np.isclose(_num(v), best[key]):
                    cell += "*"
            line.append(cell)
        table.append(line)
    widths = [max(len(x) for x in col) for col in zip(heads, *table)]
    fmt_row = lambda cells: "  ".join(c.rjust(w) if i else c.ljust(w)
                                      for i, (c, w) in enumerate(zip(cells, widths)))
    print(fmt_row(heads))
    print(fmt_row(["-" * w for w in widths]))
    for line in table:
        print(fmt_row(line))
    print("\n* = best in this table.  Lower is better except top v, v 0kg, top vy, vy 0kg, top wz, "
          "wz 0kg, push ok, terrain ok.  lift%/diag%/land/s describe the gait (see --help).")


def merge_csv(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = []
    if path.exists():
        with open(path, newline="") as f:
            keep = [r for r in csv.DictReader(f)]
    def identity(r):
        return (r["checkpoint"], float(r.get("payload_kg") or 0),
                float(r.get("top_cmd") or 4.5), r.get("suite_version", "legacy"))
    new = {identity(r) for r in rows}
    keep = [r for r in keep if identity(r) not in new]
    allrows = keep + rows
    keys = ["checkpoint"] + [k for k, *_ in COLUMNS] + ["peak_wheel_vel", "payload_kg", "top_cmd"]
    keys += sorted({k for row in allrows for k in row} - set(keys))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in allrows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v)
                        for k, v in r.items()})


def resolve(paths):
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            ckpts = sorted(p.glob("model_*.pt"),
                           key=lambda x: int(re.findall(r"\d+", x.stem)[-1]))
            if not ckpts:
                sys.exit(f"no model_*.pt in {p}")
            out.append(str(ckpts[-1]))
        elif p.is_file():
            out.append(str(p))
        else:
            sys.exit(f"no such checkpoint: {p}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policies", nargs="+", help=".pt checkpoints or run directories")
    ap.add_argument("--top-cmd", type=float, default=4.5,
                    help="Forward command for the top-speed test [m/s].")
    ap.add_argument("--payload-kg", type=float, default=VALIDATION_PAYLOAD_KG,
                    help="Payload carried in every test, 14 cm above the base "
                         f"(default {VALIDATION_PAYLOAD_KG:g} kg, as in field validation).")
    ap.add_argument("--jobs", type=int, default=1,
                    help="Checkpoints scored in parallel (one CPU core each).")
    ap.add_argument("--csv", default=str(_SCRIPT_DIR.parent / "analysis" / "scorecard"
                                         / "scorecard.csv"))
    args = ap.parse_args()

    paths = resolve(args.policies)
    opts = {"top_cmd": args.top_cmd, "payload_kg": args.payload_kg}
    print(f"[score] {len(paths)} checkpoint(s), top cmd {args.top_cmd:g} m/s, "
          f"payload {args.payload_kg:g} kg")
    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            rows = list(pool.map(score_checkpoint, paths, [opts] * len(paths)))
    else:
        rows = [score_checkpoint(p, opts) for p in paths]
    for r in rows:
        r.update(payload_kg=args.payload_kg, top_cmd=args.top_cmd, suite_version=SUITE_VERSION)

    print()
    print_table(rows)
    merge_csv(rows, Path(args.csv))
    print(f"\n[score] merged into {args.csv}")


if __name__ == "__main__":
    main()
