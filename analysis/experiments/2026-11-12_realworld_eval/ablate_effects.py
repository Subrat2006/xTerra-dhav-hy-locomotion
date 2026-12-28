"""Ablation of eval_realworld.py: switch off one real-world effect at a time and see what it costs one checkpoint in the steered 100 m dash."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "scripts"), str(REPO)]
import eval_realworld as rw  # noqa: E402

ORIG_BUILD, ORIG_ROBOT, ORIG_HEIGHTS = rw.robot_build, rw.robot_build, rw.pitch_heights


def _exact_robot(seed, rt, keep=()):
    out, info = ORIG_ROBOT(seed, rt)
    if "motors" not in keep:
        out.actuator = rt.actuator
    if "gains" not in keep:
        out.kp, out.kd = rt.kp, rt.kd
    if "latency" not in keep:
        info["latency_s"] = 0.0
    return out, info


VARIANTS = {
    "all_effects": {},
    "no_sensor_errors": {"sensors": False},
    "no_latency": {"robot_keep": ("motors", "gains")},
    "no_motor_weakness": {"robot_keep": ("gains", "latency")},
    "no_gain_errors": {"robot_keep": ("motors", "latency")},
    "flat_pitch": {"flat": True},
    "only_pitch_and_payload": {"sensors": False, "robot_keep": ()},
}


def job(args):
    variant, ckpt, seed, trial = args
    v = VARIANTS[variant]
    if "robot_keep" in v:
        rw.robot_build = lambda s, rt: _exact_robot(s, rt, v["robot_keep"])
    if v.get("sensors") is False:
        rw.Sensors = lambda seed: (lambda jp, jv, g, w, t: (jp, jv, g, w))
    if v.get("flat"):
        rw.pitch_heights = lambda rng, x, y: np.zeros((len(y), len(x)))
    row = rw.run((ckpt, seed, trial))
    return dict(variant=variant, seed=seed, status=row["status"], progress_m=row["progress_m"],
                time_100m_s=row["time_100m_s"], peak_tilt_deg=row["peak_tilt_deg"],
                leg_torque_sat_pct=row["leg_torque_sat_pct"], impact_p99_bw=row["impact_p99_bw"])


if __name__ == "__main__":
    ckpt = str(Path(sys.argv[1]).resolve())
    trial = next(t for t in rw.TRIALS if t.name == "dash_steered@6")
    jobs = [(v, ckpt, s, trial) for v in VARIANTS for s in (101, 102, 103, 104, 105)]
    with ProcessPoolExecutor(14, max_tasks_per_child=1) as pool:   # fresh process per job: patches don't leak
        rows = list(pool.map(job, jobs))
    out = Path(__file__).with_name("ablate_effects.csv")
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for v in VARIANTS:
        rs = [r for r in rows if r["variant"] == v]
        t = [r["time_100m_s"] for r in rs if r["time_100m_s"]]
        print(f"{v:24s} finished {sum(r['status'] == 'finished' for r in rs)}/{len(rs)}  "
              f"median 100 m {np.median(t) if t else float('nan'):.2f} s  "
              f"torque sat {np.mean([r['leg_torque_sat_pct'] for r in rs]):.1f}%  "
              f"impact p99 {np.median([r['impact_p99_bw'] for r in rs]):.2f} BW  "
              f"statuses {[r['status'][:6] for r in rs]}")
