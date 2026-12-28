"""Hardware-plausibility check: run each policy on flat ground with 10 kg in the evaluator model and report the gait signals that matter on the real robot."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "scripts"), str(REPO)]
import mujoco  # noqa: E402

import _scene_builder as sb  # noqa: E402
import eval_policy_dhav1w as ev  # noqa: E402
import sim2sim_mujoco_dhav1w as drv  # noqa: E402
from _contacts import ContactProbe  # noqa: E402
from _scene_load import VALIDATION_PAYLOAD_COM_Z, VALIDATION_PAYLOAD_KG, load_model  # noqa: E402
from scorecard_dhav1w import _fell, _gait  # noqa: E402
from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import HIP_NO_LOAD_SPEED, KNEE_NO_LOAD_SPEED  # noqa: E402

LEG = ev.LEG_COLS                      # hip, thigh, calf per leg
NO_LOAD = np.array([HIP_NO_LOAD_SPEED, HIP_NO_LOAD_SPEED, KNEE_NO_LOAD_SPEED] * 4)
EFFORT = np.array([40.0, 40.0, 80.0] * 4)  # deploy.yaml effort_limit, legs only
WEIGHT_N = 9.81 * (22.91 + VALIDATION_PAYLOAD_KG)


def hf_share(x, dt, cut_hz=5.0):
    """Share of signal power above cut_hz, mean over columns (0 = smooth, 1 = all jitter)."""
    x = x - x.mean(axis=0)
    p = np.abs(np.fft.rfft(x, axis=0)) ** 2
    f = np.fft.rfftfreq(len(x), dt)
    tot = p.sum(axis=0)
    return float(np.mean(p[f > cut_hz].sum(axis=0) / np.where(tot > 0, tot, 1)))


def check(path, cmd, dur=10.0, t0=5.0):
    import argparse as ap
    rt = ev.build_runtime(Path(path).stem, path, None, False, None,
                          actuator_args=ap.Namespace(actuator_model="auto", actuator_report=False))
    rt.spawn_yaw = 0.0
    model = load_model(str(sb.resolve_scene("flat")), VALIDATION_PAYLOAD_KG, VALIDATION_PAYLOAD_COM_Z)
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    log = ev.rollout(model, data, rt, idx, (cmd, 0.0, 0.0), dur,
                     probe=ContactProbe(model, drv.FOOT_GEOM_NAMES, None))
    w = log["t"] >= t0
    qd = np.abs(log["jvel"][w][:, LEG]) / NO_LOAD
    tau = np.abs(log["tau"][w][:, LEG]) / EFFORT
    act = log["actions"][w][:, LEG]
    return dict(
        policy=Path(path).parent.name[-22:] + "/" + Path(path).stem, cmd=cmd,
        fell=_fell(log), vx=float(np.mean(log["vx"][w])),
        **{k: round(float(v), 2) for k, v in _gait(log, t0).items()},
        leg_speed_max=round(float(qd.max()), 2),            # 1.0 = motor no-load speed
        leg_speed_over85_pct=round(100 * float((qd > 0.85).mean()), 1),
        leg_torque_sat_pct=round(100 * float((tau > 0.95).mean()), 1),
        action_rate=round(float(np.abs(np.diff(act, axis=0)).mean()), 3),  # mean |Δa| per 20 ms tick
        action_hf_share=round(hf_share(act, rt.policy_dt), 2),
        impact_peak_bw=round(float(np.nanmax(log["grf_foot_max"][w]) / WEIGHT_N), 2),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("policies", nargs="+")
    p.add_argument("--cmds", type=float, nargs="+", default=[3.0, 4.5])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows = [check(pol, c) for pol in a.policies for c in a.cmds]
    with a.out.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
