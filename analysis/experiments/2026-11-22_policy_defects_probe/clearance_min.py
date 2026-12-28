# Non-training probe: the smallest surface-to-surface gap between the wheels, and between a wheel or leg
# and the rest of the robot, over forward, sideways, turning, mixed, start and pushed rollouts.
# Flat evaluator scene, noise-free policy, gaps read every 5th physics step. Writes clearance.csv here.
# Usage (repo root): .venv/bin/python analysis/experiments/2026-11-22_policy_defects_probe/clearance_min.py CKPT...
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
PUSH_N, PUSH_S, PUSH_T = 250.0, 0.1, 4.0          # the task's side push

# name, payload kg, (vx, vy, wz) or a profile, sideways push direction (0 = none)
TESTS = (
    [(f"vx{v:g}", 10.0, (v, 0.0, 0.0), 0) for v in (1.0, 3.0, 5.0, 8.0)]
    + [("vx8_unloaded", 0.0, (8.0, 0.0, 0.0), 0),
       ("start0to6", 10.0, lambda t: (6.0 if t >= 1.0 else 0.0, 0.0, 0.0), 0),
       ("stop_from5", 10.0, lambda t: (5.0 if t < 5.0 else 0.0, 0.0, 0.0), 0)]
    + [(f"side{v:+g}", 10.0, (0.0, v, 0.0), 0) for v in (0.5, -0.5, 1.0, -1.0)]
    + [(f"turn{w:+g}", 10.0, (0.0, 0.0, w), 0) for w in (1.0, -1.0, 1.5, -1.5)]
    + [(f"mix{c[0]:g}_{c[1]:+g}_{c[2]:+g}", 10.0, c, 0) for c in (
        (2.0, 0.5, 1.0), (1.0, -0.5, -1.0), (2.0, 0.0, 1.0), (4.0, 0.0, 0.6), (5.0, 0.0, -0.6))]
    + [(f"push{d:+d}_at{v:g}", 10.0, (v, 0.0, 0.0), d) for v in (2.0, 4.0) for d in (1, -1)]
)
TEST = {t[0]: t for t in TESTS}
GROUPS = ("wheels_left_right", "wheels_same_side", "wheel_to_trunk", "wheel_to_other_leg", "leg_to_trunk")


def run(job):
    ckpt, name = job
    _, payload, cmd, push = TEST[name]
    import mujoco
    import torch
    torch.set_num_threads(1)
    import _scene_builder as sb
    import eval_policy_dhav1w as ev
    from _scene_load import VALIDATION_PAYLOAD_COM_Z, load_model

    rt = ev.build_runtime("probe", ckpt, None, False, None,
                          actuator_args=argparse.Namespace(actuator_model="auto", actuator_report=False))
    rt.spawn_yaw = 0.0
    model = load_model(str(sb.resolve_scene("flat")), payload, VALIDATION_PAYLOAD_COM_Z)
    idx = ev.index_model(model)
    geoms = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g): g for g in range(model.ngeom)}
    wheel = {leg: geoms[f"{leg}_wheel_collision"] for leg in LEGS}
    trunk = [g for n, g in geoms.items() if n and n.startswith("trunk")]
    links = {leg: [g for n, g in geoms.items() if n and n.startswith(leg) and ("thigh" in n or "calf" in n)] for leg in LEGS}
    pairs = {
        "wheels_left_right": [(wheel["FL"], wheel["FR"]), (wheel["RL"], wheel["RR"])],
        "wheels_same_side": [(wheel["FL"], wheel["RL"]), (wheel["FR"], wheel["RR"])],
        "wheel_to_trunk": [(wheel[a], g) for a in LEGS for g in trunk],
        "wheel_to_other_leg": [(wheel[a], g) for a in LEGS for b in LEGS if a != b for g in links[b] + [geoms[f"{b}_hip_collision"]]],
        "leg_to_trunk": [(g, t) for a in LEGS for g in links[a] for t in trunk],
    }
    low = {k: 1.0 for k in pairs}
    hits, count = [0], [0]

    def step(m, d, t):
        d.xfrc_applied[idx.base_id, :] = 0.0
        if push and PUSH_T <= t < PUSH_T + PUSH_S:
            d.xfrc_applied[idx.base_id, :3] = d.xmat[idx.base_id].reshape(3, 3) @ np.array([0.0, push * PUSH_N, 0.0])
        c = d.contact
        active = (c.dist <= 0) & (c.efc_address >= 0)
        hits[0] += bool(np.any((m.geom_bodyid[c.geom1[active]] != 0) & (m.geom_bodyid[c.geom2[active]] != 0)))
        count[0] += 1
        if count[0] % 5 == 0:
            for key, group in pairs.items():
                # mj_geomDistance returns a bogus 0 (rarely a negative) on about 3% of calls here, mostly for
                # box pairs; its positive readings change by millimetres per step. Real touching is counted
                # from the contact list above, so only positive readings are kept.
                gaps = [x for x in (mujoco.mj_geomDistance(m, d, a, b, 1.0, None) for a, b in group) if x > 0.0]
                low[key] = min([low[key], *gaps])

    label = Path(ckpt).parent.name.split("_", 2)[-1][:28] + "/" + Path(ckpt).stem
    row = {"checkpoint": label, "test": name}
    fn = cmd if callable(cmd) else None
    try:
        log = ev.rollout(model, mujoco.MjData(model), rt, idx, cmd(0.0) if fn else cmd, 8.0, cmd_fn=fn, perturb_fn=step)
    except ev.InvalidRollout as exc:
        return {**row, "fell": 1, "invalid": exc.status}
    fell = int(ev.tilted_over(log["gz"]) or bool((np.asarray(log["pz"]) < 0.15).any()))
    return {**row, "fell": fell, "invalid": "", "self_contact_steps": hits[0], **{k: round(v, 4) for k, v in low.items()}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--jobs", type=int, default=14)
    ap.add_argument("--out", type=Path, default=HERE / "clearance.csv")
    args = ap.parse_args()
    jobs = [(str(Path(c).resolve()), t[0]) for c in args.checkpoints for t in TESTS]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(run, jobs))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    names = list(dict.fromkeys(r["checkpoint"] for r in rows))
    print("smallest gap [m] over %d rollouts (and the rollout it happened in)" % len(TESTS))
    for n in names:
        mine = [r for r in rows if r["checkpoint"] == n]
        print(f"\n{n}: falls {sum(r['fell'] for r in mine)}, rollouts with self-contact "
              f"{sum(bool(r.get('self_contact_steps')) for r in mine)}")
        for g in GROUPS:
            worst = min((r for r in mine if g in r), key=lambda r: r[g])
            print(f"  {g:20s} {worst[g]:7.3f}   ({worst['test']})")
