# Non-training probe: how close do the same-side front and rear axles get while running?
# Two wheels of radius 0.086 m in one plane touch when their axles are 0.172 m apart.
# Flat evaluator scene, 10 kg, deterministic policy, 10 s per rollout; distance read every physics step.
# Usage (repo root): .venv/bin/python analysis/experiments/2026-11-19_wheel_clearance_probe/clearance_probe.py CKPT...
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "scripts"), str(REPO)]
CMDS = [(3.0, 0.0), (5.0, 0.0), (8.0, 0.0), (4.0, 0.5), (4.0, -0.5), (2.0, 1.0), (2.0, -1.0)]


def run(job):
    ckpt, (vx, wz) = job
    import mujoco
    import torch
    torch.set_num_threads(1)
    import _scene_builder as sb
    import eval_policy_dhav1w as ev
    from _scene_load import load_model
    rt = ev.build_runtime("probe", ckpt, None, False, None,
                          actuator_args=argparse.Namespace(actuator_model="auto", actuator_report=False))
    rt.spawn_yaw = 0.0
    model = load_model(str(sb.resolve_scene("flat")), 10.0, 0.14)
    sid = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{n}_axle") for n in ("FL", "FR", "RL", "RR")}
    d = {"L": [], "R": []}

    def record(m, data, t):
        for s in "LR":
            d[s].append(np.linalg.norm(data.site_xpos[sid["F" + s]] - data.site_xpos[sid["R" + s]]))

    log = ev.rollout(model, mujoco.MjData(model), rt, ev.index_model(model), (vx, 0.0, wz), 10.0, perturb_fn=record)
    fell = ev.tilted_over(log["gz"]) or bool((log["pz"] < 0.15).any())
    return Path(ckpt).parent.name[-40:] + "/" + Path(ckpt).stem, vx, wz, {s: np.array(v) for s, v in d.items()}, fell


if __name__ == "__main__":
    jobs = [(str(Path(c).resolve()), cmd) for c in sys.argv[1:] for cmd in CMDS]
    with ProcessPoolExecutor(14) as pool:
        for name, vx, wz, d, fell in pool.map(run, jobs):
            print(f"{name} vx {vx:.0f} wz {wz:+.1f}: " + "  ".join(
                f"{s} min {v.min():.3f} p1 {np.percentile(v, 1):.3f} p5 {np.percentile(v, 5):.3f} med {np.median(v):.3f}"
                for s, v in d.items()) + f"  fell={fell}", flush=True)
