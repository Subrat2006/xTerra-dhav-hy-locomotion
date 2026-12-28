# Compare saved DHAV-1W policies on speed changes without changing training code.
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path('.')
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/xterra-audit-mpl')
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np
import torch
import mujoco
import eval_policy_dhav1w as ev
import _scene_builder as sb
from _scene_load import load_model

torch.set_num_threads(1)
OUT = ROOT / 'analysis' / 'policy_review_20261104'
OUT.mkdir(parents=True, exist_ok=True)
POLICIES = {
    'submission': ROOT / 'submission/final.pt',
    'stroke_5999': ROOT / 'logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-04_03-27-30_hs_stroke_20261104_032725/model_5999.pt',
}

def settled(t, v, target, start, stop, tol=0.15, hold=1.0):
    good = (np.abs(v - target) <= tol) & (t >= start) & (t < stop)
    count = max(1, round(hold / np.median(np.diff(t))))
    for i in np.flatnonzero(good):
        if i + count <= len(t) and good[i:i+count].all():
            return float(t[i] - start)
    return None

def step3(t):
    return (3.0 if 1.0 <= t < 9.0 else 0.0, 0.0, 0.0)

def step45(t):
    return (4.5 if 1.0 <= t < 9.0 else 0.0, 0.0, 0.0)

def ramp3(t):
    if t < 1.0:
        x = 0.0
    elif t < 9.0:
        x = min(3.0, 1.2 * (t - 1.0))
    else:
        x = max(0.0, 3.0 - 1.5 * (t - 9.0))
    return (x, 0.0, 0.0)

rows = []
for label, policy in POLICIES.items():
    rt = ev.build_runtime(label, str(policy), None, False,
                          actuator_args=argparse.Namespace(actuator_model='auto', actuator_report=False))
    ckpt = torch.load(policy, map_location='cpu', weights_only=False)
    print(label, 'curriculum:', ckpt.get('xt_curriculum'), flush=True)
    for payload in (0.0, 10.0):
        model = load_model(str(sb.resolve_scene('flat')), payload, 0.10)
        idx = ev.index_model(model)
        for name, fn, target in [('step3', step3, 3.0), ('step45', step45, 4.5), ('ramp3', ramp3, 3.0)]:
            log = ev.rollout(model, mujoco.MjData(model), rt, idx, (0,0,0), 13.0, cmd_fn=fn)
            stem = f'{label}_{int(payload)}kg_{name}'
            np.savez_compressed(OUT / f'{stem}.npz', **log)
            t, v = log['t'], log['vx']
            cruise = (t >= 6) & (t < 9)
            pitch = np.degrees(np.arcsin(np.clip(log['gx'], -1, 1)))
            tilt = np.degrees(np.arccos(np.clip(-log['gz'], -1, 1)))
            # Smooth over 0.10 s before differentiating; raw contact spikes are
            # not meaningful targets for a comfort/transition acceleration bound.
            n = 5
            smooth_v = np.convolve(v, np.ones(n)/n, mode='valid')
            a = np.diff(smooth_v) / rt.policy_dt
            row = dict(policy=label, payload_kg=payload, profile=name,
                       cruise_mean=float(v[cruise].mean()), cruise_std=float(v[cruise].std()),
                       cruise_rmse=float(np.sqrt(np.mean((v[cruise]-target)**2))),
                       accel_settle_s=settled(t,v,target,1,9),
                       brake_settle_s=settled(t,v,0,9,13),
                       overshoot_mps=float(max(0,v[(t>=1)&(t<9)].max()-target)),
                       peak_abs_accel_100ms=float(np.max(np.abs(a))),
                       max_tilt_deg=float(tilt.max()), peak_abs_pitch_deg=float(np.abs(pitch).max()),
                       fell_70deg=bool((tilt>70).any()),
                       min_height=float(log['pz'].min()))
            rows.append(row)
            print(json.dumps(row), flush=True)
(OUT/'metrics.json').write_text(json.dumps(rows, indent=2)+'\n')
with (OUT/'metrics.csv').open('w') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(3, 2, figsize=(13, 9), sharex=True, constrained_layout=True)
for col, payload in enumerate((0, 10)):
    for label, color in [('submission','#2364aa'), ('stroke_5999','#db6b22')]:
        raw = np.load(OUT/f'{label}_{payload}kg_step3.npz')
        ramp = np.load(OUT/f'{label}_{payload}kg_ramp3.npz')
        axs[0,col].plot(raw['t'],raw['vx'],color=color,label=f'{label}: step')
        axs[1,col].plot(ramp['t'],ramp['vx'],color=color,label=f'{label}: ramp')
        axs[2,col].plot(raw['t'],np.degrees(np.arcsin(np.clip(raw['gx'],-1,1))),color=color,label=label)
    axs[0,col].step(raw['t'],raw['cmd_vx'],where='post',color='black',ls='--',lw=1,label='command')
    axs[1,col].plot(ramp['t'],ramp['cmd_vx'],color='black',ls='--',lw=1,label='command')
    axs[0,col].set_title(f'{payload} kg rigid payload')
    for row in range(3):
        axs[row,col].grid(alpha=.2)
        axs[row,col].axvline(1,color='grey',alpha=.3)
        axs[row,col].axvline(9,color='grey',alpha=.3)
        axs[row,col].legend(fontsize=8,loc='best')
    axs[2,col].set_xlabel('Time (s)')
axs[0,0].set_ylabel('Speed with step command (m/s)')
axs[1,0].set_ylabel('Speed with ramp command (m/s)')
axs[2,0].set_ylabel('Pitch with step command (deg)')
fig.suptitle('Saved policy diagnostics · CPU MuJoCo · 50 Hz policy\nRamps are an external command experiment; no policy was retrained',fontsize=14)
fig.savefig(OUT/'velocity_transitions.png',dpi=160)
print('Artifacts:', OUT, flush=True)
