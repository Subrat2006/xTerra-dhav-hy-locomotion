# Training on RunPod

How to train on a rented RunPod GPU with the same code and experiment folders as on the local RTX 4060. Nothing in the training code is RunPod-specific: the only additions are three helper scripts in `scripts/runpod/`.

| Script | Runs on | Does |
|---|---|---|
| `sync.sh push/pull IP PORT` | your machine | rsync the repo to the pod / pull `logs/` and `analysis/` back |
| `setup_pod.sh` | pod, once | builds `.venv` (Python 3.12, torch cu130, requirements.txt), checks the GPU |
| `train_experiment.sh EXP_DIR` | pod | runs an experiment's `train.sh` with the pod's repo path |

## Which GPU

The simulation runs on the GPU (MuJoCo-Warp), and the network is tiny, so a fast consumer card does the job. Datacenter cards (A100/H100) cost more without being faster here.

On-demand prices from runpod.io/pricing, updated 2026-11-04 (Community / Secure, $/h):

| GPU | VRAM | Community | Secure |
|---|---|---|---|
| RTX A5000 | 24 GB | 0.16 | 0.27 |
| RTX 3090 | 24 GB | 0.22 | 0.50 |
| RTX A6000 | 48 GB | 0.33 | 0.59 |
| **RTX 4090** | 24 GB | **0.34** | 0.89 |
| A40 | 48 GB | 0.35 | 0.59 |
| L4 | 24 GB | 0.44 | 0.59 |
| RTX 5090 | 32 GB | 0.69 | 1.19 |
| L40S | 48 GB | 0.79 | 1.09 |

**Recommendation: RTX 4090, Community Cloud, about $0.34/h.** It's the fastest card here per dollar for this kind of simulation. A 3000-iteration run (about 3.8 h on the 4060) should cost roughly $1. A5000 and 3090 are cheaper per hour but slower, and the L4 is slower than a 4060. These speed comparisons are expectations, not measurements: run the 30-iteration check (step 4 below) and compare its seconds per iteration with the 4060's 4.5–5.1 s before committing to a long run.

## Steps

**1. Create the pod** in the RunPod console (Pods → Deploy):
- GPU: RTX 4090, **Community Cloud**, tick **public IP**. rsync needs the "SSH over exposed TCP" connection; the ssh.runpod.io proxy can't copy files.
- Template: any RunPod PyTorch image with CUDA 13.0 or newer. Filter CUDA ≥ 13.0 under Additional filters so the driver supports the torch build.
- Container disk 30 GB, volume 30 GB at `/workspace`.
- Add your SSH public key under Settings → SSH Public Keys first (`cat ~/.ssh/id_ed25519.pub`).

Under Connect, note the public IP and the port mapped to 22, e.g. `ssh root@<IP> -p <PORT>`.

**2. Copy the repo** (from `xterra/` on your machine):
```bash
scripts/runpod/sync.sh push <IP> <PORT>
```

**3. Set up the pod** (once; the venv lives on `/workspace` and survives a stop, but apt packages such as `libegl1` do not; `train_experiment.sh` reinstalls them if missing, otherwise training fails with `AttributeError: 'NoneType' object has no attribute 'eglQueryString'`):
```bash
ssh root@<IP> -p <PORT>
cd /workspace/xterra && bash scripts/runpod/setup_pod.sh
.venv/bin/python -m unittest tests.test_stability
```

**4. Create and train an experiment**: same `experiment.py` as locally. The pod has 24 GB, so you can use 4096 envs instead of 1024. That changes the batch size, so it's recorded in the experiment folder and isn't directly comparable with 1024-env runs.
```bash
# on the pod
.venv/bin/python scripts/experiment.py new sprint_v1_pod --stage sprint --keep-cap --envs 4096 \
  --goal "..." --changes "..."
bash scripts/runpod/train_experiment.sh analysis/experiments/<date>_sprint_v1_pod
tail -f logs/him_rsl_rl/mjlab/dhav1w/phase1/sprint_v1_pod_*.stdout.log
```
For the throughput check, first do a 30-iteration experiment (`--iters 30`).

**5. Bring results home and analyse locally** (analysis runs on CPU):
```bash
scripts/runpod/sync.sh pull <IP> <PORT>
.venv/bin/python scripts/experiment.py analyze analysis/experiments/<date>_sprint_v1_pod
```
Pull as often as you like during training. It only adds files.

**6. Stop the pod** when training ends (console → Stop): a stopped pod bills only for the volume. Terminate it once the results are pulled.

## A long run: resume and scoring

- **Resume:** an experiment's `train.sh` always warm-starts. To continue a run the pod cut short, use `scripts/train_hs_dhav1w.sh ... --resume true --load_run <run folder> --checkpoint model_N.pt` with `MAX_ITER` set to the iterations still missing. The speed cap and terrain levels are restored (tested 2026-11-26). The resumed run writes into a new folder with the same run name, so copy the older folder's `model_*.pt` into the newest one before scoring. A full worked example is in `analysis/experiments/2026-11-26_agile_wide_v1/README.md`.
- **Scoring:** `EVERY=100 bash scripts/score_experiment.sh <folder>` scores the checkpoints at multiples of 100 plus the last three, instead of every checkpoint. It needs only the CPU, so pull first, stop the pod, and score on your machine.

## A batch of runs

`scripts/runpod/run_batch.sh` trains a list of experiment folders one after another and scores them. The folders are created on your machine first (`experiment.py new`), so the pod only runs them. Set `IP` and `PORT` to the pod's address.

**On your machine** (from `xterra/`): copy the code, then the start checkpoints. `sync.sh` leaves `logs/` out, so each warm-start file is copied by hand to the same path.
```bash
scripts/runpod/sync.sh push $IP $PORT
L=logs/him_rsl_rl/mjlab/highspeed/phase1
for F in $L/2026-11-15_17-30-03_polish_dr_check_20261113_212134/model_75.pt $L/2026-11-23_10-40-58_agile_v1_20261123_023751/model_150.pt; do
  ssh -p $PORT root@$IP "mkdir -p /workspace/xterra/$(dirname $F)" && scp -P $PORT $F root@$IP:/workspace/xterra/$F
done
```

**On the pod:** training in one tmux window, scoring in a second one. Training uses the GPU and scoring the CPU, so they run side by side.
```bash
cd /workspace/xterra
tmux new -s train
bash scripts/runpod/run_batch.sh train analysis/experiments/2026-11-25_spd_* analysis/experiments/2026-11-25_keep_*
# Ctrl+B then D leaves it running. Second window:
tmux new -s score
while true; do JOBS=14 bash scripts/runpod/run_batch.sh score analysis/experiments/2026-11-25_spd_* analysis/experiments/2026-11-25_keep_*; sleep 300; done
```
- `JOBS` is the number of CPU cores the pod really gives you (the vCPU count in the console, minus two), not `nproc`.
- Both commands skip what is already done. After a pod restart, run the same commands again.
- A training run's output is in `logs/batch_<folder>.log`. Stop the scoring loop with Ctrl+C once every folder says "already scored".

**Back on your machine:**
```bash
scripts/runpod/sync.sh pull $IP $PORT
.venv/bin/python scripts/batch_table.py analysis/experiments/2026-11-25_spd_* analysis/experiments/2026-11-25_keep_*
```

## Notes
- **Where the API key fits.** Everything above works from the console without it. The key is for scripting pods, e.g. the `runpodctl` CLI (`runpodctl config --apiKey ...`, then `runpodctl stop pod <id>`). Keep the key in an environment variable or the CLI config, never in the repo. RunPod's REST API v1 is retired on 2026-11-15, so any pod-automation script should target v2.
- **MuJoCo version.** Locally we have a MuJoCo dev build (3.10.1.dev), while the pod gets the public 3.10.0. Expect tiny numeric differences; evaluate pod checkpoints locally, the same way as local ones.
- **Code changes.** If you change code locally, run `sync.sh push` again before the next run. Push doesn't delete anything on the pod.
- **Community Cloud.** These pods can occasionally be reclaimed or fail. Checkpoints land every 100 iterations, so pull regularly.
