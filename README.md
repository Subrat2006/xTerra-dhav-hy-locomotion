<!-- Repository README: my part in the project first, then the team's results, layout and how to reproduce. -->
# High-speed locomotion for a wheeled quadruped

My work on a team project for the xTerra Robotics problem statement of Inter IIT Tech Meet 15.0:
blind reinforcement-learning locomotion for DHAV-Hy, a four-legged robot with a powered wheel on
each foot, trained in MuJoCo (mjlab) with PPO.

![Simulation frames: sprint, airborne phase, side-step, 15 degree climb](docs/images/sim_frames.jpg)

## My part

| What I worked on | Where to look |
|---|---|
| **Simulation environments** in mjlab for blind locomotion of DHAV-Hy | [`config/dhav1w/`](xterra_loco/mjlab/tasks/velocity/config/dhav1w), [`terrains/`](xterra_loco/mjlab/terrains) |
| **Actuator torque-speed modelling** to narrow the sim-to-real gap: the bench-measured leg motor curve and the slower hardware wheel | [`bench_motor.py`](xterra_loco/mjlab/tasks/velocity/mdp/bench_motor.py), [`domain_randomization.py`](xterra_loco/mjlab/tasks/velocity/mdp/domain_randomization.py) |
| **Quantization** of a policy (CaT v13, a candidate we did not submit): mixed 16-bit and 8-bit weights took the file from 8.78 to 0.49 MB and changed actions by 0.075%, with a 39% longer stopping distance | Appendix A10 of the [report](report/technical_report.pdf) |
| **On-device inference** on a Raspberry Pi 4B, with the policy and simulator running together | [`docs/raspberry_pi/`](docs/raspberry_pi/README.md) |

## The team's final policy

The submitted **RK policy** is one small network (360 → 512 → 256 → 128 → 16, 351,120 parameters,
50 Hz) distilled from three frozen teachers while PPO keeps optimizing the task reward: an agile
policy for slow driving, side-steps, turns and slopes, a mid-speed policy tuned on the hardware
wheel, and a sprint policy. A gate on the requested and the true speed picks the teacher. The
wheels stop helping at about 2.9 m/s (34 rad/s on the hardware wheel); beyond that the legs have to push.

![Training architecture](docs/images/team_arch.png)

## Team results

In simulation, on the 34 rad/s hardware wheel. **Nothing here has been validated on the real robot.**

| Test | Result |
|---|---|
| Top speed, 10 kg / unloaded | 5.08 / 6.11 m/s |
| Side-step (1.0 m/s asked) / turn on the spot (1.5 rad/s asked) | 0.91 m/s / 1.28 rad/s |
| 105 realistic trials (uneven turf, randomized robots) | 1 fall |
| Pushes in those trials | 15 of 15 survived |
| 15° slope, 10 kg, 3 m/s asked | climbs at 2.11 m/s |
| 25° slope, grip 0.6, 9 to 11 kg | no fall in 18 runs |
| Cost of transport at 3 m/s, 10 kg | 0.61 (0.35 on the model's standard 40 rad/s wheel) |
| On a Raspberry Pi 4B, policy and simulator together | 26 of 29 tests passed, no fall ([details](docs/raspberry_pi/README.md)) |

Known limitations are in [`submission/MODEL_CARD.md`](submission/MODEL_CARD.md), the raw results in
[`logs/evaluation/`](logs/evaluation). Every policy we built, on the standard 40 rad/s wheel:

![Top speed, training noise and falls of every policy](docs/images/fig_models.png)

## What is where

| Path | Contents |
|---|---|
| [`report/technical_report.pdf`](report/technical_report.pdf) | The full technical report. LaTeX sources in `report/source/`. |
| [`presentation/`](presentation) | The novelty talk: PDF, and an HTML deck that runs offline in a browser. |
| [`submission/`](submission) | The final policy: `final.pt`, `deploy.yaml`, `agent.yaml`, model card. |
| [`xterra_loco/`](xterra_loco) | Robot model, environment, rewards, curricula, randomization, terrains, PPO with the teacher pull (`mjlab/rl/ppo.py`). |
| [`scripts/`](scripts) | Training, evaluation and simulation entry points. |
| [`tests/`](tests) | Unit tests. |
| [`analysis/experiments/`](analysis/experiments/INDEX.md) | One record per experiment, failed ones included: goal, command, results, conclusion. |
| [`logs/`](logs/README.md) | Full logs and checkpoints of the 10 stages behind `final.pt`; figures and a table for the other runs. |
| [`other_methods/`](other_methods/README.md) | Approaches we did not submit: constraints as terminations, FastTD3 and FastSAC, pruned wide actors. |
| [`docs/`](docs) | Notes and paper reviews (`research/`), stability studies (`studies/`), the [Raspberry Pi 4B tests](docs/raspberry_pi/README.md) of five policies (`raspberry_pi/`), cloud GPU guide (`runpod.md`), the organizers' guide (`starter_guide.md`). |

Older notes sometimes cite `CLAUDE.md`, the team's internal working log; it is not part of this repository.

## Setup

Python 3.12. Install torch from the [PyTorch index](https://pytorch.org/get-started/locally/) for your CUDA version.

```bash
pip install -e .
pip install -r requirements.txt
python -m unittest discover -s tests -p "test_*.py"
```

On a Raspberry Pi, use the shorter CPU-only setup in [`docs/raspberry_pi/`](docs/raspberry_pi/README.md#repeat-the-runs).

## Evaluate the final policy

All on the CPU. Times are for 8 cores.

```bash
# the organizers' sanity check (about 5-7 min)
scripts/eval_hs_dhav1w.sh submission/final.pt

# speed with and without 10 kg, side-step, turn, CoT, pushes, on the hardware wheel (about 5 min)
XTERRA_WHEEL_TOP_SPEED=34 python scripts/scorecard_dhav1w.py submission/final.pt --top-cmd 8 --payload-kg 10 --jobs 8 --csv scorecard.csv

# 105 realistic trials: days 101-105, then days 106-115 (about 20 min)
XTERRA_WHEEL_TOP_SPEED=34 python scripts/eval_realworld.py submission/final.pt --out realworld.csv --jobs 8
XTERRA_WHEEL_TOP_SPEED=34 python scripts/eval_realworld.py submission/final.pt --seeds $(seq 106 115) --out realworld_days106-115.csv --jobs 8
```

`XTERRA_WHEEL_TOP_SPEED=34` gives the simulated wheel the hardware's top speed (33-35 rad/s)
instead of the model's 40 rad/s. Our results for these commands are in `logs/evaluation/`.

## Reproduce final.pt

`final.pt` comes from 10 training stages. Each stage warm-starts from a checkpoint of an
earlier stage, and from stage 6 on the policy is also pulled toward frozen teachers. Every
checkpoint a stage needs is in `logs/main_lineage/`, so any stage can be re-run on its own.
The last stage alone reproduces `final.pt` from the shipped stage-9 checkpoint and teachers.

Each command writes its run to `logs/him_rsl_rl/mjlab/highspeed/<highspeed|phase1>/<date>_<RUN_NAME>/`.
Add `FOREGROUND=1` in front to watch it. Stages 6 to 10 take about 6 s per iteration at 1024
envs on a laptop RTX 4060 (under 6 GB), so about 50 min per 500 iterations. Stages 2, 3 and 5
ran at 4096 envs on rented cloud GPUs (`docs/runpod.md`).

```bash
L=logs/main_lineage
SPRINT=$L/2026-11-11_19-01-25_sprint_v2_20261111_012006
AGILE=$L/2026-11-23_10-40-58_agile_v1_20261123_023751
TS16=$L/2026-12-02_20-13-24_ts_16_split6_side1_20261203_012623
FT27=$L/2026-12-03_15-15-03_ft_27_slow_wheel_ts16_20261203_151022
FT29=$L/2026-12-03_17-14-19_ft_29_slow_wheel_pull1_20261203_171001
FT31=$L/2026-12-03_20-44-39_ft_31_three_teachers_20261203_202851
# settings shared by stages 6-10
COMMON="--training_stage agile --seed 41 --warm_start_keep_cap --reward_param wheel_placement.free_z=0.04 \
  --ramp_fraction 0.15 --reward_weight no_command_motion=-0.02 --reward_weight mean_tracking=-2.0 \
  --reward_param mean_tracking.vx_scale=0.25 --reward_weight forward_wobble=-2.0 --reward_weight fast_pay=4.0 \
  --fast_from 6.0 --fast_speed 4.0 --fast_teacher $SPRINT/model_1998.pt --fast_off torque_headroom \
  --max_std 0.25 --entropy_coef 0 --omni_vy 0.2 1.0"

# stage 2, field_v1 (keep model_1300)
TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Field NUM_ENVS=4096 MAX_ITER=3000 RUN_NAME=field_v1 scripts/train_hs_dhav1w.sh \
  --seed 41 --warm_start $L/2026-11-03_18-26-32_hs_scratch_20261103_182628/model_5099.pt --warm_start_keep_cap
# stage 3, sprint_v2 (keep model_1600 and model_1998)
NUM_ENVS=4096 MAX_ITER=2000 RUN_NAME=sprint_v2 scripts/train_hs_dhav1w.sh --training_stage sprint --seed 41 \
  --warm_start $L/2026-11-06_14-31-34_field_v1_20261106_142108/model_1300.pt --warm_start_keep_cap
# stage 4, polish_dr (keep model_75)
NUM_ENVS=1024 MAX_ITER=150 RUN_NAME=polish_dr scripts/train_hs_dhav1w.sh --training_stage polish_dr --seed 41 \
  --warm_start $SPRINT/model_1600.pt --warm_start_keep_cap --save_interval 25
# stage 5, agile_v1 (keep model_150)
NUM_ENVS=4096 MAX_ITER=1000 RUN_NAME=agile_v1 scripts/train_hs_dhav1w.sh --training_stage agile --seed 41 \
  --warm_start $L/2026-11-15_17-30-03_polish_dr_check_20261113_212134/model_75.pt --warm_start_keep_cap --save_interval 50
# stage 6, ts_16 (keep model_999): noise capped at 0.25, pull toward its start and the sprint teacher
NUM_ENVS=1024 MAX_ITER=1000 RUN_NAME=ts_16 scripts/train_hs_dhav1w.sh $COMMON \
  --warm_start $AGILE/model_150.pt --save_interval 50 --anchor_coef 1.0 --max_std_fall 300
# stage 7, ft_27 (keep model_499, the mid-speed teacher): the hardware wheel, weak pull
NUM_ENVS=1024 MAX_ITER=500 RUN_NAME=ft_27 scripts/train_hs_dhav1w.sh $COMMON --warm_start $TS16/model_999.pt \
  --save_interval 100 --anchor_coef 0.1 --distill_from $AGILE/model_150.pt --wheel_top_speed 33 35 --wheel_top_speed_fall 300
# stage 8, ft_29 (keep model_499): as stage 7 with the full pull
NUM_ENVS=1024 MAX_ITER=500 RUN_NAME=ft_29 scripts/train_hs_dhav1w.sh $COMMON --warm_start $TS16/model_999.pt \
  --save_interval 100 --anchor_coef 1.0 --distill_from $AGILE/model_150.pt --wheel_top_speed 33 35 --wheel_top_speed_fall 300
# stage 9, ft_31 (keep model_499): three teachers
NUM_ENVS=1024 MAX_ITER=500 RUN_NAME=ft_31 scripts/train_hs_dhav1w.sh $COMMON --warm_start $FT29/model_499.pt \
  --save_interval 100 --anchor_coef 1.0 --distill_from $AGILE/model_150.pt --wheel_top_speed 33 35 --wheel_top_speed_fall 0 \
  --mid_teacher $FT27/model_499.pt --mid_from 2.5 --mid_speed 2.6
# stage 10, ft_32: model_499 is final.pt
NUM_ENVS=1024 MAX_ITER=500 RUN_NAME=ft_32 scripts/train_hs_dhav1w.sh $COMMON --warm_start $FT31/model_499.pt \
  --save_interval 100 --anchor_coef 1.0 --distill_from $AGILE/model_150.pt --wheel_top_speed 33 35 --wheel_top_speed_fall 0 \
  --mid_teacher $FT27/model_499.pt --mid_from 2.5 --mid_speed 2.6
```

Stage 1 (from scratch, seed 42, 1536 envs, 5100 iterations, resumed twice) and stages 2-5 were
trained in November on earlier versions of this code. Later changes, listed in their experiment
records, make a re-run of those stages today close to the original but not identical. Stages 6-10
use only flags and code that are in this repository. A re-run on other hardware will not match
the weights bit for bit. Judge it with the evaluation commands above.

Then copy the new checkpoint and its run's `params/deploy.yaml` and `params/agent.yaml` together,
as section 1 of `docs/starter_guide.md` describes.

## License and credits

This was team work (Team 9786). "My part" above lists my own areas; the final policy and its
results belong to the whole team.

The code is Apache-2.0 ([`LICENSE`](LICENSE)), built on the organizers' starter repository,
[mjlab](https://github.com/mujocolab/mjlab) and [rsl_rl](https://github.com/leggedrobotics/rsl_rl);
see [`licenses/`](licenses/README.md).

The robot description (MJCF, meshes, URDF) is by **xTerra Robotics** and is not Apache-2.0. Its own
license ([`LICENSE`](xterra_loco/mjlab/assets/dhav1w/LICENSE)) allows non-commercial research and education only.
