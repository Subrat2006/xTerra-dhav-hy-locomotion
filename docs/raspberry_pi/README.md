<!-- Raspberry Pi 4B tests: how our policies did there, the six reports, how to repeat the runs, and what was not measured. -->
# Our policies on a Raspberry Pi 4B

The policy has to run on Raspberry-Pi-class compute. We ran the final policy (the **RK policy**,
`submission/final.pt`) and the MuJoCo simulator together on a Raspberry Pi 4B, with the same test
scripts as on the laptop. It passed 26 of 29 tests and never fell. Everything here is simulation;
nothing was run on the robot.

The network is small: 351,120 numbers, 1.40 MB in 32-bit floats, one decision every 20 ms (50 Hz).
It ran as trained, without pruning or quantization.

## Results of the RK policy

With a 10 kg payload unless noted, and the wheel limited to the hardware's 34 rad/s.

| Test | Result |
|---|---|
| 3.44 and 5 m/s asked, 30 s, no payload | 3.46 and 5.04 m/s |
| Field trials (grass, damp grass, marble, low battery, rough course, two 250 N pushes) | 7 of 7 finished |
| 100 m on dry / damp grass, 4 m/s asked | 26.24 / 26.42 s |
| Unknown environment (weak motors, 12 to 25 ms delay, sensor noise, off-centre payload) | 11 of 14 finished |
| of these: steered, pushed and joystick runs | 8 of 8 |
| Median 100 m time / stopping distance there | 27.54 s / 6.24 m |
| Falls in any test | 0 |

The three misses are dashes that nobody steered; the robot drifted 4 m off its line after 61 to 88 m.
Six slow scenarios and the scorecard were run only on the model's standard wheel (about 40 rad/s):
6 of 6 passed, 4 of 4 pushes and 2 of 2 terrains survived, top speed 6.52 m/s unloaded and 5.41 m/s
with 10 kg. The weak point there is turning on the spot: 0.68 rad/s when asked for 1.0.

**The Pi gives the same answers as the laptop.** On the same 14 unknown-environment trials
(`logs/evaluation/realworld.csv`, days 101 and 102) the laptop also finished 11, missed the same three
unsteered dashes, and its nine 100 m times differ from the Pi's by at most 0.22 s.

## All policies on the same 21 trials

| Policy | Field, of 7 | Unknown, of 14 | Falls | Median 100 m | Test setup |
|---|---|---|---|---|---|
| **RK policy** | **7** | **11** | **0** | 27.54 s | its own files, 34 rad/s wheel |
| RK policy | 6 | 10 | 0 | 26.95 s | earlier scripts, standard wheel |
| Mid teacher (`ft_27` model_499) | 7 | 11 | 0 | 26.78 s | earlier scripts, standard wheel |
| Slow teacher (`agile_v1` model_150) | 5 | 13 | 0 | 26.38 s | earlier scripts, standard wheel |
| MoE student | 6 | 9 | 0 | 27.94 s | earlier scripts, standard wheel; its leg motors were about 22 % slower than in its training |
| CaT v14 | 4 | 8 | 2 | 27.46 s | earlier scripts, standard wheel |
| CaT v13 | 3 | 10 | 1 | 27.39 s | same trials, run on a laptop |

Only the first row uses the hardware wheel, so do not compare its times with the others. Each trial
ran only once per seed, so a difference of one or two trials is within chance.

## The reports

The reports use the code names the policies had at the time.

| Report | Name in the report | Policy | File in this repository |
|---|---|---|---|
| [`rk_policy_hardware_wheel.pdf`](rk_policy_hardware_wheel.pdf) (read this first) | `final.pt` | RK policy, `ft_32` model_499 | `submission/final.pt` |
| [`rk_policy_earlier_scripts.pdf`](rk_policy_earlier_scripts.pdf) | `final.pt` | the same policy | `submission/final.pt` |
| [`slow_teacher_vs_mid_teacher.pdf`](slow_teacher_vs_mid_teacher.pdf) | `better_boi` / `model_499` | slow teacher / mid teacher | `logs/main_lineage/`: `agile_v1` model_150 / `ft_27` model_499 |
| [`mid_teacher_vs_cat_v14.pdf`](mid_teacher_vs_cat_v14.pdf) | `model_499` / `kitkat14` | mid teacher / CaT v14 | `ft_27` model_499 / CaT v14 is not here |
| [`cat_v14_vs_cat_v13.pdf`](cat_v14_vs_cat_v13.pdf) | `kitkat14` / `kitkat13` | CaT v14 / CaT v13 | CaT v14 is not here / `other_methods/cat/policy/` |
| [`moe_student.pdf`](moe_student.pdf) | `moe_model_1999` | one wider network (360-1024-512-256-16) that copied three experts, without a reward | not here |

Two things to know when reading them:

- `rk_policy_earlier_scripts.pdf` says its test motors match the training. That holds for the legs, not
  for the wheels: the policy was trained on a 33 to 35 rad/s wheel and that run used about 40. It
  undershot fast requests there (4.35 m/s at 5 asked) but not on the hardware wheel (5.04 m/s).
- The mid teacher was run with the `deploy.yaml` of CaT v14, because its own file was not on the Pi.

## Repeat the runs

Raspberry Pi 4B, 64-bit Raspberry Pi OS, Python 3.13, a 5 V / 3 A supply. From the repository root:

```bash
python3 -m venv ~/xterra_env && source ~/xterra_env/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu        # we used 2.15.0
pip install mujoco==3.10.0 mjlab==1.5.3 numpy scipy matplotlib imageio pyyaml
export PYTHONPATH=. XTERRA_WHEEL_TOP_SPEED=34

# one 30 s drive at 3.44 m/s (the scene file is generated once)
python scripts/_scene_builder.py flat
python scripts/sim2sim_mujoco_dhav1w.py --model xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml \
  --policy submission/final.pt --cmd-vel 3.44 0 0 --duration 30

# 7 field trials and 14 unknown-environment trials (40 to 50 min together)
python scripts/validate_field.py submission/final.pt --seeds 7301 --dash-cmd 4 --out field.csv
python scripts/eval_realworld.py submission/final.pt --seeds 101 102 --jobs 2 --out realworld.csv

# scorecard (about 1 hour)
python scripts/scorecard_dhav1w.py submission/final.pt --top-cmd 8 --payload-kg 10 --csv scorecard.csv
```

`vcgencmd get_throttled` should print `throttled=0x0`. A weak supply only makes the runs slower; the
simulation uses fixed time steps, so the results do not change.

## Not measured

- The time of one decision on the Pi. On a laptop core it is 0.04 to 0.05 ms, and the limit is 20 ms.
- The scorecard and the six slow scenarios on the hardware wheel on the Pi. The laptop's scorecard on
  that wheel is in `logs/evaluation/scorecard.csv`.
