<!-- Experiment record: goal, changes, command and results for ft_27_slow_wheel_ts16. -->
# Experiment: ft_27_slow_wheel_ts16

Created 2026-12-03T15:10:22. Run name `ft_27_slow_wheel_ts16_20261203_151022`.

## Goal
Train the policy on the hardware wheel that really reaches 33 to 35 rad/s (organizers, 2026-12-03; the hidden simulation evaluation and the hardware both use it), lowered there step by step over the 500 iterations they name. Starts from ts_16 model_999, the checkpoint that climbs the slopes; replaces ft_26_slow_wheel, which was never run.

## What we are testing and why
Step 4 of ft_24 model_299 and ts_16 model_999 (official wheel, 2026-12-03) showed what the charge on unasked motion cost: ft_24 stands on the 15 deg slope when 3 m/s is asked (0.11 m/s unloaded, 0.00 with 10 kg; ts_16: 2.44 and 2.32) and falls on the 25 deg slope with 10 kg at 3 and 8 m/s asked (ts_16 slides back and stays up). Falls disqualify, so ft_24 is not the start and the charge is left out. ts_16 on the slow wheel without retraining (../2026-12-03_ft_26_slow_wheel/wheel_check_rows.txt, 10 kg): no fall, 4.85 / 4.72 m/s at 8 asked on a 35 / 33 rad/s wheel (5.10 on the official one), and requests of 3 and 4 m/s overrun by 0.4 to 0.6 m/s because it now strides where it used to roll. The pull is set to 0.1 (ts_16 trained at 1.0): at 1.0 a run did not move at all (ft_23), and the two frozen policies overrun the same requests on the slow wheel. Expected: requests of 3 and 4 m/s followed again, top speed on the slow wheel up by 0 to 0.2 m/s, slopes kept.

## How we judge it
Launch gate: the line '[INFO] wheels: real top speed lowered from 40 to 33-35 rad/s', anchor_kl 15 or more, anchor_coef 0.1, std 0.25, no Traceback. Everything is judged with XTERRA_WHEEL_TOP_SPEED=34 against ts_16 model_999 on the same wheel (rows and slope probe of step 2b). TARGET, 10 kg: requests of 3 and 4 m/s met within 0.15 m/s. NOTHING LOST: speed at 6, 7 and 8 m/s asked not more than 0.1 under the baseline, with 10 kg and unloaded; a 2 m/s request within 0.1; side-step at 1.0 m/s 0.85 m/s or more; turn alone at 1.0 / 1.5 rad/s 0.78 / 1.20 rad/s or more; no fall in any row; slope probe: on the 15 deg slope with 10 kg at 3 m/s asked not more than 0.3 m/s under the baseline, a stand request on 15 deg creeping 0.3 m/s or less, and no fall on a slope row where the baseline stays up; for the checkpoint kept, the forward rows at 33 and 35 rad/s as well, and 3 or fewer falls of 105 in the standard battery. PASS: the TARGET with nothing lost. PARTIAL: nothing lost and the overrun at least halved. FAIL: a NOTHING LOST line broken at every checkpoint.

## What changed
Against ts_16_split6_side1 (its own training): continues from its model_999; pull weight 0.1 instead of 1.0, with ts_16's own slow target named (--distill_from agile_v1 model_150); a fixed noise ceiling of 0.25 instead of a falling one; --wheel_top_speed 33 35 --wheel_top_speed_fall 300; 500 iterations, a checkpoint every 100. Against ft_26_slow_wheel (never run): starts from ts_16 model_999 instead of ft_24 model_299, and the charge on unasked motion is left out. Code as in ft_26: wheel_top_speed event, the two train.py flags, XTERRA_WHEEL_TOP_SPEED for scoring.

Code at creation: `code_state.diff` (uncommitted diff against HEAD) and `code_state.txt`.

## How it works, and how to run it
- **The organizers' instruction** (2026-12-03): "vary your max wheel speed (actual, not no load) between 33
  rad/s and 35 rad/s"; "just decrease the max speed of the wheel per iteration by some amount", about 500
  iterations. The hidden simulation evaluation and the hardware both use this wheel (confirmed the same day).
- **How the run does it** (`--wheel_top_speed 33 35 --wheel_top_speed_fall 300`): every time a robot is reset
  it draws its wheels' real top speed from a band. The band starts as the official 40 rad/s alone and moves
  down by the same small step every iteration, reaching 33-35 at iteration 300; the last 200 iterations train
  on the final band. In the simulator the top speed is set by the wheel joint damping (the constants file's
  own formula); the motor curve, the action clip and `deploy.yaml` stay as they are.
- **Why from ts_16 model_999 and not ft_24 model_299.** On the slopes (official wheel, step 4 of both, in
  `../2026-12-03_ft_24_loose_pull/slope_probe.txt`): asked 3 m/s on 15 deg, ts_16 climbs at 2.44 m/s unloaded
  and 2.32 with 10 kg; ft_24 stands (0.11 and 0.00). On 25 deg with 10 kg ft_24 falls at 3 and at 8 m/s asked;
  ts_16 slides back and stays up. A fall disqualifies. The charge on unasked motion, which ft_24 added, is
  therefore left out of this run.
- **Why the pull is 0.1.** ts_16 trained at 1.0, where a run does not move (ft_23). The frozen policies never
  saw the slow wheel and overrun 3 and 4 m/s requests on it, so a hard pull would hold the student to that.
- **Scoring** on the slow wheel: `XTERRA_WHEEL_TOP_SPEED=34` in front of the command.
- **Knobs** (in `train.sh`): `--wheel_top_speed LO HI`; `--wheel_top_speed_fall N` (0 = at once);
  `--anchor_coef`.

```bash
# 1. laptop, repo root: launch check (GPU, 3 iterations, about 2 min, under 6 GB). The fall is 0 here, so the
#    slow wheel is on from the first reset and the new code really runs.
L=logs/him_rsl_rl/mjlab/highspeed/phase1; E=analysis/experiments/2026-12-03_ft_27_slow_wheel_ts16
TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1 PY=.venv/bin/python NUM_ENVS=1024 MAX_ITER=3 FOREGROUND=1 RUN_NAME=ft_27_launch_check scripts/train_hs_dhav1w.sh --training_stage agile --seed 41 --warm_start $L/2026-12-02_20-13-24_ts_16_split6_side1_20261203_012623/model_999.pt --warm_start_keep_cap --reward_param wheel_placement.free_z=0.04 --ramp_fraction 0.15 --reward_weight no_command_motion=-0.02 --reward_weight mean_tracking=-2.0 --reward_param mean_tracking.vx_scale=0.25 --reward_weight forward_wobble=-2.0 --reward_weight fast_pay=4.0 --anchor_coef 0.1 --distill_from $L/2026-11-23_10-40-58_agile_v1_20261123_023751/model_150.pt --fast_from 6.0 --fast_speed 4.0 --fast_teacher $L/2026-11-11_19-01-25_sprint_v2_20261111_012006/model_1998.pt --fast_off torque_headroom --max_std 0.25 --entropy_coef 0 --omni_vy 0.2 1.0 --wheel_top_speed 33 35 --wheel_top_speed_fall 0 2>&1 | sed -u "s#$PWD/##g; s#$HOME#~#g" | tee $E/launch_check.log
grep -n "wheels: real top speed\|anchor_kl\|anchor_coef\|mean action std\|Collection / learning\|Traceback\|ERROR" $E/launch_check.log
# GATE: the line "[INFO] wheels: real top speed lowered from 40 to 33-35 rad/s over 0 iterations"; "mean anchor_kl
# loss" 15 or more and "anchor_coef" 0.1 in all three iterations; mean action std 0.25; three
# "Collection / learning time" lines; no Traceback, no ERROR. Do not train otherwise.

# 2. laptop: train (GPU, 500 iterations at about 6 s, about 50 min, under 6 GB; a checkpoint every 100)
bash scripts/runpod/run_batch.sh train analysis/experiments/2026-12-03_ft_27_slow_wheel_ts16
grep -c "Learning iteration" logs/batch_2026-12-03_ft_27_slow_wheel_ts16.log; grep -c Traceback logs/batch_2026-12-03_ft_27_slow_wheel_ts16.log   # from a second shell

# 2b. laptop, while it trains: the line to beat, ts_16 model_999 on a 34 rad/s wheel
#     (CPU, 8 cores, up to 8 GB of RAM; about 3 min per table, about 2 min for the slopes)
P=logs/him_rsl_rl/mjlab/highspeed/phase1; E=analysis/experiments/2026-12-03_ft_27_slow_wheel_ts16
R16=$(ls -d $P/*_ts_16_split6_side1_2*); mkdir -p $E/rows
rows() { local W=$1 C=$2 N=$3; shift 3
  XTERRA_WHEEL_TOP_SPEED=$W taskset -c 0-7 .venv/bin/python scripts/eval_policy_dhav1w.py --policy $C --terrain flat --axes forward lateral yaw --vx 2 3 4 6 7 8 --vy -1.0 -0.5 0.5 1.0 --wz -1.5 -1.0 -0.5 0.5 1.0 1.5 --duration 12 --transient 2.5 --out $E/rows/$N "$@" > $E/rows/$N.log 2>&1
  echo "== $N: asked vx vy wz | measured vx vy yaw | RMS error vx vy yaw | heading turned (deg), fell"
  awk -F, 'NR>1{printf "%-8s %5.2f %5.2f %5.2f | %6.2f %6.2f %6.2f | %5.2f %5.2f %5.2f | %7.1f %s\n",$2,$3,$4,$5,$9,$10,$11,$12,$13,$14,$59,$61}' $E/rows/$N/runs.csv; }
slopes() { XTERRA_WHEEL_TOP_SPEED=34 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 0-7 .venv/bin/python analysis/experiments/2026-12-01_slope_probe/slope_probe.py "$1" --jobs 8 2>/dev/null | grep -v "^\[wheel\]" > $E/$2; grep -c . $E/$2; grep -c FELL $E/$2; }
rows 34 $R16/model_999.pt ts16_999_w34_10kg --payload-kg 10 --payload-com-z 0.14
rows 34 $R16/model_999.pt ts16_999_w34_0kg
slopes $R16/model_999.pt slope_probe_w34_ts16_999.txt        # prints the number of rows (26) and of falls

# 3. laptop, after training: the same for the new checkpoints (same shell, or define rows and slopes again)
R=$(ls -d $P/*_ft_27_slow_wheel_ts16_2*)
for M in 300 400 499; do rows 34 $R/model_$M.pt ft27_${M}_w34_10kg --payload-kg 10 --payload-com-z 0.14; done
rows 34 $R/model_499.pt ft27_499_w34_0kg
slopes $R/model_499.pt slope_probe_w34_ft27_499.txt
# the checkpoint you would keep, at both ends of the band (put its number in place of 499)
for W in 33 35; do rows $W $R/model_499.pt ft27_499_w${W}_10kg --payload-kg 10 --payload-com-z 0.14; done
sed -i "s#$PWD/##g; s#$HOME#~#g" $E/rows/*.log $E/slope_probe_w34_*.txt

# 4. laptop, only for the checkpoint you keep: falls and limits on the slow wheel (CPU, 8 cores, about 20 min).
#    The results are for a 34 rad/s wheel; do not mix them with tables scored on the official wheel.
XTERRA_WHEEL_TOP_SPEED=34 LAST_N=1 JOBS=8 taskset -c 0-7 bash scripts/runpod/run_batch.sh score $E
```

**Reading the outcome:**
- Requests of 3 and 4 m/s met, slopes and speed kept: the candidate for the hidden evaluation and the dash;
  run step 4 on it.
- Overrun still there at model_499: the pull holds it; rerun the last 200 iterations with `--anchor_coef 0.03`.
- Slopes lost (stands on 15 deg, or a new fall): the loose pull alone costs the slopes, not only the charge
  of ft_24; go back to `--anchor_coef 1.0` and accept the overrun.
- A fall in the flat rows: take an earlier checkpoint (model_300 is the first at the full band).

## Setup
- Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` (stage `agile`), 1024 envs, 500 iterations, seed 41.
- Warm start: logs/him_rsl_rl/mjlab/highspeed/phase1/2026-12-02_20-13-24_ts_16_split6_side1_20261203_012623/model_999.pt with its speed cap.
- Mirror augmentation: on.
- Baseline for comparison: `submission/final.pt`.

## Command
```bash
bash analysis/experiments/2026-12-03_ft_27_slow_wheel_ts16/train.sh            # background, log to file
bash analysis/experiments/2026-12-03_ft_27_slow_wheel_ts16/train.sh --watch    # foreground + live MuJoCo window
```

## Analysis
```bash
.venv/bin/python scripts/experiment.py analyze analysis/experiments/2026-12-03_ft_27_slow_wheel_ts16
```

## Results
<!-- results:start -->
Not analysed yet.
<!-- results:end -->

## Baseline measured (step 2b): ts_16 model_999 on a 34 rad/s wheel
Launch gate passed (anchor_kl 15.7, anchor_coef 0.1, std 0.25, no Traceback). Training ran 500 iterations in 48 min, no Traceback. Files: `rows/ts16_999_w34_10kg`, `rows/ts16_999_w34_0kg`, `slope_probe_w34_ts16_999.txt`.

| asked | 2 | 3 | 4 | 6 | 7 | 8 m/s |
|---|---|---|---|---|---|---|
| 10 kg | 2.14 | 3.51 | 4.28 | 4.62 | 4.82 | 4.78 |
| unloaded | 2.14 | 3.43 | 4.20 | 5.15 | 5.44 | 5.39 |

- Side-step 1.0 m/s: 0.93 / 0.94 with 10 kg (forward creep 0.08), 0.95 / 0.96 unloaded (creep 0.15 to 0.17). Turn alone with 10 kg: 0.81 at 1.0 and 1.28 at 1.5 rad/s; at 0.5 rad/s only 0.24 (unloaded 0.12 to 0.17). No fall in 32 rows.
- Slopes, 26 rows, no fall. 15 deg at 3 m/s asked: 2.08 unloaded, 1.98 with 10 kg (official wheel 2.44 / 2.32); at 8 asked 0.98 / 0.00. Stand on 15 deg creeps 0.28 / 0.18. 25 deg with 10 kg: slides back 0.35 and 1.05 m/s at 3 and 8 asked, stays up.
- Training curves of this run against its parent: the speed cap of the free command lane (the highest request the trainer treats as one to follow) was 4.2 m/s through all of ts_16 and fell to 4.0 by iteration 375 and 3.9 by 499 here; survival of the free-lane episodes fell from 0.85 (iteration 50) to 0.75 (375) and was 0.79 at 499 (ts_16 ended at 0.83); falls per ended episode peaked at 15 % near iteration 250 and were 5 % at 499 (ts_16: 2 to 11 %). The cap was still moving at the end, so the run may not have settled; judge model_499 first.
- So the lines for the new checkpoints are: 10 kg at 6 / 7 / 8 asked 4.52 / 4.72 / 4.68 or more, unloaded 5.05 / 5.34 / 5.29 or more, 15 deg with 10 kg at 3 asked 1.68 or more.
- These rows average from 2.5 s to 12 s, while the robot is still speeding up, so they read about 0.3 m/s under the scorecard's top speed (mean of the last 4 s of a 10 s run at 8 asked, 10 kg). Measured that way, model_999 gives 5.42 m/s on the official wheel (the scorecard value) and 5.12 m/s on the 34 rad/s wheel (two single rollouts).
- Why 10 kg costs about 0.6 m/s: above 2.75 m/s (34 rad/s on the 0.081 m rolling radius) the wheels are at their top speed (peak 32 to 34 rad/s in every row from 3 m/s on) and the legs add the rest by striding. The robot weighs 22.9 kg, so 10 kg is 44 % more to carry: at 7 and 8 m/s asked the leg torque peaks at 72 to 74 N·m of the knee's 80 with the load against 56 without, and the body rides 0.45 m high against 0.50 m.

## First check of model_499 (single rollouts, 10 kg, flat; not the judged tables)
Speed over the last 4 s of a 10 s run, the scorecard's top-speed measure:

| asked | 3 | 4 | 4.5 | 6 | 8 m/s |
|---|---|---|---|---|---|
| 34 rad/s wheel | 2.98 | 4.10 | 4.44 | 4.72 | 5.11 |
| official 40 rad/s wheel | | | 4.03 | | 5.49 |

- ts_16 model_999, same measure, 8 asked: 5.12 on the 34 rad/s wheel, 5.42 on the official one. So the top speed with 10 kg is kept, and requests of 3 and 4 m/s are met within 0.10 m/s here (ts_16 in its row table: 3.51 and 4.28). No fall. Leg torque peaks at 75 N·m at 8 asked.
- A scorecard run by hand at 16:13 (`analysis/scorecard/scorecard.csv`) shows "top v 4.03" for model_499. It was run without `--top-cmd 8` (the default request is 4.5 m/s) and without `XTERRA_WHEEL_TOP_SPEED=34` (wheel peak 41 rad/s), so it is the speed at a 4.5 m/s request on the official wheel, the 4.03 of the table above. It is not the top speed and not on the slow wheel; on the official wheel this checkpoint now follows 3 to 5 m/s requests 0.2 to 0.65 m/s low (`analysis/hs_dhav1w/.../model_499/flat/runs.csv`), because it learned on wheels that stop at 33 to 35 rad/s.
- The switch to the sprint policy is at a request of 6 m/s or more and a robot speed of 4.0 m/s or more (`--fast_from 6.0 --fast_speed 4.0`), not 5 m/s. With 10 kg on the slow wheel the robot runs at 4.7 to 5.1 m/s under those requests, so it crosses the switch.
- **Scorecard on the 34 rad/s wheel, run with `--top-cmd 8`** (`scorecard_w34.csv`, 10 kg unless said): top speed 5.11 m/s (ts_16 model_999, same measure and wheel: 5.12); best second unloaded 6.03; side-step at 1.0 m/s 0.89 (unloaded 0.93); turn at 1.5 rad/s 1.31; mixed requests 0.12 m/s and 0.30 rad/s of error; no fall, pushes 4/4, terrain 2/2; step tilt 2.8 deg; joint speed over the limit in 0.11 % of steps. At 3 m/s it strides: cost of transport 0.59, a step to 3 m/s overshoots by 0.55 m/s and settles in 4.18 s, held speed 2.99 m/s with 0.20 m/s RMS.
- **Forward rows of model_499 on the 34 rad/s wheel** (12 single rollouts by Claude, row measure, ts_16 model_999 in brackets). With 10 kg at 2 / 3 / 4 / 6 / 7 / 8 asked: 2.06 / 3.04 / 4.08 / 4.55 / 4.79 / 4.77 (2.14 / 3.51 / 4.28 / 4.62 / 4.82 / 4.78). Unloaded: 2.04 / 3.16 / 3.98 / 5.03 / 5.34 / 5.32 (2.14 / 3.43 / 4.20 / 5.15 / 5.44 / 5.39). No fall.
- **Against the lines so far:** TARGET met (3.04 and 4.08 with 10 kg). The 10 kg speed lines hold (0.01 to 0.07 under the baseline). Unloaded at 6 asked is 5.03 where 5.05 is the line (0.12 under the baseline), so one NOTHING LOST line is missed by 0.02 m/s; unloaded at 7 asked is exactly on its line (5.34).
- Still to run: the full tables of model_300, 400 and 499 with both payloads, the slope probe (step 3), then the battery (step 4).

## Conclusions
- **What happened: FAIL for model_499; flat ground is good, the slopes are lost.** All on a 34 rad/s wheel, ts_16 model_999 in brackets (tables in `rows/`, slopes in `slope_probe_w34_ft27_499.txt`, both run by the team).
  - Flat, 10 kg, model_499: 3.04 and 4.08 m/s at 3 and 4 asked (3.51, 4.28), so the TARGET is met; 4.55 / 4.79 / 4.77 at 6 / 7 / 8 asked (4.62 / 4.82 / 4.78); side-step at 1.0 m/s 0.89 with 0.05 of forward creep (0.94, 0.08); turn 0.86 at 1.0 and 1.31 at 1.5 rad/s (0.81, 1.28). Unloaded: 5.03 / 5.34 / 5.32 at 6 / 7 / 8 asked (5.15 / 5.44 / 5.39), 0.02 under the line at 6. No fall in 64 flat rows of the three checkpoints. Scorecard: 5.11 m/s with 10 kg (5.12), no fall.
  - model_400 with 10 kg: 3.10 and 4.04, then 4.56 / 4.73 / 4.68. model_300: 3.35 and 4.15, then 4.56 / 4.71 / 4.71.
  - **Slopes, model_499:** on 15 deg a 3 m/s request gives 0.14 m/s unloaded and 0.00 with 10 kg (2.08, 1.98): it stands. On 25 deg with 10 kg it **fell at 3 and at 8 m/s asked, with self-contact** (ts_16 slides back and stays up), and a turn request of 1.5 rad/s gives 0.01 rad/s (0.75). Stand requests are fine (0.21 / 0.08 m/s on 15 deg).
  - **Earlier checkpoints (added the same evening, `slope_probe_w34_ft27_100to400_10kg.txt`, run by the team, 10 kg, 34 rad/s wheel):** the slopes were gone by iteration 100. A 3 m/s request on 15 deg gives 0.00 m/s at model_100, 200, 300 and 400. On 25 deg: model_100 fell at 3 and at 8 m/s asked, model_200 and model_400 fell at 8 asked (three of the four falls with self-contact), model_300 did not fall but slides back at 2.7 and 3.5 m/s (ts_16: 0.35 and 1.05). No checkpoint of this run is usable. The battery was not run.
- **What it means.**
  - model_499 cannot be submitted: the hidden evaluation has the 25 deg slope, and a fall or a self-contact disqualifies. For the flat dash alone it is as fast as ts_16 and follows 3 and 4 m/s better.
  - The slow wheel itself is learned in 500 iterations on the laptop, as the organizers said.
  - **The loose pull costs the slopes, not the charge on unasked motion.** ft_24 (pull 0.1, with the charge, official wheel) and this run (pull 0.1, without it, slow wheel) both stand on 15 deg and fall on 25 deg with 10 kg; ts_16 (pull 1.0, same ramps and rewards) climbs. The reading in ft_24's Conclusions, that the charge did it, was wrong or at most a part.
  - The slow wheel does not cost the slopes: `ft_29_slow_wheel_pull1` (the same run with the pull at 1.0) climbs 15 deg at 2.14 m/s with 10 kg on the same wheel. The loss is also fast: at iteration 100 the wheel had come down only a third of the way. Not verified: which reward makes standing pay. The ramp column's terrain level did not fall in training (12.6 to 12.4), because that level counts survival and a robot that stands survives, so training gave no warning.
- **Next step.** `../2026-12-03_ft_29_slow_wheel_pull1` (the same run with the pull at 1.0), then `../2026-12-03_ft_30_slow_wheel_pull03` (0.3). Meanwhile the slope probe of this run's model_100 to 400 (command in ft_29's README) shows when the slopes went and whether model_400 still has them. Until one of these passes, ts_16 model_999 is the checkpoint to submit: no fall in 58 rows on the slow wheel, at the price of overrunning 3 and 4 m/s requests.
