<!-- Summary of every approach tried on the DHAV-1W high-speed policy (1-23 Nov 2026): the idea behind each, what it gave, how the rewards changed, and what comes next. Details: CLAUDE.md and analysis/experiments/INDEX.md. -->
# Approaches tried, results and next steps (as of 2026-11-24)

## Where we stand

Three checkpoints matter. Speeds are on flat ground; "realistic" is our own test with weak motors, latency, turf, an off-centre payload and a required stop (105 trials).

| Checkpoint | Top speed, 10 kg / no payload | Realistic falls | Realistic 100 m | Sideways and turning on the spot |
|---|---|---|---|---|
| **agile_v1 model_150** (submitted now) | 4.79 / 5.46 m/s | 0 of 105 | 26.3 s | yes (0.52 m/s, 0.79 rad/s) |
| polish_dr_check model_75 (its donor) | 5.16 / 5.56 m/s | 0 of 105 | 26.2 s | no, stands still |
| stride_v1 model_150 (fastest) | 6.05 / 6.92 m/s | 31 of 105 | 26.6 s | no |

- The leaderboard measures flat ground without payload, so the fastest checkpoint scores 6.9 there and the submitted one about 5.5.
- The realistic 100 m takes 26-27.5 s for every checkpoint, whatever its flat top speed. **Corrected 2026-11-25:** most of that is the heightfield ground of our realistic test, which costs a wheel 0.6-1.4 m/s in the simulator even when it is flat. The test's fall counts are valid; its 100 m time cannot tell fast from slow. See `research/2026-11-25-speed-stability-guide.md`.

## What we tried

Top speeds are with 10 kg unless noted. "Donor" is the checkpoint a run starts from. Runs before 20 Nov were first scored on older test suites; fall counts "of 105" are from the re-score on the current ones. A "check" is a short run of 150 iterations or fewer.

### A. First policy and training fixes (1-5 Nov)

1. **Training from scratch.**
   - Idea: train the organizers' task from zero, with a speed cap that rises as the robots track their commands well.
   - Result: 3.1 m/s, rolling on the wheels with the legs held still. It ignores sideways and yaw requests and falls in 88 of 105 realistic trials. This was the first submission.
2. **Skating and push-stroke rewards.** Dropped.
   - Idea: pay the legs for pushing backward like a skater, to pass the 3.2 m/s the wheels reach alone.
   - Result: no stroke after 6000 iterations, and slower everywhere. The wheels are in line with the body, so a sideways push finds almost no grip.
3. **Review of the policy and the training code.** Kept in every later run.
   - Found: wheel-ground contact in training differed from the evaluator's; the speed cap could not fall when the robots collapsed; a large command step pitched the robot down 18°.
   - Fixes: contact matched to the evaluator, a cap that can drop, and a smoothed copy of the command used only for the rewards. The policy still sees the raw joystick.
   - Result: peak acceleration down 73% with no loss of cruise speed.
4. **Tricks from other wheeled-legged work.** Kept.
   - Every training sample is also used as its left-right mirror image, so the gait comes out symmetric.
   - A stiffer contact solver setting (less wheel slip) and longer PPO rollouts.
5. **Field stage.** Kept as a base.
   - Idea: train on a world like the event: football turf for the 100 m dash, obstacles, battery sag, an episode that ends when the robot touches itself, and a charge for drifting out of the lane.
   - Result: 3.0 → 3.96 m/s in 1300 iterations. This is the first speed above what the wheels give alone: the legs add a fast diagonal hop-trot. Self-collision was gone, but it still left the lane in 14 of 24 dashes.
6. **Raising the speed cap on the field stage.** Dropped.
   - Found: the "3.2 m/s limit" was a bug. The cap's tracking tolerance was too tight to ever promote; it was not physics.
   - After the fix the cap still fell in two checks, because survival stayed under the promotion line as the terrain got harder. Speed had to be asked for directly.

### B. Getting speed (11-18 Nov)

7. **Low learning rate at a warm start.** Kept always.
   - Found: loading a trained policy with a fresh optimizer at the normal learning rate wrecked it in one update.
   - Fix: every warm start begins at 1e-5 and the schedule raises it.
8. **Sprint stage.** The speed breakthrough.
   - Why we were stuck: only about 5% of robots were asked for more than 3.2 m/s, the speed pay was flat far below the request, and square-law penalties punished big leg strokes.
   - Change: half the robots are asked for 3.5-8 m/s and hold it for 4-10 s; the pay grows in proportion to speed; the smoothness penalties are lowered.
   - Result: 4.06 → 5.25 m/s in 150 iterations. The long run reached 5.64 m/s (6.53 without payload), with the legs at 95-100% of their no-load speed and 11 of 105 realistic falls.
9. **Leaderboard proxy.** Tool.
   - Found: the leaderboard measures flat ground, no payload, best 1 s average. Our script reproduces both of our submissions within 0.01 m/s.
   - The leaderboard also reads each team's `deploy.yaml` motor fields, and editing them raises the speed with no retraining. We did not do this, so speeds are not comparable across teams.
10. **Speed-barrier study** (no training). Finding.
    - At 6.1 m/s the pay for one more m/s is cancelled by two charges: knee speed and wheel overspeed. The wheel line (39 rad/s) was our own choice.
    - The leg joints can sweep fast enough for about 8 m/s of body speed.
11. **Stride stage.** Leaderboard only.
    - Idea: the sprint stage with the wheel-overspeed line moved from 39 to 43 rad/s.
    - Check: 5.87 m/s (6.78 without payload), clean on flat ground.
    - Long run: 6.05 m/s at iteration 150 and 7.00 m/s without payload at iteration 350, then slower than its donor. The fast checkpoints fall in about a third of the realistic trials (model_150: 31 of 105).

### C. Getting robustness (12-20 Nov)

12. **Realistic evaluation and one ranking number.** Main judge since.
    - Idea: a test that does not share the training world: its own turf, sensor errors, motors at 85-100% strength, gain error, latency, an off-centre payload, a steering operator and a stop after the line.
    - Ranking number, "safe dash speed": 100 m divided by the median realistic time, scaled down by the share of failed trials.
    - Result: it showed that flat-ground tests miss fragility and that 100 m times barely differ between checkpoints.
13. **Polish stage.** Fallback checkpoint.
    - Idea: sprint requests on the field world, with the leg and landing penalties halfway back and the joint-limit and self-collision charges doubled.
    - Result: model_100 at 5.45 m/s with 3 of 105 falls. The checkpoint 49 iterations later failed with 7 realistic falls, so many checkpoints must be scored before picking one.
14. **Polish with imperfect motors (`polish_dr`).** The robust base.
    - Idea: add per-joint motor strength of 85-105%, gain error of ±15%, latency on all joints, slower turf, and a charge for running the legs near their torque limit.
    - Result: model_75 at 5.16 m/s with 0 of 105 falls and the fastest realistic 100 m (26.15 s). It is the most robust checkpoint and the donor of the current submission.
15. **Long polish runs (1000 iterations).** Dropped.
    - Result: slower the longer they train (5.83 → 5.13 m/s without payload). Not fully analysed.
16. **Constrained PPO (N-P3O).** Dropped in this form.
    - Idea: a second critic learns a "cost" (the share of leg joints past their position limit, near no-load speed, or near the torque limit), and the policy update is penalised while the cost is above its budget. The budget was zero.
    - Result: joint-limit violations went to 0% and torque saturation halved, but speed fell from 5.87 to 4.13 m/s. The fast gait lives at the limits, so a zero budget forbids it. A retry with a 1% budget was lost with a rented pod and never scored.
17. **Plain further training of the sprint model.** Reference.
    - Result: +0.1-0.2 m/s, but 33-51 of 105 falls against 11 for its donor. Continuing a policy on full-strength motors costs robustness by itself, whatever the stage or algorithm.
18. **Less action noise in training.** Dropped.
    - Found: training adds noise of about 13° per step to the leg targets, so the policy that trains is not the noise-free one we deploy.
    - Change: no entropy bonus and the noise capped at half.
    - Result: 5.2-5.4 m/s and 25-39 falls. Fewer falls than plain training, slower, still fragile.
19. **Sprint on imperfect motors (`sprint_dr`).** Finding.
    - Idea: the motor randomization of approach 14 on the sprint world.
    - Result: 4-11 falls, but 4.8-5.2 m/s. Imperfect motors in training are what keep a continuation robust.
20. **Approaches 18 and 19 together.** Too slow.
    - Result: 0 of 105 falls at 4.95 m/s, and it loses the hardest side pushes.
21. **The same without the torque-limit charge.** Finding.
    - Result: +0.3 m/s (5.2), side pushes fixed, but 4-6 falls, nearly all self-collisions. The charge costs speed; with it off, self-collision is the failure that remains.
    - A milder noise cap added another 0.1-0.2 m/s and raised falls to 9-16.
22. **Charge for same-side wheels coming close.** Dropped.
    - Found: most self-collision falls were a front leg meeting the rear wheel on the same side.
    - Result: those collisions fell from 19 to 8, but left-right collisions rose from 1 to 7. Most falls happen in the turning course, which steers harder than the sprint training does.
23. **Corrected PPO value targets and stricter scoring.** Kept.
    - Change: an episode that runs out of time is now valued from its real final state. Scoring rejects rollouts with bad physics.
    - Result: every checkpoint was re-scored on the new suites; polish_dr_check model_75 stayed first.
24. **FastTD3 and FastSAC next to PPO.** Open.
    - Idea: off-policy algorithms that reuse old samples may learn faster than PPO.
    - Result: code and tests are written in the sibling code copy. The three from-scratch comparison runs have no scored result.

### D. Getting agility (22-23 Nov)

25. **Defects probe** (no training). Finding.
    - Eight defects were reported from watching the robot: no sideways motion, a narrow stance, hips turned in, lunging starts, creeping when told to stand, and others. Seven were confirmed by measurement.
    - Cause 1: sideways and turn-on-the-spot requests were almost never sampled in training, so every checkpoint answered them by standing still.
    - Cause 2: no reward priced where the wheels are, so the policies ran with the wheels 10-20 cm narrower than the default stance.
26. **One training episode in four without payload.** Kept.
    - Result: fixed creeping when told to stand unloaded, at no cost in loaded speed (5.16-5.24 m/s in the control run).
27. **Agile stage.** Current recipe.
    - Change: 30% of episodes ask for side-steps, turns on the spot, slow driving and their mixes. A charge applies when a wheel leaves its default place by more than an allowance, and another on hip speed. Each side step is paid.
    - Four checks tuned it. Turning on the spot needed the stepping terms opened for yaw requests and a higher step pay, because the robot cannot turn by spinning its wheels against each other (a scripted test tips it over). A wider wheel allowance at sprint speed is worth 2 s over the realistic 100 m.
    - Result: side-stepping, turning on the spot, a wide stance, a calm start (tilt 17.6° → 7.8°) and 0 of 105 falls. Cost: about 0.4 m/s of top speed.
28. **Long agile run (1000 iterations).** model_150 submitted.
    - Result: the skills held for the whole run, but top speed did not come back. The best checkpoint is again at iteration 150; later ones self-collide in 1-7 of 105 trials and lose unloaded speed.

## How the reward model changed

The reward is a sum of pay (positive terms) and charges (negative terms), computed every control step. Each stage starts from the one before and changes a few terms. Weights are in brackets. All terms are in `xterra_loco/mjlab/tasks/velocity/mdp/rewards.py`; the stages are in `config/dhav1w/phase1_highspeed_env_cfg.py`.

**Base model (from scratch, 1-3 Nov).**
- Pay: tracking the requested forward speed, sideways speed and yaw rate; progress along the requested direction; rolling on the wheels (+0.5). The tracking pay is bell-shaped: full at the request and falling off with the error. The bells were widened so that a partial answer to a sideways or yaw request still pays something.
- Charges for breaking limits: leg joint position limits (-5), leg joint speed above 85% of no-load speed (-1), wheel speed above 39 rad/s (-1), self-collision (-5), centre of mass outside the wheels (-20).
- Charges for leg motion: action changes, jerky actions, leg pose away from default, hip deviation, wheels in the air, mechanical power. These fade as the requested speed rises from 2.5 to 3.44 m/s, down to 20-50% of full.
- Others: payload shake (-0.2), body bounce, pay for lifting a wheel or the body when the robot is blocked.
- A fall or a trunk contact ends the episode with a large one-time charge. Every other term is capped at 10 per second, so one bad step cannot upset the critic.

**Training fixes (4 Nov).**
- All tracking rewards are measured against the smoothed command, not the raw step.
- New charges for accelerating unlike the smoothed command (-0.25) and for body jerk (-0.02). This is what cut peak acceleration by 73%.

**Skating (4 Nov, dropped).** Pay for a grounded wheel pushed backward and for a swing in the air. Removed; the two functions were reused in the sprint stage.

**Field stage (5-6 Nov).**
- New charge for drifting out of the lane in a dash (-0.3).
- Touching itself now ends the episode and counts as a fall.
- The speed pay reaches up to 6 m/s instead of 5.

**Sprint stage (11 Nov): the main change of the month.**
- Linear forward pay raised from 0.3 over 7 m/s to 3.0 over 4 m/s. That is 0.75 per m/s of missing speed at any distance from the request, against 0.04 before. The bell-shaped pay is flat 2 m/s below the request, so it gave no pull toward a speed the robot could not yet reach.
- Leg-motion charges fade almost fully at sprint requests: action changes and jerk to 10% (from 50%), leg pose to 10%, wheels in the air to 0%. They grow with the square of stroke size and speed, and were the two largest costs of the field policy's gait.
- Landing-impact charges cut to a quarter: landings are part of running.
- Two new pays, only at sprint requests and real speed: `sprint_sweep` (+1.0) for a grounded wheel moving backward under the body, and `sprint_lift` (+0.05 per landing) scored by air time, where under 0.08 s costs and 0.2 s pays fully.
- Limits, self-collision and falls unchanged.

**Stride stage (17 Nov).** One change: the wheel-overspeed charge starts at 43 rad/s instead of 39. The motor's no-load speed is 45, so 39 was our own line.

**Polish stage (12 Nov).**
- Leg-motion charges come halfway back (action changes and jerk at 25%, leg pose 15%, wheels in the air 10%).
- Landing-impact charges at half.
- Joint position limit and self-collision charges doubled (-10 each).
- Keeps the sprint stage's linear speed pay, sweep and lift pays, and the field stage's lane-drift charge.

**Polish with imperfect motors (13 Nov).** One new charge, `torque_headroom` (-0.5): leg torque above 85% of what the motor can give at its present speed. The rest of this stage is randomization, not reward.

**Constrained PPO (18 Nov).** Rewards unchanged. Joint position, joint speed and torque limits were added as separate costs with their own critic.

**Wheel clearance (19 Nov, not adopted).** `axle_clearance` (-10 when switched on): charged when same-side wheel axles come closer than 0.25 m, rising with the square of the shortfall (the wheels touch at 0.172 m). It stays in the code at weight 0.

**Agile stage (22-23 Nov), on top of polish with imperfect motors.**
- `wheel_placement` (-2): each wheel may sit 0.15 m fore-aft (0.22 m at sprint speed) and 0.03 m sideways (0.18 m under a full sideways or turn request) from its default place under the body. Beyond that it is charged. This is the first term that prices the stance.
- `hip_speed` (-0.05): squared hip joint speed, switched off under a full sideways or turn request.
- `side_step` (+0.15 per landing): pays steps by their air time, only under a sideways or turn request. At +0.05 the robot answered a turn request by twisting its hips and standing.
- Linear sideways pay raised from 0.75 over 1.5 m/s to 2.0 over 0.75 m/s, and linear yaw pay from 0.3 over 2.0 rad/s to 2.0 over 1.5 rad/s. The pay now rises from the first cm/s of motion.
- A wheel in the air is nearly free (90% relief) under a full sideways or turn request, because side-stepping needs it.
- Body tilt charge doubled.

**For tests:** `train.py --reward_weight NAME=W` changes one term's weight for a run, so a single term can be switched off (step 1 of "What next").

## What the month taught us

- **Speed came from the requests and the pay, not from new gait rewards.** Asking for high speed often and paying in proportion gave +1.2 m/s in 150 iterations.
- **Robustness came from training on weak, imperfect motors.** Nothing else lowered realistic falls reliably.
- **Speed and robustness trade against each other in every run.** Each extra 0.3 m/s so far came with self-collisions.
- **The best checkpoint is early** (iteration 75-150 of a fine-tuning stage). Longer runs drift: slower, or more self-collisions. Save often and score many.
- **A behaviour that is never requested and a posture that is never priced do not appear by themselves.** Both were learned in 150 iterations once they were.
- **Flat-ground tests are not enough.** stride_v1 looked clean on flat ground and fell in a third of the realistic trials.
- **One seed per run.** Differences of 2-3 falls or 0.1 m/s are noise.

## What next, in order

**Updated 2026-11-25:** the current plan, with measurements and paper evidence, is section 5 of `research/2026-11-25-speed-stability-guide.md`. The list below is the plan as of 24 Nov.

1. **Find where the agile stage loses its 0.4 m/s.** Four 150-iteration runs from model_75, each with one change: hip-speed charge off, wheel-placement charge off, no sideways lane, torque-limit charge off. Keep a change only with 0-2 realistic falls of 105, a clean gate box, and side-stepping and turning still working.
2. **Stride wheel line (43 rad/s) on top of the agile stage.** It gave the largest speed gain so far; the agile charges may hold the stance that stride_v1 lost.
3. **Measured motor curve.** The bench test of 21 Nov shows the real leg motors are 2-6 times stronger at speed than the simulated ones. Put it in the realistic evaluation first, then in training. This may lift the knee-speed limit that causes the torque saturation.
4. **Stability anchor.** Train with the best speed change from steps 1-3 while a fading pull holds the policy near a frozen model_150. It targets the drift seen in every continuation. It needs a small PPO addition and is untested on our robot.
5. **Small requests.** 0.3 m/s sideways and 0.5 rad/s on the spot are still answered by standing; lower the sideways lane's smallest requests.
6. **When the robot is available:** measure delay, sensor noise, turf drag and motor strength, then narrow the randomization to the measured values.

**Decision the team owes:** which checkpoint is judged at the end. agile_v1 model_150 is safe and follows every command at about 5.5 m/s on the leaderboard; stride_v1 model_150 scores 6.9 there and falls in about a third of realistic trials.

## Not verified

- Nothing has run on the real robot. The realistic evaluation's turf and motor values are calibrated guesses.
- Side-stepping and turning on the spot are stepping gaits scored only in simulation.
- Whether the hidden evaluation asks for sideways motion or turning at all is unknown.
- Why continued training loses robustness is not known; the anchor in step 4 treats the symptom.
