<!-- Literature review of the 29 papers in the team's paper folder: what each offers, and which parts fit our DHAV-1W policy under the organizers' fixed contract. -->
# Paper review: what we can use (2026-11-18)

All 29 unique PDFs in the paper folder were read in full. `2409.15780v4 (1).pdf` is a byte-identical copy of `2409.15780v4.pdf`.

Each paper was judged against the same two things:
- **Our contract:** the actor takes 360 inputs at 50 Hz; action scales and all joint, torque and speed limits are fixed; rewards, curricula, domain randomization, terminations, the critic and the algorithm are free.
- **Our open problems as of today:**
  - **P1:** top speed is about 6.0 m/s with payload.
  - **P2:** fast checkpoints are fragile in the realistic evaluation (13-28 falls in 35 rollouts for stride_v1 model_150/350).
  - **P3:** open-loop lateral drift.
  - **P4:** torque saturation of 13-14%, from the knee running at its speed limit.
  - **P5:** joint position limits are exceeded 4-9% of the time.
  - **P6:** we have no real-robot data.
  - **P7:** braking distance is long.

Page numbers are PDF pages. Numbers are the papers' own; **none of this has been tested on our robot.** Items marked *(checked)* were verified against our code today.

## Summary
- **Two cheap ideas address the two failures behind stride_v1.**
  - *Make the terrain curriculum speed-aware.* legged_gym demotes a robot that covers less than half of its commanded distance. We currently promote at 30% and demote only on falls, so a policy can pass hard terrain by slowing down.
  - *Reward two diagonal wheels on the ground at sprint speed.* Hound's diagonal gait reward was worth 0.5 m/s on hardware. Our own measurements say sharing the load raises rim speed from 2.56 toward 3.2 m/s.
- **The strongest evidence for the joint-limit and torque problems (P4, P5) is constraint-based RL.**
  - *CaT* (constraints as stochastic terminations) is about 20 lines inside PPO.
  - *N-P3O/P3O* adds a cost critic and was proven on wheeled-legged ANYmal and Go2-W. MUJICA reports real motor faults when this constraint is missing.
- **Lateral drift (P3) has three cheap levers:**
  - encoder-offset randomization (mjlab already has `dr.encoder_bias`);
  - a hip-symmetry penalty scaled by the forward command;
  - an auxiliary body-velocity head that is dropped at export, so the exported network keeps exactly the stock MLP shape.
- **For the hardware, the cheapest calibration is about 20-60 s of in-air joint chirps (PACE), plus under 5 min of normal runs (distribution matching).**
  - Four papers say broad randomization costs speed once the simulator is calibrated.
  - Two papers (Spot, ANYmal) found that a battery current or power cap, not the motors, limited real top speed. We do not model one.

## Recommendations, ranked

| # | What to do | Problems | Effort | Evidence | Confidence |
|---|---|---|---|---|---|
| 1 | **Speed-aware terrain curriculum:** demote below 50% of the commanded distance, promote on a full traversal, keep a mix of levels | P2, P1 | S | legged_gym [3] p4; ETH minimal-criterion filter [15] p21; overfitting to the final level [2] Table 7 | High: 3 papers agree, and it targets the measured stride_v1 failure |
| 2 | **Diagonal-pair contact reward** in sprint/stride (pay when only FL+RR or only FR+RL touch) | P1, P4 | S | Hound [13] Table I p4: 6.0 vs 6.5 m/s without/with it on hardware | Medium: one paper, but it matches our own rim-speed measurement |
| 3 | **CaT terminations** for knee speed, joint position, torque-curve shortfall and self-contact. Soft p_max ramps 0.05 to 0.25; self-contact is hard (p_max = 1). Total reward must be ≥ 0 | P4, P5 | S-M | CaT [14] Eq. 6-7, Table II; same 50 Hz, 5 ms and 512-256-128 setup as ours | Medium-high |
| 4 | If CaT is not enough: **N-P3O** (indicator costs, normalized cost advantage, κ = 1, Softplus multi-head cost critic) | P4, P5 | M | [11] Table II: 0.49 vs 533 violations per episode, on a wheeled ANYmal; MUJICA [26] p6; [10] | High: 3 papers agree; critic-side only |
| 5 | **Encoder-offset randomization** ±0.02 rad (mjlab `dr.encoder_bias`, *checked*) | P3, P6 | S | Walk These Ways [5] p11; UAN [18] Table II | Medium |
| 6 | **Hip-symmetry penalty** (\|q_FL,hip + q_FR,hip\| + \|q_RL,hip + q_RR,hip\|) × \|v_x,cmd\|/\|v_cmd\| | P3, P5 | S | MoE-CTS [24] Eq. 4; abad mirror term in [27] Table I | Medium: 2 papers |
| 7 | **Auxiliary body-velocity head** on the actor during training, dropped at export (the exported `mlp.N` weights keep their shape) | P3, P6 | M | MUJICA [26] p6, HIM [12] Table 4 (velocity loss matters most), DreamWaQ [8], [4] Table IV | Medium. A full estimator *feeding* the actor would need TorchScript export; see Conflicts |
| 8 | **Evaluation upgrades:** worst-50% mean and geometric mean over metrics, emergency-stop and diagonal step-change goals, a friction sweep from 0.2 to 1.0, a stability integral ∫(ω_pitch² + ω_roll²) | P2, P7 | S | RoboGauge [24] p4-5, p12; [27] p5 | Medium |
| 9 | **Command sampling** for the hidden evaluation: 10% stand, 20% at the limits on all axes, 20% max yaw at zero speed, resampling probability 0.005 per step | P7, P2 | S | [24] p14 (+11% score); [15] p14 | Medium |
| 10 | **Push and randomization ramps gated on success**, one difficulty axis at a time, with a long final all-hard stage | P2 | S | Guided curriculum [2] Tables 2, 6 (69.5 vs 15.2 against fixed decay) | Medium. Our stage order is close already |
| 11 | **State-anchored tracking target:** reward and critic track within current speed ±1 m/s (ACS) | P1, P2, P7 | S | [27] p5: 12.4 vs 11.0 m/s, and better stability | Medium: one paper. Test on a fraction of envs |
| 12 | **Velocity reward with a standstill branch** (2·exp(−2\|v\|²) when the command is 0) plus a clipped progress term | P7, P1 | S | ETH [15] Eq. 14 | Low-medium: compare with our terms first |
| 13 | **Wheel viscous and Coulomb friction randomization** per wheel, given to the critic | P3, P6 | S | ETH [15] p17 | Medium |
| 14 | **Model a power or battery-current cap**, randomized: \|τ\|ᵀ\|q̇\| ≤ P_max | P1, P4, P6 | S | UAN [18] Eq. 6; PACE [22] p19 (4 m/s in sim, 3 m/s real, from a 32 A cap); Spot [20] p5 | Medium-high that the risk is real; the value is unknown until measured |
| 15 | **Hardware calibration once the robot is available** (details below) | P6, P1, P3 | M | PACE [22], distribution matching [25], Spot [20] | High |

## Hardware calibration plan (from papers 19-25)
1. **On a stand:** chirp each leg joint at its deployment kp/kd, 0.1 to 10 Hz over 20-40 s, logged at the highest rate available. Free-spin each wheel up and down. Fit armature, viscous damping, Coulomb friction, joint bias and one global delay with CMA-ES (PACE [22] p7-12).
   - Do not fit PD gains or saturation [22] p8.
   - Their delay was 7.5 ms, and the CAD thigh inertia was off by 240% [22] p18.
2. **On turf:** a few stable runs, under 5 min in total. Match per-dimension 1D Wasserstein distances of joint position, joint velocity and action between sim and real ([25] p3-4). Fit static parameters first; add a residual network only for the wheels if static parameters fail ([25] p7-8).
   - Do not use runs that fell; they break the fit ([25] p9).
3. **Drift test:** stand, hold a constant command for 4 s, tape-measure the final x and y, in each direction ([25] p8).
4. **Observation noise:** take an FFT of logged IMU and encoder data from a calm gait ([20] p3).
5. **Power limit:** log the battery current in a sprint ([22] p19).
6. **Then narrow the randomization around the measured values,** and re-fine-tune with actor learning rate 1e-5, entropy 0 and the standard deviation kept fixed ([18] p4). We already start warm starts at 1e-5.

## What the papers confirm about our current setup
- **Our stack matches the standard high-speed quadruped recipe:**
  - asymmetric privileged critic ([13], [17], [8], [27]);
  - a 512-256-128 ELU actor at 50 Hz with 5 ms physics ([14], [3], [8]);
  - a performance-gated speed curriculum ([4], [5], [27]);
  - modelling the motor torque-speed curve ([13], [27], [26]).
- **Time-out bootstrapping is on** *(checked: mjlab passes `time_outs` and rsl-rl uses them)*. legged_gym measured +10-20% reward from it ([3] p12).
- **Our PPO settings already match** *(checked)*: an adaptive learning rate with KL target 0.01, and 48 steps per robot per update (minimum 25, [3] p3).
- **`torque_headroom` already gives braking torque more room than motoring** *(checked: the curve term is sat·(1 − sign(τ)·ω/ω_nl))*. This matches Hound's motor operating region ([13] p2-3).
- **Motor strength is already randomized per joint in polish_dr** *(checked)*. ASAP recommends this because left and right motors differ ([17] p11).
- **The speed-versus-robustness trade-off is a known effect** ([4] Fig. 5, [5] Fig. 1, [6] p4 "DR trades optimality for robustness"). An estimator closes most of the gap in RMA (73.5% vs 62.4%, [6] Table II).
- **Expect turf to cost speed:** Hound ran 6.5 m/s on a treadmill and 5.9 m/s on a soft track ([13] p7).

## Conflicts between papers
- **How wide the randomization should be.** Four sim-to-real papers say broad randomization makes policies conservative once the simulator is calibrated:
  - SPI-Active [21] p8 ("heavy DR" was worse);
  - PACE [22] p9;
  - Spot [20] p5;
  - ASAP [17] p2.

  Paper 2609.13289 [27] p2 says the same about the speed ceiling, and RALL [9] Table IV found wider randomization often did worse. Against this, RMA [6] and our own realistic evaluation show that narrow training breaks on bad days.
  - *Assessment:* both hold. Keep the current ranges until there is hardware data, then narrow around measured values.
- **Which constraint method.**
  - CaT beat N-P3O on Solo-12 flat ground: reward 682.9 vs 593.2, torque violations 0.5% vs 8% ([14] Table II).
  - N-P3O has the wheeled-legged hardware evidence ([11]), and MUJICA used P3O ([26]).
  - *Assessment:* try CaT first because it is cheaper; keep N-P3O as the fallback.
  - CaT needs total reward ≥ 0 ([14] p2). Our penalties make it negative at times, so shift or clip it.
- **Whether a state estimator helps.** HIM [12], DreamWaQ [8], MUJICA [26] and Rapid Locomotion [4] say an explicit velocity estimate matters. The ETH wheeled ANYmal paper found a blind policy on raw IMU more robust than relying on an estimator ([15] p4).
  - *Assessment:* an auxiliary head dropped at export (#7) gets the representation benefit without trusting the estimate at run time.
- **Deploy contract for new architectures.** *(checked)* The organizers' original driver (`git show 7ebf09f:scripts/sim2sim_mujoco_dhav1w.py`, around line 705) also loads a TorchScript policy. So an estimator or mixture-of-experts network over the same 360 inputs could be exported that way. **Unverified** whether the hidden and final evaluators accept it; ask before relying on it.

## Per-paper verdicts

| # | Paper | Robot | What to take | Verdict |
|---|---|---|---|---|
| 1 | Self-Supervised Active Domain Randomization, [arXiv 2002.07911](https://arxiv.org/abs/2002.07911) | Ergo arms | Check that the worst randomization combination is still feasible at the commanded speed (p7) | Maybe (idea only) |
| 2 | Guided Curriculum Learning, [arXiv 2010.03848](https://arxiv.org/abs/2010.03848) | biped | Success-gated, one-axis-at-a-time stages; push ramp from 50 to 1000 N; keep a mix of levels | **Use** (#10, #1) |
| 3 | Learning to Walk in Minutes (legged_gym), [arXiv 2109.11978](https://arxiv.org/abs/2109.11978) | ANYmal C | Distance-based terrain curriculum with loop-back; PPO settings (already match) | **Use** (#1) |
| 4 | Rapid Locomotion, [arXiv 2205.02824](https://arxiv.org/abs/2205.02824) | Mini Cheetah | 2D (v_x, ω_z) grid curriculum; system identification gives 3.81 vs 2.49 m/s real at a 6 m/s command | Maybe |
| 5 | Walk These Ways, [arXiv 2212.03238](https://arxiv.org/abs/2212.03238) | Go1 | Joint-calibration ±0.02 rad and gravity-offset randomization; multiplicative reward r_task·exp(0.02·r_aux) | **Use** (#5); behavior inputs: No |
| 6 | RMA, [arXiv 2107.04034](https://arxiv.org/abs/2107.04034) | A1 | Re-sample friction mid-episode (p = 0.004 per step); penalty curriculum k_{t+1} = k_t^0.997 | Maybe; the adaptation module needs 0.5 s of history and we have 0.12 s |
| 7 | Safe RL for Legged Locomotion, [arXiv 2203.02638](https://arxiv.org/abs/2203.02638) | A1 | Near-fall trigger set as a termination (\|roll\| or \|pitch\| > 0.26 rad and others) | Maybe; recovery-policy switching: No |
| 8 | DreamWaQ, [arXiv 2301.10602](https://arxiv.org/abs/2301.10602) | A1 | Velocity plus latent estimator over 5 frames | Maybe (#7) |
| 9 | Risk-Averse Policy Learning (RALL), [arXiv 2308.09405](https://arxiv.org/abs/2308.09405) | Aliengo | CVaR distributional critic (critic only) | Maybe, for P2 |
| 10 | Not Only Rewards But Also Constraints, [arXiv 2308.12517](https://arxiv.org/abs/2308.12517) | Raibo and others | Probability-style constraint costs; multi-head cost critic | Use with #4 |
| 11 | Evaluation of Constrained RL for Legged Locomotion, [arXiv 2309.15430](https://arxiv.org/abs/2309.15430) | ANYmal, wheeled ANYmal | N-P3O; train with limits tighter than the hardware; indicator vs squared costs | **Use** (#4) |
| 12 | Hybrid Internal Model, [arXiv 2312.11460](https://arxiv.org/abs/2312.11460) | A1, Go1, Aliengo | Ablation: the velocity loss matters most | Maybe (#7) |
| 13 | Actuator-Constrained RL for High-Speed Locomotion, [arXiv 2312.17507](https://arxiv.org/abs/2312.17507) | Hound, 45 kg | Diagonal gait reward; touchdown-velocity penalty; continue 25% of episodes from the previous state | **Use** (#2) |
| 14 | CaT: Constraints as Terminations, [arXiv 2403.18765](https://arxiv.org/abs/2403.18765) | Solo-12 | Stochastic terminations from violation size | **Use** (#3) |
| 15 | Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots, [arXiv 2405.01792](https://arxiv.org/abs/2405.01792) | wheeled ANYmal | Standstill-branch velocity reward; wheel friction randomization; minimal-criterion terrain filter | **Use** (#12, #13, #1) |
| 16 | Barrier-Based Style Rewards, [arXiv 2409.15780](https://arxiv.org/abs/2409.15780) | Hound | Relaxed log-barrier in place of quadratic soft limits | Maybe (P5) |
| 17 | ASAP, [arXiv 2502.01143](https://arxiv.org/abs/2502.01143) | G1 humanoid | Action-noise randomization (β 0.025-0.2); per-side motor randomization (already have) | Maybe; delta-action model: No (needs motion capture) |
| 18 | Bridging the Sim-to-Real Gap for Athletic Loco-Manipulation (UAN), [arXiv 2502.10894](https://arxiv.org/abs/2502.10894) | B2 with arm | Power cap; encoder-offset randomization; fine-tuning recipe | **Use** (#14, #5, calibration step 6) |
| 19 | MoE-Loco, [arXiv 2503.08564](https://arxiv.org/abs/2503.08564) | Go2 | Measure gradient conflict between sprint and maneuver batches before building any mixture of experts | Maybe (diagnostic only) |
| 20 | High-Performance RL on Spot, [arXiv 2504.17857](https://arxiv.org/abs/2504.17857) | Spot | Fit friction and torque-speed by distribution matching; noise model from FFT; 3.8 to 5.2 m/s real | **Use** (calibration) |
| 21 | SPI-Active, [arXiv 2505.14266](https://arxiv.org/abs/2505.14266) | Go2 with 4.7 kg, G1 | tanh actuator saturation as randomization; heavy randomization was worse | Maybe |
| 22 | PACE: Systematic Sim-to-Real Transfer, [arXiv 2509.06342](https://arxiv.org/abs/2509.06342) | ANYmal and 12 more | In-air chirp system identification in 20-60 s; current cap caps speed | **Use** (calibration step 1) |
| 23 | ATRos, [arXiv 2510.09980](https://arxiv.org/abs/2510.09980) | Go2-W | No quantitative results; energy reward not specified | No |
| 24 | MoE-CTS and RoboGauge, [arXiv 2602.00678](https://arxiv.org/abs/2602.00678) | Go2 | Hip-symmetry reward; extreme command sampling; worst-case scoring | **Use** (#6, #8, #9) |
| 25 | Simulator Adaptation via Proprioceptive Distribution Matching, [arXiv 2604.11090](https://arxiv.org/abs/2604.11090) | Go2 | Under 5 min of data; 1D Wasserstein cost; tape drift test | **Use** (calibration step 2) |
| 26 | MUJICA, [arXiv 2605.13058](https://arxiv.org/abs/2605.13058) | Go2-W | DC-motor constraint with P3O; motor faults without it; velocity was the most important estimator target | **Use** (#4, #7) |
| 27 | Extending the Speed Limit via Actuator Modeling and Adaptive Command Scheduling, [arXiv 2609.13289](https://arxiv.org/abs/2609.13289) | BlackPanther2 | Adaptive command scheduling with Δv = 1 m/s; stability integral; abad mirror term; weaker-than-modelled torque at high speed as randomization | **Use** (#11, #8, #6) |
| 28 | ScaleMoE (anonymous ICLR 2026 submission; local file `7537_ScaleMoE_Mixture_of_Exper.pdf`, no public link) | simulation only, off-policy | A wider critic is safe because the critic is not exported (256 to 1024 helped) | Maybe (critic only) |
| 29 | BeeTLe (ICRA 2025; local file `Fransen_ICRA252025App.pdf`, no arXiv id) | hexapod | Recurrent gating over per-terrain experts; lost speed on flat ground | No |

Citation numbers in [brackets] throughout this review are the row numbers of this table.

## Not for us, and why
- **New actor inputs** (behavior parameters, gait clocks, height maps): Walk These Ways [5], barrier-style gait clock [16], legged_gym height scan [3]. The 360-input layout is fixed.
- **Recurrent networks in the deployed policy** (MoE-Loco's LSTM, BeeTLe's RNN, the ETH GRU student): they can't be packed into a feed-forward network over 360 inputs.
- **Motion-capture-based calibration** (ASAP delta-action model, SPI-Active cost): we don't have motion capture, and ASAP broke two robots collecting its data ([17] p8).
- **Deploy-time filters or switches** (10 Hz observation filter [27], CVaR/normal policy switch [9], recovery policy [7]): they change the deploy pipeline.

## Confidence assessment
- **Overall: medium.** Every recommendation is a paper result on a different robot. None has been tried on DHAV-1W.
- **High confidence:** #1, #4 and #15 (three or more papers agree, and they fit our measured problems).
- **Medium:** #2, #3, #5-#11, #13, #14.
- **Low-medium:** #12.
- **Limits of this review:**
  - Some table cells were garbled by text extraction; per-term reward weights from Walk These Ways were left out because of it.
  - Values a paper does not state are marked as such: γ in [4], κ and δ in [26], and the expert sizes in [24].
  - Freshness: all papers are older than a month, so recency adds nothing; the ranking rests on authority (peer-reviewed or arXiv research) and on agreement between papers.

## Suggested order
1. **Now, in one 150-iteration check each, from the best robust checkpoint:**
   - #1 speed-aware terrain curriculum;
   - #2 diagonal-pair contact reward;
   - #5 and #6 encoder offset plus hip symmetry (as one change, because both target drift).
2. **Next:** #3 CaT terminations on knee speed, joint position, torque shortfall and self-contact, with the reward shifted to ≥ 0. Compare it with the current soft penalties on joint-limit time, saturation and speed.
3. **Alongside:** #8 and #9 in `scripts/eval_realworld.py`, so every pick uses worst-case scoring.
4. **When the robot is available:** the hardware calibration plan, then narrow the randomization.

## Corrections (2026-11-19 re-read)
The PDFs were read again on 2026-11-19 with narrower questions. Where this section and the text above disagree, this section holds. Figures could not be read as text.

- **N-P3O [11]:** kappa = 1 appears only in its flat-terrain comparison. The only stated schedule is kappa_i = min(0.2, 0.1 x 1.0004^i). It trains from scratch, with limits at 75% of hardware, zero budgets, commands up to 2 m/s and two penalty terms. On hardware it still broke speed and torque limits at times. An indicator cost gave reward 24.15 and 0.53 violations; a squared cost gave 24.71 and 2.77.
- **No paper adds constraints to a trained policy**, and none reports what fine-tuning does to robustness.
- **Kim et al. [10]:** budget 0.025 per constraint; deployed policies sit at 1-2% violations. Its orthogonal-velocity cost covers vertical speed and roll/pitch rate, not lateral or yaw drift.
- **CaT [14]:** its reward has no penalty terms; "reward at least 0" is an assumption, and its stated fix is adding a constant.
- **HIM [12]:** the velocity loss is not the most important one: stairs success is 100% with both losses, 80% without the velocity loss and 55% without the latent loss.
- **Spot [20]:** no power-cap formula or number; it says only that power limits were not modelled and that braking torque in swing was overestimated. Its speed gain (3.8 to 5.2 m/s) came from fitting friction and the torque-speed curve.
- **UAN [18]:** its power limit (Eq. 6) covers the arm joints only and gives no value. Its encoder offset is printed as 0.05 rad, not 0.02. It retains the std when fine-tuning and takes the entropy bonus from 0.01 to 0.
- **Distribution matching [25]:** fine-tunes with the std fixed at 0.5.
- **PACE [22]:** the 4 m/s (sim) against 3 m/s (hardware) gap came from a 32 A battery limit that was not modelled. Its 32% CoT figure compares two robots, not randomization on and off. Entropy bonus 2e-3 falling to 5e-4.
- **SPI-Active [21]:** heavy randomization was worse on most tasks but better on attitude tracking. Real motors gave 20-26% less torque than commanded near the limit; modelling that as a plain strength factor did worse than no model.
- **ASAP [17]:** its motor-asymmetry and action-noise results are simulator-to-simulator, not hardware.
- **Hound [13]:** 6.0 against 6.5 m/s is one best run per variant on a treadmill; 5.9 m/s on a track. It starts 25% of episodes from the previous end state, limits command steps to 2 m/s, and uses strong action-rate charges (-2.5 and -0.8).
- **Speed-limit paper [27]:** adaptive command scheduling changes the command the actor sees (current speed +- 1 m/s), not only the reward. A linear motor curve overestimated torque near no-load speed and cost 0.7 m/s.
- **Rapid Locomotion [4]:** gamma is 0.99; 5.46 m/s in sim against 3.81 on hardware, cause "uncertain".
- **MUJICA [26]:** its motor faults came from climbing a platform at a joint limit, not from running.
- **Sim-to-hardware speed:** Rapid Locomotion kept 70%, PACE 75%, Hound 91%.
