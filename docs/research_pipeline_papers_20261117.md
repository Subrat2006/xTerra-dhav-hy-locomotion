<!-- Reading list (2026-11-17), the follow-up to research_policy_reward_constraints_20261116.md: new papers for constraints, policy, reward, environment, training and testing, each checked against the problem-statement rules, from a deep-research run with 3-vote claim verification. -->
# More papers for the pipeline, checked against the problem-statement rules

**How this list was made.** A deep-research run: 5 search angles, 19 sources read, 92 claims extracted. 25 claims went through 3-vote adversarial checking, 22 survived and 3 were refuted. Claims that were found but not voted on, for budget reasons, are in tier B and labelled. We added two direct searches to cover the reward gap.
Papers already in `research_policy_reward_constraints_20261116.md`, `research_tricks_20261105.md` and `wheel_legged_rl_research.md` are left out.

**The rule check applied to every paper.** The policy must stay proprioceptive, with the 360-value actor input (60 × 6 frames) and 50 Hz. Action scales, limits and torques can't change, and wheel kd must stay ≤ 1.5. The 10 kg payload with its COM shift, the 250 N push and the 70° fall rule always apply.
- **TRAIN** = changes only training or the simulator. The deploy contract is safe.
- **NET** = changes the deployed network but keeps the 360 inputs. The architecture, `agent.yaml` and `final.pt` must change in the same commit.
- **NO** = would break a rule; use the idea only.

---

## Tier A: verified (3-vote checked)

### A1. MUJICA: the closest match to our robot (constraints, policy)
Li et al., *MUJICA: Multi-skill Unified Joint Integration of Control Architecture for Wheeled-Legged Robots*, arXiv May 2026, [2605.13058](https://arxiv.org/abs/2605.13058). Preprint, no code found. Five claims, all 3-0.
- **The robot:** a Unitree Go2-W. It is 16-DoF, wheels velocity-controlled, **fully proprioceptive, with a 6-frame history**, the same shape as ours.
- **TRAIN: DC-motor torque-speed constraint.** Each joint gets a speed-dependent torque limit, flat at low speed and falling linearly at high speed. The calf limit also depends on cos(joint position). Violations summed over all 16 joints form a **P3O constraint cost with its own critic**. Without it, more than 90% of thigh torque samples broke the limit and the real robot had motor faults. With it, violations fell below 3.5% and the motor protection never triggered.
  - **This is the most direct answer to our knee saturation:** 52% of steps in `2026-11-13_polish_dr_check`, which `torque_headroom` did not fix.
- **TRAIN:** the reward critic and the constraint critic both get privileged observations.
- **NET:** a GRU estimator reads the 6-frame history and predicts base velocity, collision probabilities, wheel-ground distance and a latent. It can read our 360 stack unchanged.
- **NO:** their skill-indicator input adds an observation, so drop it (we train one skill).

### A2. Calibrating the simulator from proprioceptive logs only (environment, testing)
- Miller, Yu, Brauckmann, Farshidian, *High-Performance RL on Spot: Optimizing Simulation Parameters with Distributional Measures*, arXiv 2025, [2504.17857](https://arxiv.org/abs/2504.17857). Wasserstein distance and MMD over joint position, joint velocity and action. Each command sequence runs 5 times on hardware and is replayed in sim. CMA-ES fits 8 friction and torque-speed parameters.
- Dao, Fern, *Simulator Adaptation for Sim-to-Real Learning of Legged Locomotion via Proprioceptive Distribution Matching*, arXiv Apr 2026, [2604.11090](https://arxiv.org/abs/2604.11090). They use 64 four-second Go2 runs (about 4.3 min) under random commands. They need no time alignment, motion capture or external sensors. CMA-ES fits static parameters, an action-delta network or a residual actuator net.
- **TRAIN (3-0).** Why it matters here: `CLAUDE.md` §6a already asks for "one hardware calibration run". These papers turn a few minutes of encoder, IMU and action logs from the current policy into fitted values for **knee no-load speed under battery sag, joint friction, and wheel drag and rolling resistance**. Those are exactly the parameters we now only guess ranges for in `polish_dr`.

### A3. RoboGauge: choosing which checkpoint goes on hardware (testing)
Wu et al., *Toward Reliable Sim-to-Real Predictability for MoE-based Robust Quadrupedal Locomotion*, RSS 2026, [2602.00678](https://arxiv.org/abs/2602.00678). Code: [RoboGauge](https://github.com/wty-yy/RoboGauge) (MIT), training [go2_rl_gym](https://github.com/wty-yy/go2_rl_gym). Voted 3-0, confidence medium.
- A sim-to-sim scoring framework **built on MuJoCo**. It scores tracking, safety and quality from proprioception, across terrains, difficulty levels and randomizations, and the authors report it predicts real performance better than in-training scores.
- **TRAIN/eval only.** Compare it with our `eval_realworld.py`. Its useful part is the method for checking that a sim score predicts real results, not its scenarios: it has no wheels and no sprint scenario.
- Correction to yesterday's list: the detailed MoE-actor description (history 5, load-balancing loss) was **refuted 1-2**. Read the paper before copying its architecture.

### A4. Policy architectures on a proprioceptive history (policy, NET)
All three keep our observation but retrain the network. Votes were mixed (2-1 and 3-0), so confidence is medium.
- **CTS: Concurrent Teacher-Student RL**, Wang et al. 2024, [2405.10830](https://arxiv.org/abs/2405.10830). The privileged teacher and the proprioceptive student train **at the same time** in one PPO run and share the policy and critic. There is no separate distillation stage. The student uses a 5-step history of the same signals we have. Venue probably RA-L, not confirmed.
- **SLR: Quadruped Locomotion without Privileged Information**, Chen et al. 2024, [2406.04835](https://arxiv.org/abs/2406.04835). A single PPO stage with no privileged critic. A history encoder produces a 20-dim latent trained with a triplet loss on a transition model. They used 10 steps, so 6 is untested.
- **Dai, Liu, Tang**, *Robust Locomotion Control of Quadrupedal Wheel-Legged Robots via Contrastive History-Aware RL*, MDPI Machines 14(5):568, 2026, doi [10.3390/machines14050568](https://doi.org/10.3390/machines14050568). HIM-style prototypical contrastive learning on a **wheel-legged** robot, deployed zero-shot on hardware. Lateral velocity error under disturbances fell from 0.24 to 0.13 m/s. Only the abstract was checked.
- **Advice:** CTS is the cheapest step up from our current asymmetric actor-critic, because it reuses our privileged critic inputs as the teacher.

### A5. Payload robustness (reward, environment)
- Chang et al., *Beyond Robustness: Learning Unknown Dynamic Load Adaptation for Quadruped Locomotion on Rough Terrain*, [2507.07825](https://arxiv.org/abs/2507.07825). The venue is listed as ICRA 2025, which conflicts with its July 2025 date, so check it.
  - **TRAIN:** the load is modelled as mass, friction, position and velocity. The critic sees the true load. The reward **1/(1+v_load), weight 2.0**, keeps the payload still and could be compared with our `payload_shake` term.
  - **NET:** a load estimator trained on a 15-step history. We would have to shrink it to 6 frames.
- Zhang et al., *HFPLP-DAAC*, [2506.00472](https://arxiv.org/html/2506.00472v1). A real Go2 carried 20 kg, against 7.5 kg for a fine-tuned DreamWaQ. **NO:** its hybrid force-position action and extra inputs break the action and observation rules. Use the idea only.

### A6. Soft ground contact for grass (environment), low confidence
Lee, Kim, Park, Park, Park, *Soft Contact Model for Robust Locomotion of Legged Robots*, ICRA 2025 workshop, [PDF](https://iscicra25.github.io/papers/2025-Lee-4_Soft_Contact_Model_for_Robus.pdf).
- The model: a per-foot spring-damper whose stiffness grows nonlinearly with depth (k_max is 1.5–2.5× k_min) and whose damping is asymmetric (c_up is 0.2–0.8× c_down), plus Stribeck friction. It is randomized per environment and phased in by a curriculum.
- **TRAIN**, with caveats: tested only in simulation (RaiSim), with feet and no wheels, at a 5000 Hz timestep. For us it would have to become a wheel sinkage and rolling-resistance model. Do not copy its extra history inputs.

### A7. Hound journal version (constraints): adds one detail
Shin et al., IEEE RA-M June 2025, [link](https://ramagazine.ieee.org/2025/06/24/reinforcement-learning-for-high-speed-quadrupedal-locomotion-with-motor-operating-region-constraints-mitigating-motor-model-discrepancies-through-torque-clipping-in-realistic-motor-operating-region/).
- Joint torque is converted to motor torque and **clipped to a trapezoidal torque-speed region**, not the rectangular URDF limits. This is TRAIN-only.
- **Correction to yesterday's list:** the "6.5 m/s on hardware" claim was **refuted 1-2** in this run. Treat it as contested.

---

## Tier B: found and fetched, claims NOT vote-checked

Use these as leads and read each paper before relying on it.

| Paper | Area | Idea | Fit |
|---|---|---|---|
| Mishra et al., **TransCurriculum**, arXiv Mar 2026, [2603.14156](https://arxiv.org/abs/2603.14156) | training | One curriculum over speed range, terrain and DR (friction, payload) together. A transformer teacher picks bins from reward history. Snippet: Go1 6.3 m/s in sim, 4.1 m/s on hardware; sim-to-real speed loss 27% → 18% against a speed-only curriculum. | TRAIN. Extends our 1-D speed cap |
| **HACL: History-Aware Curriculum Learning for Fast Locomotion**, arXiv 2025, [2505.18429](https://arxiv.org/abs/2505.18429) | training | A velocity-bin curriculum that predicts from reward history which bins are ready to widen | TRAIN |
| Yang et al., **Energy-Efficient Omnidirectional Locomotion for Wheeled Quadrupeds via Predictive Energy-Aware Nominal Gait Selection**, IROS 2025, [2601.10723](https://arxiv.org/abs/2601.10723) | policy, reward | A wheel+leg gait library and a power-prediction net pick a nominal gait; RL adds residuals | NO as built (gait library plus residual means a new action structure). Idea: a nominal leg-stroke prior |
| **Breaking speed scaling in quadrupedal robots via Huygens' coupled-pendulum dynamics**, arXiv 2026, [2609.13290](https://arxiv.org/html/2609.13290v1) | reward | **Speed-dependent weighting** between motion imitation and command tracking | TRAIN. Only if speed stalls again: `CLAUDE.md` §8 item 2 (a style reward toward a stroke, gated on speed) was overtaken by sprint_v2 |
| Zakka et al., **MuJoCo Playground**, 2025, [2502.08844](https://arxiv.org/abs/2502.08844) | training, environment | MJX-based; Go1 joystick trained flat with narrow commands and then widened; DR covers payload, kp/kd, and motor friction of 10% of max torque | TRAIN. Same simulator family as mjlab |
| Gai et al., **Continual RL for Quadruped Locomotion**, Entropy 2024, [link](https://www.mdpi.com/1099-4300/26/1/93); Minelli & Vassiliades [2311.06828](https://arxiv.org/abs/2311.06828) | training | Plain PPO fine-tuning forgets earlier skills. A cheap fix is to **keep replaying the old tasks**: keep low-speed, braking and stand lanes in every sprint or polish fine-tune | TRAIN. Relevant to model_75's braking getting worse (7.6 m against 4.8 m) |
| Gu et al., **Humanoid-Gym**, 2024, [2404.05695](https://arxiv.org/abs/2404.05695) | testing | The standard sim-to-sim gate before hardware | TRAIN/eval. We already do mjlab → CPU MuJoCo |

---

## What came back empty: no paper survived

- **Braking and stopping rewards.** No paper has a dedicated term. [2609.13289](https://arxiv.org/abs/2609.13289) only *evaluates* controlled deceleration; [2506.02835](https://arxiv.org/html/2506.02835v1) only argues that deceleration matters.
- **Rewards that take a wheeled-legged robot past its wheel-only speed.** No paper reports a blind wheeled-legged robot above 5.5 m/s. Our sprint_v2 result (5.3–5.6 m/s in sim) looks ahead of the published work.
- **PPO hyperparameters at scale, battery sag, actuator latency, and rolling resistance on turf:** no dedicated paper.
- **Simulators:** only RoboGauge and Playground use MuJoCo; the rest use IsaacGym, IsaacLab or RaiSim. History lengths differ (5, 10 and 15 against our 6).

## Suggested order, mapped to open work

1. **MUJICA's DC-motor constraint cost** (TRAIN) on top of polish_dr from model_75. It targets the knee saturation directly. If P3O is too much code, try it as a CaT termination first (see the 2026-11-16 list).
2. **Calibration run plus distribution matching** (TRAIN): log about 5 min of the current policy on the robot and fit the knee and wheel parameters with CMA-ES. This replaces the guessed ranges in `polish_dr`.
3. **Replay old lanes during fine-tunes** (TRAIN): check that braking and standing envs keep a fixed share in sprint and polish, then compare braking distance.
4. **CTS** (NET): only if an estimator is approved, since it changes the submission architecture.
