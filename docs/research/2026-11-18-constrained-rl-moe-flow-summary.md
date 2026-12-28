<!-- Deep-research summary: constrained RL (N-P3O, KAIST IPO, CaT), mixture-of-experts actor-critic, flow/diffusion policies and wheeled-legged RL, judged for the DHAV-1W policy. -->
---
type: research
subtype: deep-research
title: "Deep Research: constrained RL, MoE actor-critic, flow policies and wheeled-legged RL for DHAV-1W"
date: 2026-11-18
status: completed
confidence: 0.72
sources_count: 33
research_time: "about 15 min"
tags: [constrained-rl, n-p3o, cat, moe, flow-policy, wheeled-legged]
related:
  - 2026-11-18-constrained-rl-detail.md
  - ../paper_review_20261118.md
discovered_entities: []
created_by: /deep-research
---

# Deep research: what to take from constrained RL, MoE, flow policies and wheeled-legged RL

## The story in one page

Our policy has reached the point where its problems are about limits rather than about learning to move:
- the knee runs at its speed limit, and torque is saturated 13-14% of the time;
- joint position limits are crossed 4-9% of the time;
- the organizers have said that real joints which hit their limits are derated.

We handle all of this today with soft quadratic penalties. The literature on this exact setting is clear and consistent: penalties leave many small violations behind. Treating the limits as constraints removes almost all of them, at a small cost in reward.

In the ETH comparison on a wheeled ANYmal, plain PPO with penalties had 533 joint-speed violations per episode. N-P3O, a normalized constrained version of PPO, had 0.49 at 3% lower reward [1]. MUJICA saw the same on a wheeled Go2-W: over 90% of samples outside the motor's feasible torque-speed region without a constraint, under 3.5% with one, and real motor faults when it was missing [4].

The cheapest member of this family is CaT [3]. It turns each violation into a small probability that the episode ends at that step, inside unchanged PPO. It has public MIT code [9]. On Solo-12 it beat its authors' own N-P3O reproduction: reward 682.9 against 593.2, torque violations 0.5% against 8%. It also carried a real robot through parkour at 79-91% success. **CaT is the method to try first.** There is one catch we verified in our own code: rsl-rl 5.4 stores done flags as bytes, so CaT needs a 40-line subclass (details in the stream A detail file).

The two architecture ideas we asked about turn out to matter much less for us.
- **Mixture-of-experts (MoE).** The evidence is real but young. MoE-Loco gained 0.879 against 0.571 success over a same-size MLP across nine terrain and gait tasks [5]. But the follow-up that compared placements found MoE in the action output "prone to loss divergence", and it worked best in a history encoder [6]. Our deployed actor must be a plain 360-input network, so the only safe uses are in the critic, which is not exported, or in a teacher that is distilled into a plain MLP. rsl-rl 5.4 already ships a distillation algorithm, which we checked. None of the gains were measured on speed regimes, so first measure whether our standing, turning and sprinting commands even conflict.
- **Flow and diffusion policies.** These are the wrong investment with weeks left. The only locomotion evidence, FPO++ [7], claims higher training return than Gaussian PPO on velocity-tracking robots. It gives no tracking-error numbers, trains 1.2-3x slower, needs 5-64 integration steps per action, and lost to Gaussian PPO on motion tracking. Velocity tracking given a command is a one-answer problem, which is exactly where a Gaussian is enough.

The wheeled-legged literature has a surprising gap: **no paper we found drives a wheeled-legged robot faster than its wheels' rim speed** [8][4]. ETH's wheeled ANYmal reached 5.0 m/s against a 6.3 m/s rim limit. We run about 6.0 m/s against 3.87 m/s, so our sweeping gait has no published template. The transferable pieces are about limits and training at speed, not gaits:
- KAIST Hound (legged, 6.5 m/s on a treadmill) clips torque to the motor's operating region. We already do this: our motors are DC-motor models.
- Hound adds a diagonal-pair gait reward, and starts 25% of episodes from the previous episode's end state so the policy trains at speed [10].

What is still missing:
- no independent benchmark of CaT against N-P3O against Lagrangian methods;
- no paper on any of these methods at our speeds;
- no evidence on how a constraint on knee speed trades against top speed.

That last point is the one our first experiment must measure.

## Signal map

| Stream | Sources | Quality | Contradictions | Signal |
|---|---|---|---|---|
| A. Constrained RL (N-P3O, KAIST IPO, CaT, follow-ups) | 13 | 3 peer-reviewed papers read in full, public code, numbers | 2, both resolved | **STRONG** |
| B. MoE actor-critic for locomotion | 9 | 2 read in full; 4 only through summaries | 1 (placement) | MODERATE |
| C. Flow and diffusion RL policies | 14 | Peer-reviewed methods, but locomotion results are qualitative | 2 | MODERATE (directional for locomotion) |
| D. Wheeled-legged RL beyond MUJICA | 8 | 3 read in full; several from snippets | few | MODERATE (low end) |

Stream A has its own detail file: `2026-11-18-constrained-rl-detail.md`. B, C and D are covered here.

## Recommendations (precision matched to signal)

1. **Do: CaT terminations for joint limits** (stream A, STRONG and converging). Confidence high that violations fall; medium on the speed cost.
   - **Constraints:**
     - knee and thigh speed above a limit set just below no-load;
     - joint position outside its range;
     - torque demand above the DC-curve torque available at the current speed;
     - self-contact as a hard constraint (p_max = 1).
   - **Soft constraints:** p_max ramps from 0.05 to 0.25 over the stage.
   - **Code changes:**
     - pass δ to PPO through the step's extras;
     - multiply the reward by (1 − δ);
     - store done flags as floats;
     - never pass δ to the environment reset;
     - keep time-out bootstrapping as it is.
   - **Rewards:** shift or clip the total reward to stay ≥ 0, because CaT assumes it [3].
   - **Pass test:** a 150-iteration check from the best robust checkpoint. Joint position violations under 2%, torque saturation clearly below 13%, top speed within 0.2 m/s of the donor, and realistic-evaluation falls no worse.
   - **Effort:** S-M, 1-2 days.
2. **Plan B: N-P3O** if CaT leaves more than about 2% violations, or if we need per-constraint thresholds. There is no public code (the authors' repository is an empty stub [11]), so expect about 150 lines from the paper: a cost critic with a Softplus output, a second GAE on costs, normalized cost advantages, and κ ramped from 0.1 to 1. Effort M.
3. **Avoid PPO-Lagrangian and KAIST's IPO/TRPO.** Lagrangian reward ranged from 1.69 to 25.05 across initial multipliers [1]. IPO needs TRPO with a line search, and its authors found PPO less stable for their setup [2].
4. **Consider, after measuring: an MoE critic or an MoE teacher** (stream B, MODERATE and contradictory).
   - First measure the cosine similarity of actor gradients between standing/lateral/reverse batches and sprint batches (S).
   - Only if it is clearly negative, try a dense, command-gated MoE in the critic (M, no deploy risk), or an MoE teacher distilled into the 360-input MLP with rsl-rl's `Distillation` (M-L).
   - Never ship top-1 routing or MoE in the action head.
5. **Avoid flow and diffusion policies for this competition** (stream C, MODERATE and converging on "no gain for unimodal tracking"). Revisit only if the actor is shown to be capacity-limited and the hidden evaluator accepts TorchScript.
6. **Do: two cheap Hound-style training changes** (stream D, directional).
   - Start some episodes from the previous episode's end state, so the policy trains while already fast (Hound used 25% [10]).
   - Add the diagonal-pair gait reward (already #2 in `docs/paper_review_20261118.md`).
   - Both are S. The evidence comes from a legged robot, not a wheeled one.

## Stream B: MoE actor-critic (MODERATE)

**What exists.**
- **MoE-Loco** [5] (Go2, real robot):
  - an LSTM over the history, then 6 dense softmax experts in both actor and critic, with one gate shared by both;
  - the baseline is a same-size non-MoE network, and mixed-terrain success was 0.879 against 0.571;
  - gradient cosine between conflicting tasks rose from −0.132 to 0.278 with MoE;
  - experts specialised by gait.
- **MoE-CTS/RoboGauge** [6] (Go2, 4.01 m/s on flat ground):
  - MoE in the student's history encoder, with the command in the gate input and a load-balance loss;
  - placement ablation scores: encoder MoE 0.6713, actor-critic MoE 0.6509, no command in the gate 0.6519;
  - the action-side variants were "prone to loss divergence".
- **Others:**
  - a peer-reviewed 2026 wheel-legged biped paper used 2 top-1 experts in the actor and stayed stable where plain and 1.5x-wider PPO collapsed, in simulation only [12];
  - CMoE reports nearly uniform ("lazy") gating without gate supervision [13];
  - ScaleMoE (off-policy, under review) beat a 4096-wide critic with 8 experts of width 512 [14].
- **Not found:** any test of an MoE critic alone in locomotion PPO, any critic-width ablation for locomotion PPO, or any MoE on a wheeled quadruped.

**Conflict resolved.** MoE-Loco says actor-critic MoE works; MoE-CTS says it diverges more easily than encoder MoE. We side with MoE-CTS for our case. MoE-Loco relied on an LSTM front-end and a two-stage training scheme, which we cannot ship, and MoE-CTS ran the head-to-head comparison.

**Practical layer.**
- Code: RoboGauge links its training code from its project page [6]; we did not open it. MoE-Loco shows no code link.
- Cost: a dense 4-6-expert MoE adds a few small matrix products, which is negligible at 50 Hz.
- Deploy: only a plain MLP state dict is certain to load. TorchScript is accepted by the organizers' original driver but unverified for the hidden evaluator.
- Cheapest action: the gradient-conflict measurement, about half a day with a regime-labelled batch split.

**Adjacent topics:**
- PCGrad-style gradient surgery as a cheaper alternative to MoE;
- teacher-student distillation with DAgger over speed regimes;
- RoboGauge-style checkpoint selection.

## Stream C: flow and diffusion policies (MODERATE, directional for locomotion)

**What exists.**
- **FPO** (ICLR 2026) puts a flow-matching loss inside the PPO ratio [15].
- **FPO++** applies it to Go2, Spot, H1 and G1 velocity tracking with 4096 environments [7]:
  - it reaches higher return "almost always", but no numbers are given;
  - wall-clock: 19 vs 23 min to the same return on G1 locomotion, and up to 3x slower on motion tracking, where Gaussian PPO won;
  - training used 64 Euler steps, and the G1 deployment used 5;
  - zero-noise inference is deterministic;
  - code repository unconfirmed [16].
- **DPPO** [17] and **ReinFlow** [18] fine-tune pretrained diffusion or flow policies. ReinFlow's wall-time saving changed between versions (62.82% and 82.63%). NCDPO argues DPPO can be less sample-efficient than MLP PPO [19].
- **DiffuseLoco** [20] is offline imitation, not on-policy RL.
- **Multi-Loco** [21] gains 10-14% over PPO, but through a pretrained cross-embodiment model plus a residual, not through the policy class.

**Conflict resolved.** FPO++ wins on locomotion return but loses on motion tracking, and is slower in both. We treat its locomotion advantage as unproven for our purpose: the metric is training return, not tracking error or hardware success, and nobody has replicated it.

**Practical layer.**
- Porting cost is L: there is no mjlab or rsl-rl implementation, and expect 1.2-3x training time.
- Deploying it needs TorchScript (a fixed unrolled chain of 1-5 network calls), or a further distillation stage that its own authors list as future work.
- None of it addresses knee saturation, joint limits, drift or fragility.

**Adjacent topics:**
- consistency or one-step distillation of a flow teacher;
- symmetry-augmented PPO for drift (we already use mirror augmentation);
- action-noise structure such as state-dependent std as a lighter expressivity upgrade.

## Stream D: wheeled-legged RL beyond MUJICA (MODERATE, low end)

| Paper | Robot | Top speed | Limit handling | Useful for us |
|---|---|---|---|---|
| MUJICA [4] | Go2-W | 1 m/s (tested) | P3O DC-motor constraint, plus knee angle dependence | constraint evidence (see stream A) |
| ETH wheeled ANYmal [8] | ANYmal with wheels | 5.0 m/s (rim limit 6.3) | penalties | wheel friction randomisation; standstill reward branch; raw IMU over an estimator |
| KAIST Hound [10] | 45 kg legged | 6.5 m/s treadmill, 5.9 m/s track, 100 m in 19.87 s | motor-region torque clipping (we already have it) | 25% of episodes continue from the previous end state; diagonal gait reward; contact-velocity penalty |
| ATRos [22] | Go2-W | not reported | none | little |
| CTBC [23], FLORES [24] | wheeled biped / reconfigurable | not speed papers | — | little |

**Conflict.** None material. One gap: no published wheeled-legged gait exceeds rim speed, so nothing transfers for our sweep gait itself.

**Practical layer.** MUJICA, ATRos and ETH have no training code; Hound's code was not found. Everything usable here is a reward or curriculum change of effort S.

**Adjacent topics:**
- legged high-speed gaits (Hound, Cheetah bounding) for knee-speed management;
- learned wheel actuator networks (ETH's velocity-to-current model) once hardware data exists;
- turf-specific rolling resistance.

## Confidence assessment

- **Overall: 0.72.**
- **Stream A (constraints): high.** Three peer-reviewed papers read in full, public code, numbers that agree in direction. It falls short of very high because no study runs at our speeds and no independent benchmark exists.
- **Streams B and D: medium.** Several sources were read only through summaries.
- **Stream C (flow and diffusion): medium on the negative recommendation**, and low on any positive locomotion claim.
- **Not verified:**
  - the RoboGauge and FPO++ code links;
  - abstract-only papers from 2025-2026 (DeCap, lunar loco-manipulation, hexapod hierarchical constraints, ACPO);
  - whether the hidden evaluator loads TorchScript.

## Bibliography

**High credibility (+2 / +3)**
- [1] Lee et al., ETH — "Evaluation of Constrained RL Algorithms for Legged Locomotion" — https://arxiv.org/abs/2309.15430 (2023) — +2
- [2] Kim et al., KAIST — "Not Only Rewards But Also Constraints" (IEEE T-RO) — https://arxiv.org/abs/2308.12517 (2023) — +3
- [3] Chane-Sane et al., LAAS-CNRS — "CaT: Constraints as Terminations" (IROS 2024) — https://arxiv.org/abs/2403.18765 (2024) — +3
- [4] "MUJICA: Multi-skill Unified Joint Integration of Control Architecture for Wheeled-Legged Robots" — https://arxiv.org/abs/2605.13058 (2026) — +2
- [5] Huang et al. — "MoE-Loco: Mixture of Experts for Multitask Locomotion" — https://arxiv.org/abs/2503.08564 (2025) — +2
- [6] Wu et al. — "Toward Reliable Sim-to-Real Predictability for MoE-based Robust Quadrupedal Locomotion" (MoE-CTS, RoboGauge) — https://arxiv.org/abs/2602.00678 (2026) — +2; project https://robogauge.github.io/complete/
- [7] "Flow Policy Gradients for Robot Control" (FPO++) — https://arxiv.org/html/2602.02481v1 (2026) — +2
- [8] ETH — "Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots" (Science Robotics) — https://arxiv.org/abs/2405.01792 (2024) — +3
- [9] Gepetto — "constraints-as-terminations" code (MIT) — https://github.com/Gepetto/constraints-as-terminations — +2
- [10] Hound, KAIST — "Actuator-Constrained Reinforcement Learning for High-Speed Quadrupedal Locomotion" — https://arxiv.org/abs/2312.17507 (2023) — +2
- [12] He et al. — wheel-legged MoE (Frontiers in Robotics and AI) — https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2026.1788395/full (2026) — +3 (read through a summary)
- [13] CMoE — https://arxiv.org/pdf/2603.03067 (2026) — +2 (read through a summary)
- [15] McAllister et al. — "Flow Matching Policy Gradients" (FPO, ICLR 2026) — https://arxiv.org/abs/2507.21053 — +3
- [17] Ren et al. — "Diffusion Policy Policy Optimization" (ICLR 2025) — https://arxiv.org/abs/2409.00588 — +3
- [18] ReinFlow (NeurIPS 2025) — https://neurips.cc/virtual/2025/poster/119473 — +3
- [19] NCDPO — https://arxiv.org/html/2505.10482v3 (2025) — +2
- [20] DiffuseLoco (CoRL 2024) — https://arxiv.org/abs/2404.19264 — +3
- [21] Multi-Loco (CoRL 2025) — https://proceedings.mlr.press/v305/yang25a.html — +3
- [25] SoloParkour (CoRL 2024) — https://arxiv.org/abs/2409.13678 — +3
- [26] Yang et al. — "Safe Reinforcement Learning for Legged Locomotion" (IROS 2022) — https://arxiv.org/abs/2203.02638 — +3
- [27] MELA (Science Robotics 2020) — https://arxiv.org/abs/2012.05810 — +3 (abstract only)
- [28] CaT project page — https://constraints-as-terminations.github.io — +2

**Medium credibility (+1 / 0)**
- [11] Lee et al. code stub (README only) — https://github.com/junja94/cmdp_ppos — +1
- [14] ScaleMoE (anonymous ICLR 2026 submission, under review) — local PDF in the paper folder, no public URL — +1
- [16] FPO++ code (unconfirmed release) — https://github.com/amazon-far/fpo-control — 0
- [22] ATRos — https://arxiv.org/abs/2510.09980 (2025) — +1
- [23] CTBC — https://arxiv.org/html/2509.02986v3 (2025) — +1
- [24] FLORES — https://arxiv.org/html/2507.22345v2 (2025) — +1
- [29] CaR, "Constraints as Rewards" — https://arxiv.org/abs/2501.04228 (2025) — +1 (abstract only)
- [30] DeCap, "Smoothness as a Constraint" — https://arxiv.org/abs/2609.24552 (2026) — +1 (abstract only)
- [31] Safety-constrained whole-body loco-manipulation — https://arxiv.org/abs/2610.15486 (2026) — +1 (abstract only)
- [32] Adversarial Constrained Policy Optimization — https://arxiv.org/abs/2410.20786 (2024) — +1 (snippet only)
- [33] Whole-body constrained learning, hexapod — https://arxiv.org/abs/2506.05115 (2025) — +1 (abstract only)
