<!-- Deep-research detail file for stream A: N-P3O, KAIST IPO constraints and CaT in implementation detail, with a port plan for our rsl-rl 5.4 PPO. -->
---
type: research
subtype: deep-research-detail
title: "Constrained RL for DHAV-1W: N-P3O, KAIST IPO and CaT in detail"
date: 2026-11-18
status: completed
confidence: 0.80
sources_count: 13
tags: [constrained-rl, n-p3o, cat, ipo, rsl-rl]
related:
  - 2026-11-18-constrained-rl-moe-flow-summary.md
created_by: /deep-research
---

# Constrained RL: N-P3O, KAIST IPO and CaT, and how to put one into our PPO

## Why this matters for us
Three numbers say penalties are no longer enough:
- the knee is at its speed limit, and torque is saturated 13-14% of the time;
- joint position limits are crossed 4-9% of the time in stride_v1;
- the organizers say joints that hit their limits are derated on the real robot.

Our soft quadratic penalties are exactly the "PPO" baseline in the ETH study. That baseline averaged 533 violations per episode, against under 1 for every constrained method [1].

## N-P3O (Lee et al., ETH) [1]

**What it changes in PPO.**
- **Starting point:** P3O adds a hinge on a clipped cost surrogate, L = L_clip_R − Σ κ_i · max(0, L_viol_i). Here L_viol_i is the clipped cost surrogate plus (1 − γ)(J_Ci − ε_i).
- **The N in N-P3O:** both the reward advantage and each cost advantage are normalized per batch. As a result, κ = 1 weighs reward and cost equally, and rare violations still give a usable gradient.
- **Threshold:** all ε_i = 0, so each constraint means "no violation".

**Costs (all non-negative):**

| Constraint | Cost |
|---|---|
| Joint speed | 1 if any joint is over its limit |
| Torque | 1 if any joint is over its limit |
| Hip position | 1 if outside its range (hips only, to prevent self-collision) |
| Body contact (wheels excluded) | 1 on any contact |
| Command smoothness, first and second differences | max(0, \|Δq_des\| − threshold); thresholds are half the speed limit and that value / dt |

- Indicator, joint-count and ReLU costs all reach 0.5-1.0 violations per episode. A squared ReLU allows 2.77, though with smaller overshoot (Table IV).

**Cost critics.**
- Two separate networks: one for the two smoothness costs, one for the sum of the rest.
- A Softplus output, which cut torque violations from 0.28 to 0.05 at equal reward (Table V).
- The KAIST paper instead uses one backbone with K heads: 0.1 M against 1 M parameters, 0.23 s against 0.56 s, similar accuracy [2]. Either works. For us the multi-head form is simpler.

**Schedule.**
- κ starts at 0.1 and grows by ×1.0004 per iteration. The final value is reported as κ = 1 (Table III), while the appendix prints a cap of 0.2. We take κ = 1 as the final value.
- An entropy coefficient that decays.

**Results.**
- ANYmal C, joint speed capped at 6 rad/s: PPO 24.96 reward and 533.4 violations, against N-P3O 24.13 and 0.49.
- P3O needed κ = 120 to get near 1 violation.
- PPO-Lagrangian reward ranged from 1.69 to 25.05 depending on the initial multiplier.
- Overhead: policy update 0.118 → 0.185 s per iteration.
- Hardware (wheeled ANYmal):
  - it slows before stepping off a 20 cm block, where PPO speeds up;
  - torque stays within limits;
  - lateral tracking error 0.276 against 0.296 m/s;
  - limits were trained tighter than the hardware (6 against about 8 rad/s, 75 against about 100 Nm).

**Code.** The footnoted repository returns 404. The nearby `cmdp_ppos` has only a README [11]. Nobody has published an implementation, so a port starts from the paper.

## KAIST constraints framework (IPO, TRPO) [2]

- **Rewards and constraints:** only 3 rewards (tracking, torque, smoothness) and 11 constraints.
  - **6 probability constraints:** joint position, speed and torque, body contact, CoM, gait. The cost is 1/n_joints per violating joint, with a limit of about 0.025.
  - **5 average constraints:** orthogonal velocity at most 0.35 m/s, contact velocity, foot clearance, foot height, and a symmetry L1 at 0.1.
- **Optimization:** a log barrier, maximize J + Σ log(d_k − J_Ck)/t with t = 100.
  - Adaptive thresholds: d_k = max(d_k, J_Ck + α·d_k) with α = 0.02, so the policy always sits in a widened feasible region.
  - A gentle barrier (small t) costs tracking reward. A large t or α lets constraints slip, e.g. orthogonal velocity reached 0.44-0.45 against a 0.35 limit.
- **Why TRPO:** stability under a line search. The authors tried PPO and saw "a trade-off in training stability", with no numbers given.
- **Results:** the same 3 rewards transferred across 7 robots. Hardware: 2 m/s on grass, 1 m/s on a 32° slope.
- **Code:** no public code.
- **Verdict:** the ideas carry over (probability-style costs, a multi-head cost critic, an orthogonal-velocity constraint against drift). The optimizer does not.

## CaT: constraints as terminations [3]

**Algorithm.**
- Each step gets a termination probability δ = max_i p_i^max · clip(c_i⁺ / c_i^max, 0, 1).
  - c_i⁺ is the positive part of the signed violation.
  - c_i^max is a moving average of each batch's largest violation.
- PPO then sees reward × (1 − δ) and a done flag of δ; the episode is not actually reset.
- No extra critic and no change to the loss.

**Setup.**
- Solo-12, 4096 environments, 50 Hz, 5 ms physics, actor and critic 512-256-128 ELU: the same as ours.
- More than 60 constraints, split into two groups:
  - **hard** (p_max = 1): knee or base contact, foot contact force;
  - **soft** (p_max ramped 0.05 → 0.25): torque, joint speed and acceleration, action rate.
- Style constraints apply on flat ground only. Making them always active dropped real success to 34.4%.

**Results.**
- Flat ground: reward 682.9 with 0.5% torque violation, against the authors' N-P3O at 593.2 and 8%.
- Hard-only and plain early termination learned nothing.
- Real parkour: 79.4% success with tracking rewards, 90.6% with tracking as a constraint.
- SoloParkour reused it on hardware, with violations square-rooted to soften extremes and 85% real success [25].

**Caveats.**
- CaT assumes reward ≥ 0. Ending a negative-reward episode early would *raise* the return.
- The N-P3O comparison used the authors' own dense-cost reproduction, so it may favour CaT.

**Code.** MIT licence, Isaac Lab with RL-Games, not rsl-rl [9].

## Verified facts about our stack (checked 2026-11-18)

- **Torque clipping is already in place.** The simulator already clips torque to the DC-motor curve (`DcMotorActuatorCfg` in `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py`); this is Hound's operating-region clipping.
- **Our `torque_headroom` penalty** already gives braking torque more room than motoring torque.
- **rsl-rl 5.4 stores done flags as bytes:** `storage/rollout_storage.py:152` (`torch.zeros(...).byte()`). A fractional δ would be stored as 0, and CaT would silently do nothing.
- **GAE uses `1.0 - st.dones[step].float()`** (`algorithms/ppo.py:177`), so float done flags work once they are stored as floats.
- **Time-out bootstrapping** adds γ·V to the reward of timed-out steps (`ppo.py` around line 151). Under CaT this must stay outside the (1 − δ) scaling.
- **The installed rsl-rl has no cost critic and no constrained algorithm.** It does ship `algorithms/distillation.py`.

## Port plan for CaT (effort S-M, about 1-2 days)

1. **Environment side** (our mjlab task):
   - Compute signed violations each policy step:
     - knee and thigh speed minus a limit, e.g. 0.95 × no-load;
     - joint position outside its range, with a small margin;
     - torque demand minus the DC-curve torque available at the current speed.
   - Keep a per-constraint moving-average maximum and compute δ per robot.
   - Put δ into the step's `extras`.
   - Self-contact already terminates the episode, so it stays a real termination.
2. **Algorithm side:** a subclass of rsl-rl's PPO, used from `xterra_loco/mjlab/rl/runner.py`.
   - Allocate `storage.dones` as float.
   - In `process_env_step`, before time-out bootstrapping:
     - set `rewards *= (1 − δ)`;
     - set `dones = max(real_dones, δ)`.
   - Keep resets driven by the environment's real done flags. The actor's `reset(dones)` must still see only the real ones; it is harmless for an MLP, but keep it clean.
3. **Rewards:** shift the per-step total to be ≥ 0. Either drop the soft penalties that the constraints replace (joint position, joint speed, torque headroom), or add a constant. Log the share of steps where the reward is negative.
4. **Schedule:** p_max ramps 0.05 → 0.25 over the first part of the stage.
5. **Test:** a 150-iteration check from the best robust checkpoint, judged on our scorecard, the gate box and `eval_realworld.py`. Pass marks:
   - joint position violations under 2%;
   - torque saturation clearly below 13%;
   - speed within 0.2 m/s of the donor;
   - realistic falls no worse than the donor.
6. **Logging:** per-constraint violation rate and mean δ, so the experiment folder shows what the constraint cost.

## Port plan for N-P3O (plan B, effort M, about 150 lines)

- Add K cost channels to rollout storage, plus cost values, returns and advantages.
- Run a second GAE on the costs.
- Use a multi-head cost critic with a Softplus output that reads the privileged critic observations.
- Normalize per batch, use the Eq. 16 loss, and ramp κ from 0.1 to 1.
- Mirror augmentation must cover the cost critic's inputs, the same way it covers the value critic's.

## Practical layer

- **Cost:** CaT is free in compute. N-P3O adds about 0.07 s per iteration [1], negligible against our 4-5 s iterations.
- **Code available:** CaT yes [9], under MIT, but on Isaac Lab, so we port the idea rather than the code. N-P3O no.
- **What we can do this week:** the CaT check above.

## Conflicts and how they are resolved

- **CaT against N-P3O.** CaT's win came from the authors' own reproduction with dense costs; N-P3O's own paper uses indicator costs. Choose CaT first because it is cheaper and has code, not because it is proven better.
- **κ cap 0.2 against κ = 1.** Take κ = 1, as reported in the results table.
- **PPO unstable (KAIST) against PPO stable (ETH, CaT).** Take PPO as workable: two independent groups ran constrained PPO stably on hardware, and KAIST's remark has no data behind it.

## Adjacent topics

- Model the real derating inside the constraint once its threshold is known; ask the organizers what "derated" means.
- How constraint ramps interact with our terrain curriculum. Terrain levels are now saved, so ramps restart only on purpose.
- Square-rooted violations, as in SoloParkour [25], to soften extreme knee-speed spikes.

## Bibliography

**High credibility (+2 / +3)**
- [1] Lee et al., ETH — "Evaluation of Constrained RL Algorithms for Legged Locomotion" — https://arxiv.org/abs/2309.15430 (2023) — +2
- [2] Kim et al., KAIST — "Not Only Rewards But Also Constraints" — https://arxiv.org/abs/2308.12517 (2023, IEEE T-RO) — +3
- [3] Chane-Sane et al. — "CaT: Constraints as Terminations" — https://arxiv.org/abs/2403.18765 (IROS 2024) — +3
- [9] Gepetto — constraints-as-terminations code — https://github.com/Gepetto/constraints-as-terminations — +2
- [25] SoloParkour — https://arxiv.org/abs/2409.13678 (CoRL 2024) — +3
- [26] Yang et al. — "Safe RL for Legged Locomotion" — https://arxiv.org/abs/2203.02638 (IROS 2022) — +3
- [28] CaT project page — https://constraints-as-terminations.github.io — +2

**Medium credibility (+1 / 0)**
- [11] cmdp_ppos code stub — https://github.com/junja94/cmdp_ppos — +1
- [29] CaR — https://arxiv.org/abs/2501.04228 (2025) — +1 (abstract only)
- [30] DeCap — https://arxiv.org/abs/2609.24552 (2026) — +1 (abstract only)
- [31] Safety-constrained loco-manipulation — https://arxiv.org/abs/2610.15486 (2026) — +1 (abstract only)
- [32] Adversarial Constrained Policy Optimization — https://arxiv.org/abs/2410.20786 (2024) — +1 (snippet only)
- [33] Hexapod hierarchical constraints — https://arxiv.org/abs/2506.05115 (2025) — +1 (abstract only)
