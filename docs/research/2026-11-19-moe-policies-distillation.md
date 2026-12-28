<!-- Reading list (2026-11-19): mixture-of-experts in actor-critic PPO, other policy classes and algorithms, and teacher-student distillation, checked against the DHAV-1W deploy contract; from a deep-research run with 3-vote claim verification. -->
# MoE, other policies and distillation, against our deploy contract

**How this list was made.** A deep-research run: 5 search angles, 20 sources read, 97 claims extracted. 25 claims were 3-vote checked: 21 survived and 4 were refuted.
- **Tier A** is verified.
- **Tier B** was found and read, but its claims were not voted on (dropped for budget). Read those papers before relying on them.
- Papers already in `research_*_2026111*.md` (MoE-Loco, CTS, SLR, RoboGauge, MUJICA, DreamWaQ, HIM and others) are not repeated here.

**Rule check:**
- **TRAIN** = changes only training. The deploy contract is safe.
- **NET** = changes the deployed network. It is allowed only if it reads the same 360 inputs, the organizers can rebuild it from our runner code, and it is small enough for 50 Hz on the robot. `final.pt`, `agent.yaml` and the code must change in one commit.
- **→MLP** = a non-MLP teacher distilled into our current 512-256-128 ELU MLP. The deployed network stays exactly as it is now.

---

## Bottom line

1. **Do not put an MoE actor in the deployed blind policy as the main bet.** The one direct blind ablation found an MoE actor *worse* than a single actor, and MoE gains appear mainly when regimes switch, not at top speed. See A1.
2. **The best-supported cheap change is multi-critic PPO** (one critic per reward group). It is TRAIN-only and targets the conflict our fade-penalty workaround handles today. See A3.
3. **If we want experts, keep them as teachers and distil them →MLP** with PPO plus an annealed KL term. It beat imitation-only and RL-only training. See A5.
   - **We already have regime "experts":** polish_dr model_75 (fastest, 0 falls), and model_1600 (stops in 4.8 m against 7.6 m for model_75).
   - Distilling existing checkpoints needs no new teacher training.
4. **Keep the MLP-on-history actor.** LSTM evidence is mixed, and our stateless 360-input contract favours an MLP (A7, A8).
5. **Off-policy alternatives (FastTD3, FastSAC):** nothing verified. ETH warns that SAC needs fixes to match PPO, and FastTD3 learned a different gait from the same reward (B4–B6). Not worth switching this late.

**This adds to `2026-11-18-constrained-rl-moe-flow-summary.md` (stream B), and the two agree:** keep MoE out of the deployed actor, and use it at most in the critic or a teacher.

**New link to `CLAUDE.md` item 32 (every 150-iteration continuation of model_1998 loses realistic robustness).** A5 gives a direct, untested fix:
- Continue with PPO plus λ·KL(student ‖ **model_1998 frozen as teacher**), with λ annealed to 0.
- The KL term keeps the student near the robust donor early, while the speed rewards still act.
- FARM (A4) and the continual-RL lead in `../research_pipeline_papers_20261117.md` B point the same way: updating the whole base is what forgets.
- It is TRAIN-only.

**Implementation note.** rsl-rl 5.4's `algorithms/distillation.py` is **behaviour cloning only**: MSE or Huber loss to the teacher's actions, with no RL term. That makes it B1's DAgger stage, not A5.
- A5 needs a small PPO subclass that adds the KL term, following the pattern of `xterra_loco/mjlab/rl/np3o.py`.
- For two diagonal Gaussians, KL has a closed form.

---

## Tier A: verified

### MoE

**A1. A blind MoE actor did worse than a single actor (NET), confidence medium.**
- CTS-MoE (Affonso et al., CoRL 2026 workshop, [2606.19633](https://arxiv.org/abs/2606.19633), [site](https://cts-moe.github.io/)), on a Go1: a soft-routed MoE actor scored **77.8% success blind, against 83.0%** for a single actor. It helped only with perception (96.3% against 88.5%). One ablation, with no seeds reported.
- SAC-MoE (D'Souza et al. 2025, [2511.12361](https://arxiv.org/abs/2511.12361), 2D Walker2d in sim):
  - In the easy single-friction regime, MoE was the **slowest** (2.71 m/s, against 3.12 for SAC).
  - Under switching friction it won clearly (2.38 m/s against 1.35).
  - Recipe: 4 experts, noisy top-2 routing, load-balancing loss 0.01.
- **Caveat.** Neither paper tested a gate that reads the **command**. Our regimes (rolling, sprinting above 3.4 m/s, braking) are visible in the command, and MoE-Loco reports gains with proprioception.

**A2. If we try MoE, how to route it and how to check it (NET).**
- **Route on the command only.** HoloMotion-1 ([2605.15336](https://arxiv.org/pdf/2605.15336), [code](https://github.com/HorizonRobotics/HoloMotion)) routes on the command because routing on proprioception oscillated and broke sim-to-real. It keeps a plain MLP critic.
  - For us: the gate reads the 3 command values of the 360 inputs.
  - Our joystick commands jump, so prefer **soft** routing over hard top-k (untested).
- **Supervise the gate.** In Ly et al. ([2610.14061](https://arxiv.org/pdf/2610.14061)), every label-free router **collapsed to near-uniform** activation (S = 0.21, where 0.20 is fully uniform). Only a gate trained with cross-entropy on a privileged label specialised (S = 0.90).
  - For us: supervise the gate with a rolling / sprint / brake label taken from the command. This is TRAIN-only.
  - Log routing concentration during training.

**A3. Multi-critic PPO, one critic per reward group (TRAIN), confidence high.**
- RobotKeyframing (Zargarbashi et al., CoRL 2024, [2407.11562](https://arxiv.org/abs/2407.11562)):
  - One value network per reward group.
  - Each group's advantages are normalised separately, then combined as a weighted sum (here 0.5 / 0.5 / 0.1) in the PPO clipped objective.
  - Far less weight tuning than a single critic over the summed reward.
- CTS-MoE uses task-specific MLP critics for the same reason.
- **For us:** separate critics for (tracking + speed), (regularisation and smoothness) and (stability + payload + limits).
  - This changes only the rsl-rl runner; the actor is untouched.
  - It is the principled form of our fade-penalty trick.
  - Note: the barrier-reward paper in the 2026-11-16 list also uses a separate critic.

**A4. Residual experts on a frozen base: avoid forgetting (NET), confidence medium.**
- FARM ([2508.19926](https://arxiv.org/html/2508.19926v1), humanoid, in sim): zero-initialised expert adapters and a **speed-aware router** sit on a frozen base. High-dynamic success went from 92.3% to 95.6%.
- Updating the base jointly, with or without MoE, made the low-speed set worse (+15.9% error).
- **Lesson for us even without MoE:** our warm-start fine-tunes update the whole network, and model_75's braking got worse. Consistent with this, see B7.

### Distillation

**A5. Concurrent distillation: PPO plus a KL term annealed to zero (→MLP), confidence high.**
- Radosavovic et al., *Real-world humanoid locomotion with RL*, Science Robotics 2024, [2303.03381](https://arxiv.org/abs/2303.03381).
- Loss: L = L_PPO + λ·KL(student ‖ privileged teacher), with λ annealed to 0 by mid-training so the student can **exceed** the teacher.
- The joint objective beat imitation-only and RL-only training.
- **For us:**
  - The teacher can be anything: an MoE, a privileged-input actor, or our existing checkpoints.
  - The student is our 360-input MLP, trained with our normal PPO plus the KL term.
  - The deployed network does not change.

**A6. The cost of an MLP student, confidence medium.**
- In Radosavovic et al., a transformer student beat MLP, TCN and LSTM students "by a considerable margin".
- In Barkour ([2305.14654](https://arxiv.org/abs/2305.14654)), distilling into a transformer lost about 5–7% on hardware, and an MLP student did **much worse**.
- Both are low-speed and perceptive tasks.
- **For us:** always compare the student with the teacher in the scorecard and `eval_realworld.py`. Use KL plus RL, not pure behaviour cloning.

### Policy class

**A7. MLP on a short history is a sound base, confidence medium.**
- Li et al., IJRR 2024, [2401.16889](https://arxiv.org/abs/2401.16889) (Cassie):
  - A 4-step (about 0.1 s) history fed straight into the MLP. That is close to our 6 frames, or 0.12 s.
  - A long history alone did no better.
  - LSTMs converged to worse policies and were sensitive to hyperparameters (vote 2-1).

**A8. Counter-evidence: an LSTM coped better with heavy delay, confidence low.**
- Weddington et al. 2026, [2607.26434](https://arxiv.org/pdf/2607.26434) (Mini Pupper, 76 ms delay): only the LSTM trained without a curriculum, and it kept its gait under +320 ms of extra delay.
- But their MLP saw **no** history, and our delays are 5–25 ms.
- A recurrent model is a better candidate as a *teacher* than as the deployed actor.

---

## Tier B: read but not vote-checked

| Paper | Idea | Fit |
|---|---|---|
| **B1.** Rudin, He, Aurand, Hutter, *Parkour in the Wild* (ETH 2025), [2505.11164](https://arxiv.org/abs/2505.11164) | Per-terrain PPO experts are distilled into one student with **DAgger**. The student is worse than each expert, and **RL fine-tuning recovers it**. | →MLP. The template for "rolling expert + sprint expert + braking expert → one MLP" |
| **B2.** *Transformable Quadruped Wheelchair: mode-conditioned policy distillation*, Sensors Jan 2026, [link](https://www.mdpi.com/1424-8220/26/2/566) | Walking and wheeled-driving PPO experts distilled into one student. **Wheel-leg**, with configs released. | →MLP, but the student gets a mode flag, which we cannot add. Our command already implies the mode |
| **B3.** *Distillation-PPO*, [2503.08299](https://arxiv.org/abs/2503.08299) | The student loss is DAgger MSE to the teacher plus PPO, so the student keeps exploring | →MLP. An alternative to A5's KL form |
| **B4.** Seo et al., *FastTD3*, 2025, [2505.22642](https://arxiv.org/abs/2505.22642) | Massively parallel TD3 that trains faster than PPO, with MuJoCo Playground support. **PPO and FastTD3 learned different gaits from the same reward.** | TRAIN with an MLP actor, but the rewards need retuning |
| **B5.** *Learning Sim-to-Real Humanoid Locomotion in 15 Minutes*, [2512.01996](https://arxiv.org/abs/2512.01996) | FastSAC / FastTD3 recipe, humanoid, real robot | TRAIN |
| **B6.** Sabatini, Li, Hutter, *Bridging the Gap: SAC for High-Performance Legged Locomotion* (ETH 2026), [2605.24975](https://arxiv.org/abs/2605.24975) | SAC has kept falling short of PPO. Three fixes (exploration scale, timeout handling in critic targets, reward propagation) close the gap on legged robots | TRAIN. The warning: no easy win over a tuned PPO |
| **B7.** ULT, *Unified Locomotion Transformer*, [2503.08997](https://arxiv.org/abs/2503.08997) | Transformer that trains teacher and student at the same time for quadrupeds | NET (a transformer over 6 tokens of 60) |
| **B8.** *UniLegs*, [2507.22653](https://arxiv.org/abs/2507.22653) | Multi-teacher distillation. The transformer student keeps about 94.5% of teacher performance, and there is an MLP variant | Measures the cost of an MLP student |

## Refuted in this run: do not cite

- "K=1 equals the MoE" (Ly et al.)
- "RMA-style distillation lost to end-to-end RL" (Li et al.)
- The framing of Barkour's behaviour-cloning recipe
- "A feedforward policy was enough" (HRP-5P)

## Open questions, all untested in the literature

- Does a command-gated, label-supervised MoE beat an MLP of the same size on a blind wheeled-legged sprint?
- How much does distilling into our 6-frame MLP cost?
- Do multi-critics actually reduce the conflict between rolling and sprinting?

The cheapest test of each: an A/B experiment from model_75 at learning rate 1e-5, judged with the scorecard and `eval_realworld.py`, with each run logged as an experiment folder.
