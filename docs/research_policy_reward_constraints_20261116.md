<!-- Reading list (2026-11-16): papers on policy architecture, reward design and constraint handling that fit the DHAV-1W high-speed problem, with what each would change in our pipeline and whether it breaks the deploy contract. -->
# Policy, reward and constraint papers for the high-speed wheeled quadruped

**Scope.** Papers that could change how we build the policy, the reward or the constraints. Each entry says what we could take from it, whether it fits the deploy contract (360-dim actor input, 50 Hz, schema-2 `deploy.yaml`, organizers rebuild the network from our runner code), and how confident the summary is.
Papers already covered in `wheel_legged_rl_research.md` and `research_tricks_20261105.md` (DreamWaQ, HIM, Ji et al. estimator, Mittal symmetry, Hound command ramp) are only cross-referenced here.

**Confidence key:** HIGH = read the abstract or paper page and the claim is the authors' own. MED = abstract or secondary summary only, numbers not checked in the paper.

---

## 1. Constraints: the biggest gap in our current setup

Today about 45 reward terms carry everything, and the hardware limits (joint position and velocity, wheel speed, self-collision, COM over wheels) are just negative weights. Weighed against the speed reward, they are only preferences, so at 5+ m/s the policy can trade them away. Constrained RL turns them into hard rules and removes most of the weight tuning.
**All methods in this section change only training. The deployed actor stays the same MLP, so the deploy contract is safe.**

| Paper | What it does | What we could take | Conf. |
|---|---|---|---|
| Chane-Sane et al., **CaT: Constraints as Terminations** (IROS 2024), [arXiv:2403.18765](https://arxiv.org/abs/2403.18765), [code](https://constraints-as-terminations.github.io) | A constraint violation becomes a *probability of terminating* the future reward. It needs only a small change to PPO. Solo-12 climbs stairs and obstacles with a short reward. | The cheapest option: a few lines in the env plus a soft-termination mask in the return. Candidates: joint position and velocity limits, wheel speed ≤ 40 rad/s, self-collision, `com_over_wheels`, body height floor. This replaces the hand-tuned −5/−1/−20 weights. | HIGH |
| Kim et al., **Not Only Rewards But Also Constraints** (T-RO 2024), [arXiv:2308.12517](https://arxiv.org/abs/2308.12517) | Rewards plus two constraint types (probabilistic and average), with a modified IPO optimiser. Tested on 6 quadrupeds and 1 biped. They report needing to tune only **one** reward coefficient. | The reference design for constraints: which limits become constraints and which stay rewards. Read its constraint list against our groups (c) and (d). | HIGH |
| Lee et al., **Evaluation of Constrained RL Algorithms for Legged Locomotion** (2023), [arXiv:2309.15430](https://arxiv.org/abs/2309.15430) | Compares first-order constrained methods (P3O, IPO, PPO-Lagrangian…) on locomotion. Constrained versions violate limits less than penalty rewards. | Use it to choose the algorithm. Lagrangian multipliers are known to be sensitive to their initial value and learning rate. P3O and IPO plug more easily into rsl-rl PPO. | MED (ranking table not read) |
| Shen et al., **Penalized PPO (P3O)** (IJCAI 2022), [ar5iv 2205.11814](https://ar5iv.labs.arxiv.org/html/2205.11814) | Adds an exact-penalty term on constraint violation to the PPO objective. | The simplest "real" constrained-PPO to implement if CaT is not enough. | MED |
| Kim, Lee, Park, **Barrier-Based Style Rewards** (2024–25), [arXiv:2409.15780](https://arxiv.org/abs/2409.15780) | Style terms (gait, clearance, posture, height) become relaxed log-barrier rewards, with a **separate critic** for barrier and task rewards. Gallop reported at about 4.67 m/s. | A middle ground: keep rewards, but make limits steep near the edge and give them their own critic so a large barrier penalty does not drown the speed signal. Training-only change. | MED (speed from a secondary summary) |

**Suggested first experiment:** CaT on the hardware limits only, warm-started from polish_dr model_75 (the current best) at the same 1e-5 starting LR. The most important limit is **knee speed measured against the battery-sagged no-load speed**: `2026-11-13_polish_dr_check` found the calf saturated in 52% of physics steps, and `torque_headroom` did not move it. Compare top speed, torque saturation, impacts and realistic-eval falls with model_75. Log it as an experiment folder.

---

## 2. Reward design for top speed

| Paper | Key point for us | Conf. |
|---|---|---|
| Shin et al. (KAIST), **Actuator-Constrained RL for High-Speed Quadrupedal Locomotion** (Hound, RA-M 2025), [arXiv:2312.17507](https://arxiv.org/abs/2312.17507) | 6.5 m/s on a treadmill. The motor torque-speed region is imposed as **linear inequality constraints** during training, not only clipped in the actuator. A gait reward **spreads torque across legs** so no single motor saturates first. That fits our case: above 3.4 m/s the hip and thigh run near 19 rad/s no-load, and the knee is limited to 9.5 rad/s. | HIGH |
| Tao et al., **Extending the Speed Limit of Quadrupedal Locomotion** (2026), [arXiv:2609.13289](https://arxiv.org/abs/2609.13289) | They report 13.2 m/s on a treadmill and 11.65 m/s outdoors with a refined actuator model (voltage coupling, magnetic saturation), which they say stops the policy exploiting non-physical torque. We already rejected their command scheduling (see `research_tricks_20261105.md` §6). **The actuator-model part is still worth reading**, since our DC-motor and battery-voltage model decides whether 5.3 m/s in sim survives on hardware. | MED (abstract only, record claim not independently checked) |
| Margolis et al., **Rapid Locomotion via RL** (RSS 2022), [arXiv:2205.02824](https://arxiv.org/abs/2205.02824) | 3.9 m/s on a Mini Cheetah. Widening the command range to high speed made training *fail* without an adaptive curriculum that respects which (vx, ωz) pairs are physically feasible. This supports our speed-cap curriculum and suggests a 2-D cap if yaw tracking at speed is weak. | HIGH |
| Lee, Bjelonic et al., **Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots** (Science Robotics 2024), [arXiv:2405.01792](https://arxiv.org/abs/2405.01792) | ANYmal-on-wheels, privileged teacher-student, switches between walking and driving with no hand-coded gait. It is the source of the top-end speed bonus we already noted. Its reward section is the best published wheel-leg reward that runs on real hardware. | HIGH |
| Sun et al., **ATRos** (2025), [arXiv:2510.09980](https://arxiv.org/abs/2510.09980) | Go2W (16 DoF, the same layout as ours), proprioception only, legged_gym reward **plus wheel-specific terms** and an energy-aware term. Useful to compare our wheel terms (`wheel_rolling`, wheel action rate and saturation) against. | MED (terms not read) |

---

## 3. Policy architecture

**Contract warning.** Anything in this section changes the actor network. The organizers rebuild it from our runner code, so the architecture, `agent.yaml` and `final.pt` must change in the same commit. The 360-dim input must stay the same, so an encoder has to consume the existing 6-frame history and cannot add sensors.

| Paper | Idea | Fit for DHAV-1W | Conf. |
|---|---|---|---|
| Huang et al., **MoE-Loco** (2025), [arXiv:2503.08564](https://arxiv.org/abs/2503.08564) | A mixture of experts in PPO routes gradients to specialised experts and reduces **gradient conflict** between tasks. | Our policy has two regimes: wheels only below 3.4 m/s, and leg sweep above it. The fading-penalty hack shows they conflict. An MoE actor (gate driven by the command and state) is the principled fix. | MED |
| He et al., **Sparse MoE DRL for bipedal wheel-legged robots** (Frontiers 2026), [10.3389/frobt.2026.1788395](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2026.1788395/full) | Top-K gated experts: rolling on flat ground, leg lifting when blocked. They report better success than a single PPO network. | The same rolling-versus-stepping split as ours, on a wheel-legged robot. | MED (summary only) |
| **Sim-to-real predictability for MoE quadruped locomotion** (2026), [arXiv:2602.00678](https://arxiv.org/abs/2602.00678) | Benchmarks an MoE policy against HIM, DreamWaQ and CTS. | A ready-made comparison if we choose MoE or an estimator. Note that they capped the baselines at 1 m/s, so it says nothing about speed. | MED |
| Ji et al. / DreamWaQ / HIM | Concurrent velocity estimator from history. Already in `research_tricks_20261105.md` §1.2. | Still the highest-value architecture change: we have no velocity sensor and the actor infers speed from 6 frames. | HIGH (covered before) |
| [arXiv:2502.16230](https://arxiv.org/abs/2502.16230), SleepWalking [arXiv:2608.30883](https://arxiv.org/abs/2608.30883) | Joint estimator and policy training with a gradient cut-off, and an argument for shaping the policy's own representation instead of a separate estimator. | Read before building the estimator, to choose between a separate head and a shaped latent. | MED |

---

## Contradictions and open points

- **Constraint method:** Lee et al. (2023) say primal-dual (Lagrangian) methods are fragile. A 2026 humanoid study ([arXiv:2602.06445](https://www.arxiv.org/pdf/2602.06445)) found PPO-Lagrangian best in its setup. There is no consensus, so test it on our robot.
- **Hard constraints vs soft barriers:** CaT and Kim et al. enforce limits. The barrier-reward paper deliberately keeps them soft for flexibility. At 5+ m/s, where speed needs the robot near its limits, soft may lose less speed. That is unverified.
- **Speed records are treadmill numbers** (Hound 6.5 m/s, BlackPanther2 13.2 m/s). Only 2609.13289 reports an outdoor figure. Our 60% is a field run. *Update 2026-11-17:* the Hound hardware claim was refuted 1-2 in a verification run (see `research_pipeline_papers_20261117.md`), so treat it as contested.

## Recommended reading order

1. CaT (an afternoon to implement, safe for deploy)
2. Kim et al. T-RO (which limits become constraints)
3. Hound (torque spreading and the motor-region constraint, which matches our knee bottleneck)
4. MoE-Loco (only if CaT plus the estimator do not fix the rolling-versus-sweep conflict)
