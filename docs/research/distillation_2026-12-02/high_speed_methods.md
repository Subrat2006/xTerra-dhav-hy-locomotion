<!-- Research notes: how published RL quadruped and wheeled-legged work reached top speed under actuator torque-speed limits (with/without payload), and how it kept stability, slopes and low-speed tracking. Input for a report writer; state as of December 2026. Numbers were pulled from the primary pages by automated page reads, so re-check any figure against the linked source before quoting it in a final report. -->

# High-speed methods for RL quadruped and wheeled-legged locomotion under actuator torque-speed limits (state as of December 2026)

## Key Question 1: What did the high-speed papers do to reach their speeds, and what were the speeds on hardware vs simulation?

### Takeaway
Every hardware result above about 4 m/s that I could read got there by (a) putting the motor torque-speed envelope into the simulator as a torque clip, (b) growing the forward-command range in steps gated on tracking performance, and (c) starting or continuing episodes from running states; the fastest two (KAIST Hound 6.5 m/s, BlackPanther2 13.2 m/s) both run a trot with flight phases, not a gallop. No wheeled-legged RL paper reports a ground speed above its wheel rim speed: the wheeled ANYmal measured 5.0 m/s against a wheel-limited 6.2-6.3 m/s.

### Cited Findings

**Comparison of speeds (all numbers as given by the source)**

| Robot (mass) | Speed | Sim or hardware | Gait | Source |
|---|---|---|---|---|
| BlackPanther2 (36.5 kg) | 13.2 m/s treadmill; 11.65 m/s outdoor peak, 100 m in 11.67 s; 12.4 m/s MuJoCo sim-to-sim | hardware + sim | not named in this paper | [Tao et al., RA-L 2026](https://arxiv.org/abs/2609.13289) |
| BP2 (36 kg with battery) | 10.74 m/s outdoor on concrete, 100 m in 12.2 s; 13.2 m/s treadmill peak; Froude 21.4 | hardware | trot ("left-right symmetric trotting gait", diagonal pairs half a cycle apart) with aerial phase | [Tao et al., "Huygens" paper 2026](https://arxiv.org/abs/2609.13290) |
| KAIST Hound (45 kg) | 6.5 m/s treadmill; 5.9 m/s on athletics track, 100 m in 19.87 s; 6.5 m/s in sim | hardware + sim | trot (gait reward pays diagonal pairs), 0.25 s stride cycle | [Shin et al.](https://arxiv.org/abs/2312.17507) |
| KAIST Hound (45 kg), barrier-style rewards | 4.67 m/s rotary gallop on treadmill | hardware | rotary gallop (T = 0.72 s) | [Kim et al.](https://arxiv.org/abs/2409.15780) |
| S-Cheetah with 3-DOF spine (20 kg, leg 580 mm) | 6.9 m/s Isaac Sim, 6.0 m/s MuJoCo; no hardware | simulation only | rotary gallop with two aerial phases | [Li and Bai 2026](https://arxiv.org/abs/2605.27909) |
| MIT Mini Cheetah (9 kg) | 3.9 m/s peak hardware; 5.46 m/s sim at a 6.0 m/s command; Froude 5.1 | hardware + sim | not described | [Margolis et al.](https://arxiv.org/abs/2205.02824) |
| Unitree Go2 | 4.01 m/s peak within 2.16 s on an 8 m runway, friction 0.6 | hardware | emergent "narrow-base" gait | [Wu et al., RSS 2026](https://arxiv.org/abs/2602.00678) |
| Unitree A1 (about 12 kg) | over 4 m/s unloaded and 3.5 m/s with 10 kg in Gazebo; 2 m/s bounding with 5 kg on hardware | mostly sim | bounding / galloping | [Bellegarda et al.](https://arxiv.org/abs/2103.06484) |
| Unitree A1 (about 12 kg) | 1.714 m/s measured at 1.5 m/s target | hardware | bounce (gallop for first seconds) | [Fu et al.](https://arxiv.org/abs/2111.01674) |
| ANYmal (about 32 kg) | 1.5 m/s hardware (1.6 m/s command), 1.58 m/s sim; previous record 1.2 m/s | hardware + sim | flying trot with longer flight phase | [Hwangbo et al.](https://arxiv.org/abs/1901.08652) |
| Wheeled ANYmal (about 12 kg heavier than the legged ANYmal) | 5.0 m/s peak measured on flat terrain; wheel-limited maximum 6.2-6.3 m/s; 1.68 m/s mean over an urban mission | hardware | driving on flat ground | [Lee et al.](https://arxiv.org/abs/2405.01792) |
| Unitree Go2-W (22 kg) | tests at 1.0 m/s command | hardware | driving plus periodic foot lifting | [Matsuzawa et al. 2026](https://arxiv.org/abs/2606.21387) |

**MIT Mini Cheetah, "Rapid locomotion via reinforcement learning"**
- Robot mass 9 kg, maximum joint output torque 17 N·m; policy at 50 Hz, joint position targets through a PD loop with P = 20 and D = 0.5; training on flat ground only, 4096 environments, 400M timesteps, under three hours on one RTX 3090 — [Margolis et al.](https://arxiv.org/abs/2205.02824)
- Top hardware speed 3.9 m/s (Froude 5.1, with Fr = v²/(g·l) and leg length 30 cm) and 5.7 rad/s yaw; a 10 m dash on uneven grass averaged 3.4 m/s — [Margolis et al.](https://arxiv.org/abs/2205.02824)
- Large sim-to-real gap at the top of the range: at a 6.0 m/s command the robot ran 5.46 m/s in simulation and 3.81 ± 0.09 m/s in reality "with system ID" (3 runs), versus 5.07 m/s in simulation and 2.49 ± 0.07 m/s in reality without it (2 runs). The authors say the simulator "might overestimate the robot's effective motor strength or the ground friction" — [Margolis et al.](https://arxiv.org/abs/2205.02824)
- Method: teacher-student (RMA style). Teacher encodes 12 privileged parameters to an 8-dim latent; the student predicts that latent from a 15-step history. The paper reports the benefit of privileged information is greatest at high speed — [Margolis et al.](https://arxiv.org/abs/2205.02824)
- Froude table in the paper (robot, method, RL?, Froude, speed, leg length): Cheetah 2, Park et al., no, 7.1, 6.4 m/s, 59 cm; Mini Cheetah, this work, yes, 5.1, 3.9 m/s, 30 cm; Mini Cheetah, Kim et al., no, 4.6, 3.7 m/s, 30 cm; A1, Unitree, no, 2.8, 3.3 m/s, 40 cm; A1, Kumar et al., yes, 0.8, 1.8 m/s, 40 cm; ANYmal, Hwangbo et al., yes, 0.5, 1.5 m/s, 50 cm — [Margolis et al.](https://arxiv.org/abs/2205.02824)

**KAIST Hound, actuator-constrained RL (motor operating region)**
- The motor operating region (MOR) is the bus-voltage inequality −V_bus ≤ (R/K_t)·τ + (1/K_v)·ω ≤ V_bus plus a peak-torque limit. In simulation, torque commands that violate it are converted to motor torque and clipped; it is not a reward term — [Shin et al.](https://arxiv.org/abs/2312.17507)
- Effect of the constraint: the policy trained without it had a best treadmill record of 4.5 m/s and fell at 5 m/s; with it the robot ran 6.5 m/s. In simulation the unconstrained policy's "performance drop occurs from 4 m/s using torque that violates the MOR" — [Shin et al.](https://arxiv.org/abs/2312.17507)
- A 7 m/s treadmill run failed; the track run reached 5.9 m/s (by the onboard estimator) after 6.7 s and the authors suspect the soft urethane track lowered top speed; all nine 100 m attempts finished without a fall — [Shin et al.](https://arxiv.org/abs/2312.17507)
- A gait reward (weight 1.2) pays when one diagonal pair is in contact and the other is not, "designed to distribute motor torque evenly across all legs"; ablation gives 6.0 m/s without it and 6.5 m/s with it — [Shin et al.](https://arxiv.org/abs/2312.17507)
- Setup: 100 Hz policy, PD gains Kp = 50 and Kd = 1.0, 400 environments, 4 s episodes, about 6 hours, concurrent policy plus estimator (body velocity, foot height, contact probability); motor battery charged to 81 V; calf mass reduced to 38.0% of the original — [Shin et al.](https://arxiv.org/abs/2312.17507)
- The journal version appeared in IEEE Robotics and Automation Magazine (June 2025) — [IEEE RAM page](https://ramagazine.ieee.org/2025/06/24/reinforcement-learning-for-high-speed-quadrupedal-locomotion-with-motor-operating-region-constraints-mitigating-motor-model-discrepancies-through-torque-clipping-in-realistic-motor-operating-region/)

**KAIST, other papers named in the brief**
- "Learning quadrupedal locomotion on deformable terrain" (Science Robotics 2023) is on the Raibo robot, not Hound: 3.03 m/s on soft beach sand with the feet fully buried, using a granular-media contact model in training and an adaptive controller that infers terrain properties (abstract and press level only) — [DOI record](https://api.crossref.org/works/10.1126%2FSCIROBOTICS.ADE2256); [press article](https://techxplore.com/news/2023-01-raibo-versatile-robo-dog-sandy-beach.amp)
- Barrier-based style rewards (relaxed log barrier, PPO with a separate critic for the barrier reward) gave Hound a 4.67 m/s rotary gallop on a treadmill; the same framework was trained on slopes up to 27°, stairs up to 20 cm and steps up to 34.5 cm, and constrains joint velocity to ±8 rad/s for quadruped modes — [Kim et al.](https://arxiv.org/abs/2409.15780)

**BlackPanther2 (2026, the current record)**
- Refined actuator model: the d-axis voltage is kept (vd = −N·ω·Lq·iq) and the constraint vd² + vq² ≤ (γ·V_bus/√3)² with γ = 0.95 gives a critical speed that "defines the motor torque saturation limits within the physics engine"; magnetic saturation is τ_out = τ_c·(1 − α|τ_c|/τ_m) with α fitted offline; 60 V DC bus; policy actions map to joint torques that are clipped by this envelope — [Tao et al., RA-L 2026](https://arxiv.org/abs/2609.13289)
- Ablations in MuJoCo (maximum velocity, relative stability index where 1.000 is the full method): baseline with no envelope and uniform sampling 9.4 m/s, 0.876; without torque-speed envelope 11.0 m/s, 1.212; simplified DC motor model 11.7 m/s, 1.070; uniform command sampling 11.0 m/s, 1.452; full method 12.4 m/s, 1.000 (31.9% above baseline). A fixed-acceleration command schedule "induces training instability and catastrophic collapse" — [Tao et al., RA-L 2026](https://arxiv.org/abs/2609.13289)
- Setup: DreamWaQ-style asymmetric actor-critic with a VAE estimator, 45-dim proprioception, 50 Hz policy and 1000 Hz low-level loop, 4096 environments in IsaacGym, hip PD gains Kp = 160 and Kd = 4.9 — [Tao et al., RA-L 2026](https://arxiv.org/abs/2609.13289)
- The companion paper from the same group obtains its controller with PPO in RaiSim by imitation-relaxation RL: stage 1 imitates a trajectory-optimised reference, stage 2 relaxes imitation by raising velocity-tracking and regularisation weights; it also adds parallel leg springs (two of 3000 N/m per leg) and co-optimises gear ratio (8.5), leg length (0.35 m) and spring stiffness (6000 N/m) — [Tao et al., "Huygens" paper](https://arxiv.org/abs/2609.13290)
- The two papers give different outdoor numbers for the same robot (11.65 m/s and 100 m in 11.67 s versus 10.74 m/s and 100 m in 12.2 s) — [RA-L paper](https://arxiv.org/abs/2609.13289); contradicted by [Huygens paper](https://arxiv.org/abs/2609.13290)

**Imitation-relaxation RL (Jin et al., Nature Machine Intelligence 2022)**
- A press summary gives 5.0 m/s "without losing balance" for a Mini-Cheetah-like robot, describes staged optimisation starting from motion imitation, and an entropy-based "stochastic stability" metric applied after training; the summary reads as if the tests were in simulation. Unverified against the primary paper, which is paywalled — [press article](https://techxplore.com/news/2023-01-imitation-relaxation-framework-four-legged-robot-locomotion.html); [paper](https://www.nature.com/articles/s42256-022-00576-3)

**ETH ANYmal and wheeled ANYmal**
- ANYmal (about 32 kg, 40 N·m and 12 rad/s joint limits) reached 1.5 m/s on hardware with a learned actuator network; the high-speed policy was a separate policy with a narrower command range (forward ±1.6 m/s, lateral ±0.2 m/s, yaw ±0.3 rad/s) than the general one (±1.0 m/s, ±0.4 m/s, ±1.2 rad/s) — [Hwangbo et al.](https://arxiv.org/abs/1901.08652)
- Wheeled ANYmal: wheel radius 0.14 m and "maximum joint speed of 45 rad/s", so the wheel-limited top speed is 6.3 m/s (the Discussion says "up to 6.2 m/s"); the controller "reached the peak speed of 5.0 m/s on flat terrain"; training commands are listed as vx in [−2.5, 2.5] m/s, vy in [−1.2, 1.2] m/s, yaw in [−1.5, 1.5] rad/s — [Lee et al.](https://arxiv.org/abs/2405.01792)
- Method: PPO teacher with privileged state (contact state, terrain normals, contact forces, base velocity), then a GRU student trained by imitation (DAgger); leg joints simulated by an actuator network and wheels by a learned velocity-command-to-current map; the paper attributes the hardware speed ceiling to wheel joint speed times radius, not torque — [Lee et al.](https://arxiv.org/abs/2405.01792)
- Behaviour: mostly drives on flat ground and switches to stepping on uneven ground without any gait clock; on slopes, stepping appeared only on steep slopes at commands above 0.5 m/s — [Lee et al.](https://arxiv.org/abs/2405.01792)

**Unitree-based fast running and gait emergence**
- A1 with Cartesian foot-position actions (100 Hz policy, 1 kHz impedance loop): "galloping and bounding" emerge from velocity tracking plus an energy penalty alone; over 4 m/s in Gazebo; the simulator did not model "motor dynamics at the boundary of maximum motor torque and speed", and hardware was shown only at 2 m/s — [Bellegarda et al.](https://arxiv.org/abs/2103.06484)
- A1 with an energy term: walk, trot and bounce emerge at 0.375, 0.9 and 1.5 m/s targets (measured 0.396, 0.914, 1.714 m/s on hardware); at 1.5 m/s "the policy converges to bouncing with approximately half the gait cycle as flight phase" — [Fu et al.](https://arxiv.org/abs/2111.01674)
- Go1 multi-gait policy: forward command range grows from ±1.0 to ±3.0 m/s; trot, pronk, pace and bound shown on hardware; gallop only as an interpolation — [Margolis and Agrawal](https://arxiv.org/abs/2212.03238)
- Go2: 4.01 m/s on hardware from a mixture-of-experts policy trained in a concurrent teacher-student framework; the paper describes a flat-ground "high-speed model" with a lower reference height (0.33 m against 0.38 m) and an extra hip-symmetry reward — [Wu et al.](https://arxiv.org/abs/2602.00678)
- A custom quadruped trained by imitating about 0.5 hours of retargeted dog motion has a sprint reference that "peaks around 4 m/s"; actuator torque limit randomised between 16 and 20 N·m per episode — [Zhang et al.](https://arxiv.org/abs/2402.13473)
- Simulation-only A1 study: 2.2 m/s command, over 1.8 m/s achieved on uneven ground, policy outputs per-joint stiffness, damping and feed-forward torque; torque capped at 20 N·m (hip) and 55 N·m (other joints) — [Biomimetics 2024 paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10813166/)

**Wheeled-legged Go2-W papers**
- Go2-W (22 kg, wheel diameter 18 cm), PPO in an extended Legged Gym with a proprioceptive actor: separate flat and rough policies, commands only up to ±1.0 m/s (flat) and ±0.6 m/s (rough); leg position targets and wheel velocity targets — [Matsuzawa et al.](https://arxiv.org/abs/2606.21387)
- Pure driving loads the hips: the manufacturer controller's hottest motor reached 84 °C at 34 min and shut down at 1.0 m/s, while a policy with periodic foot lifting (duty factor about 0.6) plateaued near 60 °C and ran 51 min; mean squared hip torque fell from 20.5 to 7.8 N²·m² because "the periodic foot-lifting motion returns the wheel contact points to their original positions" and moves load to thigh and calf joints — [Matsuzawa et al.](https://arxiv.org/abs/2606.21387)
- ATRos (Go2-W EDU, 16 DoF): proprioceptive PPO with an energy-aware reward and a history encoder that predicts body velocity; rolling on grass and stair descent, combined stepping and rolling on stair ascent; no top speed given — [ATRos](https://arxiv.org/abs/2510.09980)

### Inferences
- The two fastest RL hardware results are trots with flight, so the published route to speed has been "trot plus honest actuator envelope plus more hip power", not a change to gallop; the fastest gallop I found on hardware is 4.67 m/s (Hound), below the same robot's 6.5 m/s trot.
- Hound's 0.25 s stride cycle at 6.5 m/s implies about 1.6 m of travel per stride (my arithmetic, 6.5 × 0.25), so most of each stride is covered in flight.
- The Mini Cheetah result shows what happens without an actuator envelope in training: a policy that does 5.46 m/s in simulation delivers 3.81 m/s on hardware. The Hound and BlackPanther2 ablations (4.5 versus 6.5 m/s on hardware; 9.4-11.0 versus 12.4 m/s in sim-to-sim) say the same thing from the other side.
- The reader's rolling-wheel trot (5.0-6.0 m/s on wheels with 3.9 m/s rim speed) already exceeds wheel rim speed by sweeping the legs; I found no published wheeled-legged RL result that does this, so there is no direct precedent to copy for that gait.
- "With system ID" in the Mini Cheetah paper most likely means the teacher-student adaptation module, since the paper reports no separate motor identification (my reading).

### Gaps
- Jin et al. 2022 (imitation-relaxation RL): robot mass, Froude number, gait and whether 5.0 m/s was hardware could not be confirmed; the paper is paywalled and only a press summary was readable.
- Hound: numeric peak torque, no-load speed, gear ratios and leg length are not in the readable text; no Froude number is stated.
- BlackPanther2: leg actuator peak torque and no-load speed are not given as numbers; the paper does not name the gait and gives no stride frequency or stride length.
- Wheeled ANYmal: the 5.0 m/s peak and the ±2.5 m/s training range are both in the paper and I could not reconcile them; total robot mass and wheel torque limit were not found.
- No B2-W RL paper with speed data was found; Go2-W papers stop at about 1 m/s.
- ANYmal hardware above 1.5 m/s with a blind policy: nothing found in this pass (the perceptive parkour work was out of scope).
- "Agile But Safe" (RSS 2024) is a high-speed Unitree result, but its abstract page gave no speed number and it uses exteroception; its speed is unverified here.

## Key Question 2: When a joint's no-load speed is the binding limit, which gait or posture changes do papers report as the way out? Any analysis of speed vs gait vs actuator limit?

### Takeaway
No paper I found isolates a joint-speed-limited case and reports the gait change that fixed it; what the literature offers is (1) clip torque with the real torque-speed envelope in training so the policy finds its own way round the limit, (2) longer flight phases and more ground force rather than faster leg cycling, (3) spreading the stroke across more joints or legs, and (4) hardware changes (gear ratio, leg length, springs, spine, flux weakening). The fastest robots report their binding joint as the hip and the binding quantity as torque or voltage, which differs from the reader's knee-speed limit.

### Cited Findings
- ANYmal at 1.5 m/s used "the maximum torque (40 Nm)" and "the maximum joint velocities (12 rad/s)"; the gait was close to a flying trot with a "significantly longer flight phase" than the previous record gait — [Hwangbo et al.](https://arxiv.org/abs/1901.08652)
- Hound: the knee (KFE) torque-speed trajectory reaches the operating-region boundary in early stance, where negative work (regeneration) occurs, and "satisfies the MOR constraints by following the slope of the boundary of the MOR constraints in the second quadrant"; a policy trained without the constraint commands torques outside the region at 6.5 m/s that are then saturated — [Shin et al.](https://arxiv.org/abs/2312.17507)
- Hound: violations by the unconstrained policy begin at roughly 3.5-4 m/s; the authors conclude "enforcement of actuator limits helps the simulation behavior resemble the real world when the motor uses high power" — [Shin et al.](https://arxiv.org/abs/2312.17507)
- BlackPanther2: "the hip joints—particularly the hind-leg motors—operate close to their physical limits during high-speed motion"; proposed ways forward are offline trajectory optimisation with joint load balancing as an objective (as RL priors), an active waist joint, mass and link optimisation, and widening the motor operating region by flux-weakening control — [Tao et al., RA-L 2026](https://arxiv.org/abs/2609.13289)
- Without the envelope the BlackPanther2 baseline "is prone to forward pitching during high-acceleration phases", and "neglecting torque–speed constraints yields unrealizable envelopes that the policy exploits during training" — [Tao et al., RA-L 2026](https://arxiv.org/abs/2609.13289)
- Speed-scaling analysis on the same robot: the ratio of mechanical output (m·g·v) to the motor power envelope is 0.6-0.8 for typical quadrupeds, about 1.2 for Raibo2 and 1.475 for BP2; hip torque of about 250 N·m is about 2.5 times motor peak torque, with the rest supplied by inertial coupling between limbs and parallel springs; hind-leg peak power 1620 W and 1765 W — [Tao et al., Huygens paper](https://arxiv.org/abs/2609.13290)
- The same paper cites Weyand et al. (2000), "Faster top running speeds are achieved with greater ground forces not more rapid leg movements", notes the body oscillates at twice stride frequency (two ground impacts per cycle), and names initial acceleration (2.38 m/s² against 4.8 m/s² for a trained sprinter) and rear-hip heating (about 1.8 °C/s above 10 m/s) as its limits — [Tao et al., Huygens paper](https://arxiv.org/abs/2609.13290)
- Froude number and gait on A1 (walk / trot / bounce): 0.059 / 0.316 / 1.110, compared with sheep 0.05 / 0.30 / 1.10, horses 0.07 / 0.61 / 1.70 and dogs 0.10 / 0.50 / 1.73 — [Fu et al.](https://arxiv.org/abs/2111.01674)
- Gait choice is driven by energy in that study: training one velocity-conditioned policy on random speeds made gaits "collapse to only two modes: walking and trotting", and trotting at high speed is not energy-efficient — [Fu et al.](https://arxiv.org/abs/2111.01674)
- A separate line argues viability (not falling) rather than energy drives transitions: walk-trot on flat ground improves both, and trot-pronk transitions emerge when crossing gaps — [Shafiee et al., Nature Communications 2024](https://www.nature.com/articles/s41467-024-47443-w)
- Stepping frequency matters for speed: "Enforcing low frequency (2Hz) makes high speeds less attainable" on Go1 — [Margolis and Agrawal](https://arxiv.org/abs/2212.03238)
- Posture at speed: the Mini Cheetah "tends to sink its body at high speeds and lean into its heading", which the authors countered with body-height and orientation penalties — [Margolis et al.](https://arxiv.org/abs/2205.02824)
- Posture at speed on Go2: the high-speed model uses a lower reference height (0.33 m) and "autonomously develops a stable narrow-base gait despite the absence of explicit motion constraints to minimize lateral center-of-mass oscillations" — [Wu et al.](https://arxiv.org/abs/2602.00678)
- A 3-DOF active spine raises simulated top speed from 6.0 to 6.9 m/s in Isaac Sim (15%) and from 4.8 to 6.0 m/s in MuJoCo (25%) with a rotary gallop; leg joint peak torque 33.5 N·m, spine 50 N·m — [Li and Bai](https://arxiv.org/abs/2605.27909)
- Hound gallop framework: a stance-time rule applies above 1.75 m/s with stride length 0.63 m and swing time fixed at 0.36 s (as extracted; exact meaning not checked) — [Kim et al.](https://arxiv.org/abs/2409.15780)
- Wheeled case: lifting each wheel periodically resets the wheel contact point and shifts load from hip to thigh and calf joints — [Matsuzawa et al.](https://arxiv.org/abs/2606.21387)

### Inferences
- For a knee that runs at 0.85-1.0 of no-load speed, the literature's consistent message is to get more distance per unit of joint travel: longer flight (ANYmal flying trot, A1 bounce with half the cycle in flight, Hound at about 1.6 m per 0.25 s stride) rather than higher cadence. On a wheeled robot the equivalent is more of the stride spent rolling or airborne and less spent sweeping.
- Moving stroke from the limiting joint to another joint is suggested but not demonstrated: BlackPanther2 lists joint load balancing as future work, Hound uses a gait reward to spread torque across legs, and the Go2-W work moves load from hip to thigh and calf. None of them shows a knee-to-hip transfer raising top speed.
- The published limits are hip torque, hip heat and bus voltage; a knee no-load-speed limit is a different regime, so their gait choices may not transfer.
- Froude numbers are not comparable across papers without checking the length used: the Mini Cheetah table uses leg length (0.30 m, and 0.40 m for A1), the A1 energy paper's numbers imply about 0.26 m for A1, and the BP2 figure of 21.4 implies 0.55 m, which matches its stated standing height (my arithmetic from v²/(g·Fr)).
- Flux weakening, the only software-side method named for extending motor speed range, is a drive-firmware change, not a training method.

### Gaps
- No paper found that reports a joint no-load speed as the single binding limit and documents a gait or posture change that raised top speed; this question is unanswered in the primary literature I could reach.
- No robotics paper found with a stride length versus stride frequency breakdown at top speed for an RL policy; BlackPanther2 and Hound give neither stride length nor a duty factor.
- No paper found on trot-to-gallop transition speed as a function of actuator speed limit; the gallop results (Hound 4.67 m/s, S-Cheetah sim) impose the gait by reward and do not compare it with trot at the same actuator limits.
- Whether the Hound knee boundary contact is on the voltage (speed) side or the torque side is not stated; the sloped boundary suggests the voltage limit.

## Key Question 3: Curriculum design for the top of the speed range

### Takeaway
All high-speed papers grow the forward-command range in stages gated on tracking reward, and the two fastest also tie the command to the robot's current speed (command steps of at most 1-2 m/s, carry-over of running states), which is what keeps high-command samples informative. Tracking kernels at the top end are wider than the common σ = 0.25 default (unit-scale exponential on Hound and BlackPanther2) or include a linear term.

### Cited Findings

**Command-range curricula**
- Grid adaptive curriculum: commands live on a (vx, yaw-rate) grid at 0.5 m/s × 0.5 rad/s resolution, initialised uniform on [−1, 1] in both; when an episode's tracking rewards pass a threshold γ, the neighbouring cells are added to the sampling distribution with probability 1. A box-adaptive variant that grows each axis independently "excludes extremes of the command space" — [Margolis et al.](https://arxiv.org/abs/2205.02824)
- Without a curriculum, uniform sampling over vx in [−4, 4] m/s and yaw rate in [−5, 5] rad/s fails to learn, because random exploration rarely produces fast motion and the reward stays small — [Margolis et al.](https://arxiv.org/abs/2205.02824)
- The successor code base uses reward-fraction thresholds of 0.8 for linear-velocity tracking and 0.5 for yaw tracking, 25 bins in vx, a hard limit of ±10 m/s and tracking σ = 0.25 (defaults in the public config, which belongs to the later Go1 work, not the Mini Cheetah paper) — [walk-these-ways config](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot_config.py)
- Hound: forward command "uniformly sampled from U(−0.3, 1.5) m/s at the beginning", broadened to U(−1.4, 7.0) m/s by the end, while the weights of the linear and angular velocity rewards are raised gradually because "as the robot runs at higher speeds, it receives larger penalties due to a reward term with a negative coefficient" — [Shin et al.](https://arxiv.org/abs/2312.17507)
- BlackPanther2: two stages. Stage I expands the target range from [−1, 1] to [−2, 6] m/s; Stage II expands it to [−2, 12] m/s with yaw in [−1, 1] rad/s and switches the regularisation set (below) — [Tao et al., RA-L 2026](https://arxiv.org/abs/2609.13289)
- BlackPanther2 adaptive command scheduling: the next command is restricted to [v_curr − Δv, v_curr + Δv] around the current velocity with Δv = 1 m/s ("Δv = 1 balances responsiveness and stability"); replacing it with uniform command sampling drops sim-to-sim top speed from 12.4 to 11.0 m/s and worsens the stability index from 1.000 to 1.452 — [Tao et al., RA-L 2026](https://arxiv.org/abs/2609.13289)
- S-Cheetah: the commanded velocity is slew-limited every step, v_{t+1} = v_t + clamp(v* − v_t, −a_max·Δt, a_max·Δt) with a_max sampled from a range; separately the command range starts at 10% of the full range and grows by 0.1 per iteration once mean tracking reward passes 80% (linear) or 60% (angular) — [Li and Bai](https://arxiv.org/abs/2605.27909)
- Go2 mixture-of-experts: the range starts at ±0.5 m/s with a 10% chance of a stationary command; direct training on the full range "enables rapid progression through difficulty levels but frequently yields unstable gaits"; maximum commands are capped per terrain type during training only — [Wu et al.](https://arxiv.org/abs/2602.00678)
- Simulation-only A1 study: a per-environment adaptive curriculum on terrain height and forward command, scoring each episode +1, −1 or 0 from episode length and mean forward velocity; 64% of environments ended up limited by their per-environment cap — [Biomimetics 2024 paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10813166/)
- ANYmal: the curriculum acts on the cost side instead. All cost terms except the velocity objectives are multiplied by a factor that starts at 0.3 and rises by k ← k^0.997 — [Hwangbo et al.](https://arxiv.org/abs/1901.08652)
- Imitation first, then relax: imitate a reference in stage 1, then raise velocity-tracking and regularisation weights in stage 2, with speed-dependent imitation versus tracking weights — [Tao et al., Huygens paper](https://arxiv.org/abs/2609.13290)

**Episode starts from running states**
- Hound: "we saved the robot's final state from the previous episode and used it as the initial state for the next episode with a 25% probability"; for those episodes the command change between episodes is capped at 2 m/s; episodes that start from rest ramp the command over the first second; episodes are 4 s long — [Shin et al.](https://arxiv.org/abs/2312.17507)

**Reward kernels for velocity tracking**
- Mini Cheetah: exp(−|v − v_cmd|²/σ), weight 0.02 (yaw 0.01); σ is not given in the paper text — [Margolis et al.](https://arxiv.org/abs/2205.02824)
- Hound: 6.0·exp(−‖v_des − v‖²) for linear velocity and 3.0·exp(−1.5·(yaw error)²) — [Shin et al.](https://arxiv.org/abs/2312.17507)
- BlackPanther2: exp(−(v_cmd − v)²) with weight 1.0, yaw term of the same form with weight 0.5 — [Tao et al., RA-L 2026](https://arxiv.org/abs/2609.13289)
- Wheeled ANYmal: exp(−2.0·‖v − v_des‖²) + v_des·v, an exponential kernel plus a linear projection term; a standing term 2.0·exp(−2.0·‖v‖²) replaces it when |v_des| < 0.05 — [Lee et al.](https://arxiv.org/abs/2405.01792)
- A1 high-speed running: a linear kernel "1 − |v_base − v_des|" (weight 0.1) with v_des sampled from 0.7 to 4 m/s at each reset, no curriculum reported — [Bellegarda et al.](https://arxiv.org/abs/2103.06484)
- A1 energy gaits: a penalty on deviation from target forward speed (weight 20) plus a survival bonus of 20 times the target speed — [Fu et al.](https://arxiv.org/abs/2111.01674)
- Go2 mixture-of-experts: σ starts at 0.25 and is widened with command magnitude and terrain difficulty, σ_now = σ + min(e^{L/10} − 1, 1)·(σ_vel − σ), where σ_vel interpolates from σ up to a per-terrain maximum as the command grows — [Wu et al.](https://arxiv.org/abs/2602.00678)
- Narrow kernel exp(−(v_cmd − v)²/0.02) is used in the simulation-only A1 study, which tops out near 2 m/s — [Biomimetics 2024 paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10813166/)
- Hound barrier framework: velocity error is a relaxed-log-barrier constraint with bounds ±0.4 and δ = 0.2; the relaxed barrier "allows gradient steps under constraint-violation" — [Kim et al.](https://arxiv.org/abs/2409.15780)
- ANYmal: a bounded logistic kernel K(x) = −1/(eˣ + 2 + e⁻ˣ) applied as a cost — [Hwangbo et al.](https://arxiv.org/abs/1901.08652)

**Stage-dependent regularisation (BlackPanther2, Stage I / Stage II)**
- Angular velocity xy −0.02 / −0.5; orientation −5 / −100; base height −10 / −20; joint acceleration −2.5e-7 / −1.0e-7; abduction position −1.0 / off; collision −1.0 / off; foot clearance −0.2 / off; foot slip off / −0.01; yaw rate off / −0.5; abduction mirror off / −0.5. Constant in both stages: vertical velocity −2.0, joint power −1e-6, action rate −0.01, smoothness −0.005, joint position limits −10.0 — [Tao et al., RA-L 2026](https://arxiv.org/abs/2609.13289)

### Inferences
- With σ = 0.25, a policy 1.5 m/s below its command earns exp(−9) ≈ 0.0001 of the tracking reward, so the reward is flat there; with the unit-scale kernel used on Hound and BlackPanther2 the same error still earns exp(−2.25) ≈ 0.11 (my arithmetic). The fastest hardware results therefore use kernels about four times wider than the common default, or add a linear term (wheeled ANYmal, A1).
- BlackPanther2's command scheduling and Hound's state carry-over solve the same problem: a top-speed command is only ever issued to a robot that is already near that speed, so no sample is spent on a standing robot receiving a 7-12 m/s command with zero tracking reward.
- In the grid curriculum the share of samples at the top bin falls as the grid grows, because all unlocked cells are sampled with equal probability (my reading of the update rule); no paper states the share directly.
- Tightening posture terms only in the second stage (orientation −5 to −100, base height −10 to −20) suggests the order "first reach mid speed loosely, then stiffen posture while extending speed".

### Gaps
- No paper reports the fraction of episodes or environments assigned to top-speed commands.
- The Mini Cheetah paper gives the threshold γ and the kernel σ only in its code; the values listed here come from the successor repository and may differ from the Mini Cheetah runs.
- BlackPanther2 gives no expansion threshold for its grid curriculum and no description of its "adaptive-weight regularization" rule.
- No controlled comparison of linear versus exponential tracking kernels at high command speeds was found.
- No ablation of the Hound 25% state carry-over is reported, so its individual contribution is unknown.

## Key Question 4: Payload — one policy for loaded and unloaded running, and reported speed loss

### Takeaway
Papers handle payload by randomising an added base mass and its position per episode and letting a privileged-latent student or estimator infer it from a short history (5 to 50 steps); the only loaded-versus-unloaded top-speed pair I found is simulated (A1: over 4 m/s unloaded, 3.5 m/s with 10 kg, about 83% of body mass). None of the hardware results above 4 m/s reports a payload test.

### Cited Findings
- A1 high-speed running: payload of 0-5 kg added with probability 0.8 (so one episode in five is unloaded), placed at randomised base offsets; link masses 80-120% with inertia adjusted; friction 0.5-1 — [Bellegarda et al.](https://arxiv.org/abs/2103.06484)
- Same paper, results: over 4 m/s unloaded and 3.5 m/s with a 10 kg load in Gazebo (twice the trained maximum); 5 kg shows "little noticeable difference in performance from the ideal case"; on hardware a 2 m/s bound with 5 kg, with body height dropping under heavier loads while pitch stays similar — [Bellegarda et al.](https://arxiv.org/abs/2103.06484)
- RMA on A1 (about 12 kg): training payload [0, 6] kg, centre of mass ±0.15, motor strength 0.90-1.10, friction [0.05, 4.5]; an 8-dim latent encodes mass and its position, motor strength, friction and terrain height; the adaptation module reads 50 steps (0.5 s) of history and runs at 10 Hz against a 100 Hz base policy — [Kumar et al.](https://arxiv.org/abs/2107.04034)
- RMA hardware: carries up to 12 kg (100% of body weight) with a high success rate, while the same policy without adaptation fails to move above 8 kg; the reward targets only 0.35 m/s — [Kumar et al.](https://arxiv.org/abs/2107.04034)
- Mini Cheetah (9 kg): payload −1.0 to 3.0 kg, body centre of mass ±0.10 m, motor strength 90-110%, friction 0.05-4.00; a 15-step history student; no hardware payload test — [Margolis et al.](https://arxiv.org/abs/2205.02824)
- Go1 multi-gait: payload −1.0 to 3.0 kg, motor strength 90-110%, friction 0.40-1.00 — [Margolis and Agrawal](https://arxiv.org/abs/2212.03238)
- Go2 mixture-of-experts: payload [−1, 1] kg, link mass ±10%, base centre of mass ±3 cm per axis, actuator strength ±20%, friction [0.5, 1.5], history of 5 steps — [Wu et al.](https://arxiv.org/abs/2602.00678)
- Go2-W (22 kg): added base mass from −1 kg to 5 kg, friction [0.05, 1.5], action latency 3 to 8 steps — [Matsuzawa et al.](https://arxiv.org/abs/2606.21387)
- Hound, high-speed: "The body mass, inertia, and center of mass positions, which are difficult to identify, were randomized"; no payload — [Shin et al.](https://arxiv.org/abs/2312.17507)
- Hound, barrier framework: biped mode carried a 7.5 kg box with push recovery, with payload included in the privileged state during training — [Kim et al.](https://arxiv.org/abs/2409.15780)
- Two-phase payload adaptation on Go1: a nominal policy is trained unloaded for 1000 iterations, then a residual adaptive policy is trained jointly for 500 iterations with payload resampled every 4 s (up to 4 kg initially, each of four balls redrawn from [0, 2.5] kg); history of 5 steps; hardware up to 10 kg; the baseline with base mass randomised over [0, 10] kg showed "foot scuffing and instability at higher payloads" — [MULE](https://arxiv.org/abs/2505.00488)
- A1 energy gaits: a 1 kg load (training range 0.0-0.5 kg) left walk and trot patterns unchanged; the bounce was not tested loaded — [Fu et al.](https://arxiv.org/abs/2111.01674)
- A load-characteristics model with a proprioceptive load estimator is reported to improve heavy-load locomotion on rough terrain (abstract level only) — [Chang et al., ICRA 2025](https://arxiv.org/abs/2507.07825)
- ATRos on Go2-W randomises "body and link masses, center of mass, payloads, ground properties, motor strength, PD gains, actuation delay"; ranges not given — [ATRos](https://arxiv.org/abs/2510.09980)

### Inferences
- The simulated A1 loss is at least 12% for a load of 83% of body mass (3.5 against "over 4" m/s); the reader's 9-11 kg on 23 kg (39-48% of body mass) costing roughly 10% (5.0-5.4 against 5.6-6.0 m/s) is in the same range, so the reader's payload penalty is not unusual.
- Published payload ranges are small relative to body mass except RMA (0-50%) and the A1 sprint paper (0-42%); the reader's load fraction sits at the top of what has been trained in one policy.
- Mixing unloaded episodes is standard (probability 0.2 in the A1 sprint paper), which matches the reader's one-in-four choice.
- Since the Mini Cheetah paper finds privileged information helps most at high speed, a teacher with mass and centre-of-mass inputs plus a history student is the best-supported design for one loaded-and-unloaded sprint policy; no paper tests this claim with payload at speed.

### Gaps
- No hardware paper above 4 m/s reports top speed with and without payload.
- No paper found that reports how payload shifts which actuator limit binds (speed versus torque).
- The MULE and Chang et al. papers give no speed numbers, and neither is a high-speed study.
- Payload position randomisation units in the A1 sprint paper are printed as mm and are probably metres; not resolved.

## Key Question 5: Slopes plus speed plus mixed commands in one policy

### Takeaway
I found no paper that keeps a top speed above 4 m/s in the same blind policy that also handles 15-25° slopes; the high-speed results are flat-ground policies with narrow lateral and yaw ranges, and where one paper shows both (Go2: 4.01 m/s flat, 30° slope at 1.53 m/s) it describes a separate high-speed model. The methods offered for combining them are per-terrain command caps, terrain- and command-dependent tracking tolerance, mixture-of-experts gating, and expert distillation followed by RL fine-tuning.

### Cited Findings
- Flat-only training for speed: the Mini Cheetah policy trained on flat ground only (it did climb a steep pebble incline in a qualitative test); Hound's 6.5 m/s policy was tested on a treadmill and a track with no slopes; BlackPanther2 reports no terrains or slopes and ran indoors with lateral tethers — [Margolis et al.](https://arxiv.org/abs/2205.02824); [Shin et al.](https://arxiv.org/abs/2312.17507); [Tao et al.](https://arxiv.org/abs/2609.13289)
- Narrowed side commands for speed: ANYmal's high-speed policy used forward ±1.6 m/s with lateral ±0.2 m/s and yaw ±0.3 rad/s, against ±0.4 m/s and ±1.2 rad/s in the general policy; BlackPanther2 keeps yaw in [−1, 1] rad/s over a [−2, 12] m/s forward range — [Hwangbo et al.](https://arxiv.org/abs/1901.08652); [Tao et al.](https://arxiv.org/abs/2609.13289)
- Go2 mixture-of-experts: trained on seven terrains (flat, wave, slope, rough slope, stairs up, stairs down, obstacle) with slopes from 5.7° to 29.6° and friction [0.5, 1.5]; the multi-terrain model uses a 2 m/s command range, while "the high-speed model utilizes a lower reference height of 0.33m" and "for high-speed locomotion training on flat ground, we introduce an external hip symmetry reward" — [Wu et al.](https://arxiv.org/abs/2602.00678)
- Same paper, hardware: 4.01 m/s on flat ground at friction 0.6; 30° slope at friction 0.71 at 1.53 m/s average; stairs at 1.31 m/s average; above a certain command magnitude the robot "fails to accurately track the target linear velocity on complex terrains such as wave, stairs, and obstacle" and "this tracking discrepancy induces instability during the training process" — [Wu et al.](https://arxiv.org/abs/2602.00678)
- Same paper, remedies: per-terrain caps on the maximum command during training, tracking σ widened with terrain level and command magnitude, a gate over K experts fed by a 5-step history plus the command, and a load-balancing loss to stop gate collapse; a single-encoder baseline scores 0.5786 against 0.6713 on the paper's robustness metric — [Wu et al.](https://arxiv.org/abs/2602.00678)
- Adding behaviours costs flat-ground speed tracking: on Go1 the linear-velocity tracking reward is 0.94 for a gait-free baseline against 0.92 (trot), 0.88 (bound), 0.85 (pronk) and 0.83 (pace) for the multi-behaviour policy; "the benefits of adding MoB can come at a cost to in-distribution task performance", and the paper says the multi-behaviour policy limits flat-ground sprinting — [Margolis and Agrawal](https://arxiv.org/abs/2212.03238)
- Speed experts distilled into one policy: three speed-specific A1 policies were distilled into a velocity-conditioned student with an L2 imitation loss annealed to zero over 2,500 epochs, then 2,500 more epochs of RL alone; naive multi-speed training lost the fast gait — [Fu et al.](https://arxiv.org/abs/2111.01674)
- Terrain experts distilled into one policy (ANYmal D, depth-camera policy, so outside the blind constraint): nine terrain experts distilled with a DAgger-like procedure lose 10.4% success on average; RL fine-tuning brings the student to 3.1% above the experts; "On its own, RL is not suitable for training a policy for all terrains from scratch" because the policy "collapses to a single mode" — [Parkour in the wild](https://arxiv.org/abs/2505.11164)
- Hound barrier framework trains on slopes up to 27° and assigns gaits by task: trot (T = 0.72 s) for rough terrain, rotary gallop for fast running, transverse gallop for high steps — [Kim et al.](https://arxiv.org/abs/2409.15780)
- Wheeled ANYmal: terrain parameters are kept in the curriculum when the expected score lies between two thresholds, where the score is 1.0 when "the velocity tracking error is less than 20% of the command speed"; slope tests in simulation used friction 0.7 — [Lee et al.](https://arxiv.org/abs/2405.01792)
- Go2-W: separate flat and rough policies rather than one (flat vx ±1.0 m/s with 20,000 iterations; rough vx ±0.6 m/s with 40,000 iterations); slopes from 0° to 20° and stairs from 5 to 25 cm in evaluation — [Matsuzawa et al.](https://arxiv.org/abs/2606.21387)
- Low friction with speed: the Mini Cheetah randomises friction over 0.05-4.00 and handled an icy patch while spinning; the Go2 sprint was measured at friction 0.6 — [Margolis et al.](https://arxiv.org/abs/2205.02824); [Wu et al.](https://arxiv.org/abs/2602.00678)

### Inferences
- The published pattern is two regimes in one command space: a high-speed regime on flat ground with small lateral and yaw commands, and a slow regime (up to about 2 m/s) on slopes and stairs. Per-terrain command caps encode this directly and are the cheapest way to add slopes without spending high-speed samples on terrain where they cannot be tracked.
- The best-documented route to one policy that keeps expert-level performance is: train specialists, distil, then fine-tune with RL (the fine-tune step recovered the 10.4% distillation loss in the one paper that measured it). That evidence is for terrain skills with vision, not for top speed.
- A velocity-relative terrain score (error under 20% of command) is a ready-made gate for a combined speed and slope curriculum.
- Direct evidence that slope training lowers flat-ground top speed is absent; the closest evidence is the Go1 tracking-reward drop from adding behaviours and the fact that every fast paper avoided the question by training flat-only or separately.

### Gaps
- No paper found reporting flat-ground top speed before and after adding slope training to the same policy.
- No blind policy found that demonstrates above 4 m/s and 25° slopes together; no result at all for high speed on 15-25° slopes at friction 0.6.
- Terrain shares (fraction of environments per terrain type) are not reported in the readable text of any paper here; the Go2 paper's per-terrain command caps and curriculum schedule are in tables I could not read.
- The Go2 paper is internally inconsistent on whether the 4.01 m/s run used a separate high-speed model or "the identical training configuration on flat ground".
- No distillation paper measures loss of top speed specifically.

## Key Question 6: Self-collision and leg-leg clearance at speed

### Takeaway
Published high-speed work uses only generic tools: a small self-collision or thigh/calf contact penalty, abduction and hip-symmetry rewards that fix stance width, foot-placement regularisation toward a nominal stance, and joint-limit penalties. I found no paper that describes front-hind foot (or wheel) interference of one side at speed, or a reward, termination or constraint aimed at it.

### Cited Findings
- Mini Cheetah: self-collision penalty −0.02 and joint-limit violation −0.2 in the reward — [Margolis et al.](https://arxiv.org/abs/2205.02824)
- Go1 multi-gait: thigh/calf collision penalty −0.02; stance width is a command tracked through a Raibert-heuristic foot-placement reward (−0.2), over a commanded range of 0.05-0.45 m — [Margolis and Agrawal](https://arxiv.org/abs/2212.03238)
- BlackPanther2: collision penalty −1.0 and abduction-position penalty −1.0 in Stage I only; in Stage II (6 to 12 m/s) these are dropped and an abduction-mirror term (−0.5) is used instead; the paper does not discuss leg-leg contact — [Tao et al., RA-L 2026](https://arxiv.org/abs/2609.13289)
- Go2 high-speed model: hip symmetry reward r = (|vx_cmd|/‖v_cmd‖)·(|q_FL_hip + q_FR_hip| + |q_RL_hip + q_RR_hip|) scaled by the forward share of the command, plus a hip joint position reward to reduce outward thigh abduction — [Wu et al.](https://arxiv.org/abs/2602.00678)
- Hound barrier framework: no self-collision or foot-spacing constraint; a Cartesian foot-position regularisation relative to nominal posture and barrier constraints on joint positions (for example ±π/6 on roll) and on joint velocity — [Kim et al.](https://arxiv.org/abs/2409.15780)
- Hound high-speed: self-collision handling not stated; a contact-velocity penalty (−6.0) on vertical foot speed just before touchdown and a slip penalty (−0.16) — [Shin et al.](https://arxiv.org/abs/2312.17507)
- Wheeled ANYmal: a body-contact penalty on every contact except the wheels and a knee soft-limit penalty to stop "the knee joint flipping in the opposite direction"; no self-collision term in the readable text — [Lee et al.](https://arxiv.org/abs/2405.01792)
- Go2-W: a general collision penalty with weight −1.0 and no further detail — [Matsuzawa et al.](https://arxiv.org/abs/2606.21387)
- Gallop papers: the spine robot's gallop reward shapes only the timing offset within the front pair and within the rear pair (r = exp(−Δδ²/σ²), product of front and rear terms) with "no explicit front-rear phase constraint", and it describes no handling of front-hind overlap — [Li and Bai](https://arxiv.org/abs/2605.27909)
- A1 sprint, dog-imitation sprint and simulation-only A1 papers: self-collision not discussed; terminations are falls or non-foot ground contact — [Bellegarda et al.](https://arxiv.org/abs/2103.06484); [Zhang et al.](https://arxiv.org/abs/2402.13473); [Biomimetics 2024 paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10813166/)
- From search snippets only (not opened): a high-speed collision-avoidance paper penalises "collisions on the base, thighs, and calves, and horizontal collisions on the feet"; a hierarchical quadruped paper penalises any link-link collision; a low-gravity jumping paper notes "a serious risk of collisions between the legs" from aggressive foot motion — [Agile But Safe](https://arxiv.org/abs/2401.17583); [hierarchical RL paper](https://arxiv.org/abs/2506.20036); [cat-like jumping paper](https://arxiv.org/abs/2106.09357)

### Inferences
- The fastest robots avoid the problem by gait rather than by reward: a trot keeps the front and hind feet of one side out of phase, so they are never gathered under the body at the same moment, and none of these papers needed a clearance term. A gait with one wheel on the ground at a time is closer to a gallop, where same-side feet do approach each other, and gallop papers do not address the overlap.
- The available levers in the literature, in order of how directly they were used at speed, are: lateral offset through abduction or stance-width shaping (BlackPanther2, Go2, Go1), a contact penalty or termination on the specific body pair, and a barrier-style constraint on a clearance distance. The last is my extension of the Hound barrier formulation, which is used for foot clearance from the ground, not foot-to-foot distance.
- Wheels make the interference envelope larger than point feet (0.086 m radius on each of two wheels), which no legged paper has to consider.

### Gaps
- No primary source found for a front-hind same-side foot or wheel distance reward, termination or constraint at high speed; a search for foot-distance and leg-crossing terms returned only generic self-collision penalties.
- No paper reports how a self-collision penalty or termination affects top speed.
- No wheeled-legged paper discusses wheel-wheel interference.
- The three snippet-only items above were not read in full and are unverified.
