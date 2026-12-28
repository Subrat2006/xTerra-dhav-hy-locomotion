<!-- Reading list (2026-11-17): sim-to-real papers for the DHAV-1W high-speed dash, mapped to our pipeline (mjlab training, CPU MuJoCo evaluator, eval_realworld.py) and to the problem-statement rules. -->
# Sim-to-real papers for the 100 m dash

**Why this matters.** 60% of the score is the real-robot dash, and we have no hardware data yet. Every motor, turf and latency range in `polish_dr` is a guess.
Most papers below do the same thing: **use a short real-robot log to correct the simulator, then retrain**. That changes only the simulator, so the deployed actor (360 inputs, 50 Hz, schema-2 `deploy.yaml`) stays the same.
Also see `research_pipeline_papers_20261117.md` §A2 (distribution matching, [2504.17857](https://arxiv.org/abs/2504.17857), [2604.11090](https://arxiv.org/abs/2604.11090)) and §A3 (RoboGauge). They are not repeated here.

**Confidence:** HIGH = abstract or official page read. MED = search summary only; check the paper before citing numbers.

---

## 1. Fixing the actuator model: our biggest known gap

The realistic eval says motor strength, rolling resistance and wheel drag cost the most speed, and the knee saturates in 52% of steps. These papers fit the motors from data instead of from guessed ranges.

| Paper | Idea | Data it needs | Fit | Conf. |
|---|---|---|---|---|
| Fey, Margolis, Peticco, Agrawal, **Bridging the Sim-to-Real Gap for Athletic Loco-Manipulation** (UAN), 2025, [2502.10894](https://arxiv.org/abs/2502.10894), [site](https://uan.csail.mit.edu) | **Unsupervised Actuator Net**: learns a corrective torque per joint **without torque sensors**. Because there are no labels, it is trained with RL on the gap between real and simulated transitions. Captures actuator lag and gearbox nonlinearity. | Joint position, velocity and command logs | Sim only, deploy-safe | HIGH |
| Bjelonic, Tischhauser, Hutter, **Towards Bridging the Gap: Systematic Sim-to-Real Transfer for Diverse Legged Robots**, 2025, submitted to IJRR, [2509.06342](https://arxiv.org/abs/2509.06342) | A physics-based **PMSM motor and energy model** inside the RL pipeline. Reported to transfer to 3 main robots and 10 more **without randomizing dynamics parameters**. | Motor parameters plus short identification runs | Sim only, deploy-safe. A principled replacement for our linear 14·(1−ω/45) curve and the guessed battery-sag range | MED (the 32% energy figure is unverified) |
| He et al., **ASAP: Aligning Simulation and Real-World Physics**, RSS 2025, [2502.01143](https://arxiv.org/abs/2502.01143) | Replay real rollouts in sim and train a **delta-action model** that closes the state gap. Freeze it inside the simulator, fine-tune the policy there, and deploy the policy **without** the delta model. | Real rollouts of the current policy | Sim only, deploy-safe. Fits our warm-start fine-tune loop (start at learning rate 1e-5) | HIGH |
| Hwangbo et al., **Learning Agile and Dynamic Motor Skills for Legged Robots**, Science Robotics 2019, [1901.08652](https://arxiv.org/abs/1901.08652) | The original **actuator network**: an MLP that maps a short history of position error and velocity to torque. | Needs measured torque or current | Sim only. Background; UAN removes the torque-sensor requirement | HIGH |
| **Sampling-Based System Identification with Active Exploration for Legged Robot Sim2Real**, 2025, [2505.14266](https://arxiv.org/abs/2505.14266) | Sampling-based system identification that **chooses the excitation motions** so the parameters can be identified | Short dedicated hardware runs | Sim only. Helps design the calibration run so it actually excites knee speed and wheel drag | MED |

## 2. The wheeled-legged and outdoor evidence base

| Paper | What transfers to us | Conf. |
|---|---|---|
| Margolis et al., **Rapid Locomotion** (RSS 2022), [2205.02824](https://arxiv.org/abs/2205.02824) | Already on our list. The new sim-to-real detail: **3.4 m/s average over a 10 m dash on grass**, against a 3.9 m/s flat top speed. A gyro-and-encoder policy with friction, restitution, payload and motor-strength DR, so expect a speed loss on turf | HIGH |
| Dai, Liu, Tang, MDPI Machines 2026, [10.3390/machines14050568](https://doi.org/10.3390/machines14050568) | A wheeled quadruped with **10-dimensional DR including payload**, deployed zero-shot | MED |
| CTBC, [2509.02986](https://arxiv.org/abs/2509.02986) (a wheeled biped) | Friction 0.2–1.6, and **restitution 0–1 as a stand-in for tire damping** and energy loss on edges. We have no restitution DR | MED |
| Chamorro et al. (already listed), [2402.06143](https://arxiv.org/abs/2402.06143) | Hardware lesson: **too much friction lets wheels grip edges**, which fails on the real robot. Tire irregularities make the wheel briefly lose contact | HIGH |
| FLORES (already listed), [2507.22345](https://arxiv.org/abs/2507.22345) | Same pipeline shape as ours: train in Isaac, **check in MuJoCo**, then hardware. DR covers joint friction, motor strength, PD gains and observation delay | HIGH |
| **UEREBot**, 2026, [2602.07363](https://arxiv.org/abs/2602.07363) | Randomizes **end-to-end latency** and ground contact; tested on a real grass field | MED |
| **mjlab technical report**, 2026, [2601.22074](https://arxiv.org/abs/2601.22074) | Our own framework. It has no hardware results of its own, so we are on our own for mjlab → real validation. That is a reason to keep `eval_realworld.py` independent of training physics | HIGH |

## 3. What no paper covers

- **Battery voltage sag:** no locomotion paper models it. Our `BatteryVoltage` event is ahead of the literature; the closest is the PMSM energy model in [2509.06342](https://arxiv.org/abs/2509.06342).
- **Wheel rolling resistance on grass:** no paper models it directly. Restitution DR (CTBC) and soft contact (`research_pipeline_papers_20261117.md` §A6) are the nearest.

---

## Suggested sim-to-real plan

1. **One hardware log session**, about 5–10 min, using the motions [2505.14266](https://arxiv.org/abs/2505.14266) recommends:
   - wheel-only top speed on turf
   - free-wheel spin-down
   - leg sweeps at increasing speed
   - one timed 100 m
2. **Fit the simulator.** Start with distribution matching (`research_pipeline_papers_20261117.md` §A2) for knee no-load speed, joint friction and wheel drag. If the gap is still large, add a UAN or ASAP correction. All of these are sim-only.
3. **Narrow the `polish_dr` ranges** around the fitted values, fine-tune from model_75 at learning rate 1e-5, and confirm with `eval_realworld.py` before going back on hardware.
4. Log each step as an experiment folder, so the sim-to-real work appears in the report's ablations.
