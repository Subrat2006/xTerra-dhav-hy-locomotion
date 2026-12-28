<!-- Paper-search notes behind 2026-11-25-speed-stability-guide.md, stream on top speed of learned legged and wheeled-legged robots: every source with what was read, how it was read, and what was not found. Written by a search agent; numbers tagged READ were seen through a page-summarising tool unless the file says otherwise. -->
# Stream A: top speed of learned legged / wheeled-legged locomotion (2026-11-25)

Evidence tags: READ = full text or full HTML page opened and the number seen (by a page-reading tool that returned extracted text; section/table locations are the tool's report of the paper). ABSTRACT = only abstract or search snippet. SECONDARY = news or blog.
Caveat: several pages were summarised by a fetch tool, not read verbatim. Treat table-level numbers as "READ via extraction". Not opened at all: Nature MI 2022 (paywall redirect), PMC Biomimetics 2024 (captcha), MDPI pages (403), Smith IJRR 2010 full text (403), arXiv 2111.01674 full text (too large), Chen ICRA 2024.

## Q1. How learned legged robots reach top speed

### Cassie 100 m dash -- "Optimizing Bipedal Locomotion for The 100m Dash With Comparison to Human Running", arXiv 2508.03070 (2025). https://arxiv.org/html/2508.03070v1 -- READ
- Robot: Cassie biped, 10 actuated joints. Mass not stated. Policy 40 Hz, PD 2 kHz (Sec. II).
- Gait: running with an aerial phase; appears at about 2 m/s (Sec. IV). Parameters: swing ratio and stride frequency; hand-tuned map ratio 0.4-0.8, freq 1.25-1.875, training spread +-0.2 / +-0.625 (Sec. III-A).
- Speed: hardware 4 m/s command gave 3.83, 4.10, 3.65 m/s (Table I, Sec. VI). Sim 4 m/s command gave about 4.08-4.10 m/s. Sim holds a 5 m/s command without falling; hardware cannot do 5 m/s reliably (about 22 s dashes, over 4.5 m/s average mentioned in Sec. VI).
- Curriculum: none named. One policy on forward commands 0-5 m/s (Sec. III-A, V-A). Speed to gait-parameter curve optimised by scoring gaits with 4 equal costs (speed error, CoT, torque, motor velocity; falls score 0) (Sec. III-B). Result: frequency falls and holds between 2 and 4 m/s then rises; ratio plateaus near max after about 4 m/s (Fig. 3).
- Actuator model: not specified. Limit: hip-roll motors reach max torque above about 3 m/s; authors hypothesise this caps ground reaction force (Sec. IV).
- Limit and gap: sim-to-real gap attributed to model inaccuracies (Sec. VI). Falls: only in standing/stepping transitions (under 10% success before fixes, 100% over 20+ trials after) (Sec. V-C).
- Wheeled-legged use: the idea of a speed-dependent gait-parameter map (frequency/duty vs speed command), and of scoring candidate maps on rollouts, can be copied for the hop-trot clock. Wheels cannot roll sideways so only the forward-speed map matters.

### Spot (RAI Institute) -- "High-Performance Reinforcement Learning on Spot: Optimizing Simulation Parameters with Distributional Measures", arXiv 2504.17857 (already covered by id; only the news numbers are new)
- IEEE Spectrum, 21 Feb 2025, https://spectrum.ieee.org/ai-institute -- SECONDARY (page read).
- 5.2 m/s sustained (factory 1.6 m/s). Gait: trot-like with flight phase, described as discovered behaviour. Limit (authors' quote in the article): battery could not supply enough power; no battery-voltage data so the model could not capture it. Detailed actuator models learned from real robot data.
- Search snippet only (ABSTRACT level, not opened by us): knee torque limit modelled as torque-speed and torque-position envelope (Fig. 3), hips flat max.
- Wheeled-legged use: if speed saturates, check supply voltage/power sag at the DC bus, not only the motor curve. Wheel motors add to this load.

### Biped humanoid running -- "Chasing Stability: Humanoid Running via Control Lyapunov Function Guided RL", arXiv 2509.19573 (2025). https://arxiv.org/html/2509.19573v1 -- READ
- Unitree G1; mass not stated. Training commands 1.1-3 m/s (Sec. III-B); hardware treadmill about 2.2 m/s (Sec. IV). Gait: single support then flight phase, full flight phase on hardware (Fig. 6). No curriculum, forward speed sampled uniformly, 2% of envs commanded to stand.
- Reward weights (Table I): torque 1e-5, action rate 1e-3, torque limit 1.0, joint limit 1.0, CLF tracking 10.0, CLF decay 1.0, holonomic position 4.0, holonomic velocity 2.0, contact 3.0. Actuator torque-speed model not described. No speed limiter identified; no falls reported.
- Use: shows that a torque-limit penalty (weight 1.0) is the only actuator-aware term some successful runners use; weak evidence.

### Bellegarda et al. -- "Robust High-speed Running for Quadruped Robots via Deep Reinforcement Learning", arXiv 2103.06484, IROS 2022. https://arxiv.org/abs/2103.06484 -- ABSTRACT (abstract page read)
- Unitree A1 (about 12 kg; 5 kg = 42% of nominal mass is stated). Gaits: bounding and galloping emerge with little reward shaping; action space is task-space foot position.
- Sim-to-sim (Gazebo) over 4 m/s unloaded, 3.5 m/s with 10 kg (83% of nominal mass). Hardware: bounding 2 m/s with 5 kg. Gap: sim over 4 vs hardware 2 (different loads, so not like for like).
- Reward, curriculum, actuator model, limiter: not read.
- Use: closest published payload-carrying run (10 kg load, 83% of body mass), a sim top speed drop of about 0.5 m/s from payload.

### CPG-RL gait transitions -- Shafiee, Bellegarda, Ijspeert, "Viability leads to the emergence of gait transitions in learning agile quadrupedal locomotion on challenging terrains", Nature Communications 2024 (arXiv 2306.07419 "DeepTransition"). https://arxiv.org/html/2306.07419v2 -- READ (about 100k of 128k characters seen)
- Unitree A1 (Go1 also trained in Isaac Gym). Mass not stated in what I saw.
- Speeds: hardware 1.3 m/s over four gaps (Table 2); sim up to 1.5 m/s. This paper is slow; it does not inform top speed.
- Gait: flat-terrain walk 0.3-1.0 m/s and trot 0.9-2.1 m/s training ranges (Methods). Trot-to-pronk emerges before gaps and back to trot after.
- Reward: viability (forward progress plus velocity tracking, cap on gaps), CoT = P/(m g v), peak contact force penalty above 180 N, base orientation. Weights are given only as high/medium (about 50% of high)/low (about 1% of high) levels; numbers in the supplement, not seen. Peak forces rose after trot-pronk transition in all high-success cases.
- Curriculum: none ("without a dynamical model, MPC, curriculum, or mentor"). Desired velocity resampled at each reset.
- Actuator: foot positions via IK, joint PD, gains not given. Failure: episode ends if body height below 15 cm.
- Use: shows a fixed-gait generator limits upper speed (ω upper bound is a linear function of desired velocity, Eq. 5). Not a source of speed numbers.

### Fu, Kumar, Malik, Pathak -- "Minimizing Energy Consumption Leads to the Emergence of Gaits in Legged Robots", CoRL 2021, arXiv 2111.01674. https://arxiv.org/abs/2111.01674 -- ABSTRACT (abstract opened; full text too large)
- Gaits like horse and sheep emerge from energy minimisation on flat ground. The search tool's summary said the high-speed policy converges to bouncing with about half the cycle in flight and computed Froude numbers; we could not verify that from the full text. Treat as unverified.

### Lead checks that did not give new top-speed data
- Tencent "Lifelike agility and play in quadrupedal robots", Nature Machine Intelligence 2024, arXiv 2308.15143 -- ABSTRACT/search result only. Robot MAX; the pages give no speed numbers; about agile obstacles and chase-tag, not top speed.
- Nature MI 2022 imitation-relaxation RL (s42256-022-00576-3), 5 m/s on an electric quadruped -- SECONDARY (search results and Guinness page listing only; paper paywalled). Not read.
- KAIST Hound, Mini Cheetah 3.9 m/s, BlackPanther2: already covered, not repeated.

### Cross-paper pattern for Q1 (observed, our synthesis)
- Gaits at top speed: every high-speed result that states a gait has a flight phase (Spot trot with flight; Cassie run with aerial phase; G1 run with flight; A1 bound/gallop). Pronk appears only for gap crossing.
- Speed commands: no paper with a high top speed uses a plain fixed speed range; Cassie samples 0-5 m/s uniformly and optimises the gait map; the KAIST/Black Panther-type results (covered) rely on adaptive scheduling.
- Authors' own limiters: motor torque saturation (Cassie hip roll above about 3 m/s), battery power (Spot), simulated model error (Cassie).

## Q2. Do wheeled-legged robots exceed wheel rim speed by adding leg strokes?

**Finding: We found no published learned or model-based result where a driven-wheel legged robot goes faster than its wheel rim speed by adding leg strokes.** The closest items:

1. Smith, Poulakakis, Trentini, Sharf, "Bounding with Active Wheels and Liftoff Angle Velocity Adjustment", IJRR 29(4):414-427, 2010, DOI 10.1177/0278364909336807. Via crossref page (api.crossref.org) -- ABSTRACT. Robot PAW (Platform for Ambulating Wheels), a hybrid wheel-leg robot, bounding gait. Abstract: tests that forward speed increases with larger leg liftoff angles, and that distally mounted actuated wheels can be used in running gaits such as the bound; both found valid. No numeric speeds seen. A 2006 McGill thesis snippet (search result only, SECONDARY) says actively controlled wheels gave lower speeds, lower efficiency and less repeatability than blocked wheels in its comparison. Applies directly in concept (bounding with powered wheels), but small, old, model-based, no numbers read. This is the only item we found that combines driven wheels, a running gait and leg-angle speed adjustment.
2. Bjelonic et al., "Skating with a Force Controlled Quadrupedal Robot", IROS 2018, arXiv 1809.03557 -- ABSTRACT (search results). ANYmal with passive wheels or ice skates; glide-and-push; abstract says CoT lower by up to 80% than walking gaits. No top speed seen. Passive wheels, so push strokes add speed, but speed is not reported.
3. Bjelonic et al., "Keep Rollin' - Whole-Body Motion Control and Planning for Wheeled Quadrupedal Robots", RA-L 2019, arXiv 1809.03557v2 (ID of the file I opened; the search result linked the skating paper to the same arXiv number string, so check: the PDF I opened is Keep Rollin', and the skating paper id could not be confirmed. Do not cite 1809.03557 for skating without checking). -- READ (PDF opened). ANYmal with 4 torque-controlled wheels, driving 4 m/s, previous record 1.5 m/s cited from Hwangbo 2019 (Sec. V-D); CoT 0.1 at 2 m/s, 63.64 W; CoT 83% lower than trot and 17% lower than skating (Sec. V-D). Speeds are wheel driving, not stroke-augmented. Gait library exists but the 4 m/s run is wheeled driving. This sets the 4 m/s wheel-only baseline.
4. Chen et al., "Unlocking Versatile Locomotion: A Novel Quadrupedal Robot with 4-DoFs Legs for Roller Skating", ICRA 2024, DOI 10.1109/ICRA57147.2024.10610706 -- ABSTRACT level via search results; full text not opened, no speeds known. Passive wheels, gaits include swizzling, stroking, trot-like (secondary mention in a 2026 MDPI paper not opened).
5. Wang, Fang, Hanna, Xiong, "Efficient and Versatile Quadrupedal Skating: Optimal Co-design via RL and Bayesian Optimization", arXiv 2603.18408 (2026). https://arxiv.org/html/2603.18408v1 -- READ. Go1 with passive 3D-printed roller wheels, mass not reported. Top speed not reported; command 1.5 m/s for CoT study, 2 m/s initial speed for stop test. Gait: trot-like, diagonal pair acts as one skate; wheel yaw angle ψ is the key design variable; ψ = 0 makes forward velocity uncontrollable (Sec. III-B, Fig. 3). Rewards in Table II, weights not reported. No curriculum. PD actuator only. 2D design cuts CoT 14.6% vs 1D (Sec. V-D). Applies: with wheels that cannot roll sideways, a yawed wheel angle (toe-out) is how a skating push gets traction; yaw is a design choice worth testing.
6. SKATER humanoid swizzle skating, arXiv 2601.04948 (2026). https://arxiv.org/html/2601.04948v1 -- READ. 38 kg, 62 mm passive wheels (4 per foot). Sim peak 1.8 m/s, hardware command 1 m/s. Emergent swizzle gait, no imposed timing. Reward weights Table I: linear velocity tracking 3.2, yaw 1.2, alive 0.15, wheel axial slip -0.1, wheel air time -1.0, energy -2e-5, flat orientation -7.0, others in table. Failure: actual speed exceeds command in sim; deceleration sluggish; lateral drift on hardware. Passive wheels, slow.
7. Phase-aware skateboard riding on Go1, arXiv 2602.09370 (2026). https://arxiv.org/html/2602.09370v1 -- READ. Passive skateboard, push/carve/transition phase clock (pushing phi in [1.2 pi, 1.8 pi]); speed not stated; grid-adaptive command scheduling. A learned push-glide cycle with a phase clock is the nearest learned analogue to "stroke adds speed", but speed is unreported.
8. Hybrid wheeled quadrupeds with powered wheels, learned: ATRos arXiv 2510.09980 and ETH Science Robotics (arXiv 2405.01792) are on our covered list. Additional ones we read: 
   - FLORES, arXiv 2507.22345. https://arxiv.org/html/2507.22345v2 -- READ. 16 DoF, wheel motors 8 N m continuous, max tested straight-line 1.5 m/s. No stepping-for-speed.
   - Energy-aware residual RL on 16 kg wheeled Go1, arXiv 2601.10723. https://arxiv.org/html/2601.10723 -- READ. Powered wheels (AK80-6). Top speed not stated, command test range about 1 m/s. Nominal gaits (driving, trot, walking) with learned residuals including wheel velocity residuals. Uses 6-frame history, 50 Hz (same as our setup). Reward weights Table II: forward vel tracking 2, lateral 2, yaw 3, residual magnitude -0.3, orientation -2, vertical velocity -2, energy -1e-5. Gait choice picked for energy not speed.
   - AWARE, arXiv 2604.23761, M20. https://arxiv.org/html/2604.23761v1 -- READ. Hybrid rolling/stepping evasion; no top speed. Real-world success 59% vs sim, attributed to hardware limits. Rolling start-up acceleration 4.13 m/s^2 vs 2.78 m/s^2 stepping (Table IV).
   - Lee et al. Science Robotics 2024 (arXiv 2405.01792 covered). Tech Xplore (5 Jun 2024), https://techxplore.com/news/2024-06-autonomously-wheeled-legged-robot.html -- SECONDARY: up to 20 km/h (about 5.6 m/s, our conversion). A separate search result of arXiv 2405.01792 reported a wheel-speed limit of 6.3 m/s (45 rad/s x 0.14 m radius) and stepping only emerging on steep slopes with commands above 0.5 m/s -- ABSTRACT/snippet level for that detail. Conclusion: that robot's top speed is its wheel speed; stepping was used for obstacles, not speed.
9. Biomimetics 2025 (R-Taichi), "Rolling vs. Swing", vol 10 issue 7 art. 435 -- ABSTRACT (search). A swing/roll hybrid on a wheel-leg design; top speed only 0.7 m/s. Rolling cut swing fluctuation. Not a speed gain.
10. Hosseini et al., IROS 2023 (Bonn), a driving assistant that limits leg swings to keep natural hybrid driving -- ABSTRACT/snippet. Opposite direction (suppresses swing).

### Highest published speeds, wheeled-legged quadrupeds (what we found)
- ANYmal wheeled, 4 m/s (Keep Rollin', abstract and Sec. V-D) -- READ. Reached by wheel driving with a ZMP/WBC controller.
- ETH wheeled-legged robot, 20 km/h (about 5.6 m/s) -- SECONDARY (Tech Xplore); wheel driving plus RL navigation. Spectrum quoted a wheeled ANYmal variant at up to 22 km/h -- search snippet, not opened, unverified.
- Nothing we found exceeds these. Our simulated 5-6 m/s with hop-trot sits at the top of this list, and we found no paper reporting speed above wheel rim speed.

### Wheel-speed note
Our wheels alone give 3.4 m/s at radius 0.086 m (about 39.5 rad/s). The ETH robot's quoted limit is 45 rad/s x 0.14 m = 6.3 m/s; that comes from a larger wheel, not from higher angular speed.

## Applicable ideas for a wheeled-legged robot whose wheels cannot roll sideways
- Use the wheel yaw / toe-out angle for traction in push strokes only if the hardware allows it; otherwise rely on the forward-only stroke we already have (2603.18408).
- A phase-clock input (push/glide/transition) works in learned skateboarding (2602.09370); the same could structure the hop-trot.
- Cassie's 100 m paper shows speed-dependent gait parameter maps can be optimised from rollouts (2508.03070).
- Check power supply droop (Spot) and hip-roll-like saturation (Cassie) before tuning rewards.

## Not found / not opened
- No paper where driven wheels plus leg strokes exceed wheel rim speed (searched: "wheeled legged bounding / gallop", "roller skating quadruped RL", "hybrid wheel stepping at high speed", "wheel-legged quadruped record speed", "leg swing plus wheel rotation higher than wheels alone"). Only PAW bounding (2010) is close, and we read only its abstract.
- Chen ICRA 2024 and the 2023 TIE passive-wheel quadruped: no speeds read.
- Swiss-Mile, Unitree B2-W, Tencent Ollie, RoboForce speeds: no source found.
- Nature MI 2022 5 m/s paper: paywalled, only secondary mentions.
- Froude numbers per paper: none printed in the pages we read; we did not compute any.
- Bjelonic IROS 2018 skating: abstract-level only via search; the 80% CoT figure is from search snippets.
- Full text of Bellegarda 2021 (reward weights, curriculum, actuator model).

## Sources (accessed 2026-11-25)
- https://arxiv.org/html/2508.03070v1 (2025)
- https://spectrum.ieee.org/ai-institute (2025-02-21)
- https://arxiv.org/html/2509.19573v1 (2025)
- https://arxiv.org/abs/2103.06484 (2021/2022)
- https://arxiv.org/html/2306.07419v2 (2023/2024)
- https://arxiv.org/abs/2111.01674 (2021)
- https://arxiv.org/html/2603.18408v1 (2026)
- https://arxiv.org/html/2601.04948v1 (2026)
- https://arxiv.org/html/2602.09370v1 (2026)
- https://arxiv.org/html/2604.23761v1 (2026)
- https://arxiv.org/html/2507.22345v2 (2025)
- https://arxiv.org/html/2601.10723 (2026)
- Keep Rollin' PDF (arXiv 1809.03557v2, 2019), opened via https://arxiv.org/pdf/1809.03557
- https://api.crossref.org/works/10.1177%2F0278364909336807 (Smith IJRR 2010 abstract)
- https://techxplore.com/news/2024-06-autonomously-wheeled-legged-robot.html (2024-06-05)
- https://arxiv.org/abs/2401.16889 (Li et al., IJRR 2024, Cassie dual-history; abstract only; mentions a 400 m dash; no speeds read)
