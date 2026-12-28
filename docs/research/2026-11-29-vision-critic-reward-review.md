<!-- Literature review (2026-11-29): can a vision model in the critic or in the reward make our blind policy better? Answers from the problem statement, the end-term guidelines, our own code and 30 papers; ends with what to do instead. -->
---
type: research
subtype: literature-review
title: "Vision models in the critic or the reward: allowed by the rules, not a route to a better policy"
date: 2026-11-29
status: completed
confidence: 0.75
sources_count: 30
tags: [critic, reward, vision-language-models, privileged-information, asymmetric-actor-critic]
related:
  - ../paper_review_20261118.md
  - 2026-11-25-speed-stability-guide.md
created_by: /research
---

# Vision models in the critic or the reward: what the rules and the papers say

**The question.** Can we use a vision model in the critic, or to build the reward, so that the trained policy gets better?

**How this was made.**
- Read: the problem statement (`xTerra Robotics.pdf`), the End-Term Submission Guidelines PDF (kept next to the repo, not in it), `CLAUDE.md`, and the critic and sensor code.
- A paper search on 2026-11-29: 22 web searches, 24 papers opened, 6 more read as abstracts only. Section 9 lists the searches.
- This is a narrative review: the sources were chosen by the reviewer, not by a fixed screening plan.

**How to read the evidence tags.**
- **[code]** = read in this repo. **[measured]** = our own number, from `CLAUDE.md`.
- **[quoted]** = a sentence read word for word in the paper.
- **[summary]** = from a tool's summary of a part of the paper that was not read word for word. Unconfirmed.
- **[abstract]** = abstract or search result only; the full text was not opened.
- **[estimate]** = our arithmetic or reasoning. Not tested.

---

## 1. Bottom line

1. **The rules allow it, in training only.** A vision model may sit in the critic or in the reward. Nothing that sees may run on the robot.
2. **Critic: a vision model adds nothing we do not already have.**
   - A camera picture in simulation is drawn from the simulator state. It cannot tell the critic anything the state does not, and it is harder to learn from. The one paper that compared the two found the state critic "significantly better" [1].
   - Papers on blind legged robots give the critic ray-cast terrain heights and forces, not pictures [2][3][8]. Our critic already gets terrain heights, true body speed and wheel contact forces.
   - Our critic already explains about 97% of the return (item 38 of `CLAUDE.md`), so little is left for any new critic input to explain.
3. **Reward: no opened paper supports a picture-based reward for what we need.**
   - Every vision-reward paper teaches a *look*: a pose, a walking style, a gait pattern. None measures top speed, cost of transport, push recovery or self-collision. None uses a wheeled-legged robot.
   - The vision model would judge a blurred view of numbers the simulator gives us exactly.
   - The authors of the one LLM-feedback paper on quadruped running chose numbers over video on purpose [29].
4. **Recommendation: do not spend a training run on a vision model.** Keep the plan in §11 of `CLAUDE.md`. If one run is to be spent on this idea's spirit, give the critic the push force and the payload values (section 7). Expect a small gain at best.

---

## 2. What the rules allow

| Text | Where | What it means for us |
|---|---|---|
| "Privileged information may be used during training only, for example in an asymmetric actor-critic setup, provided the deployed policy uses only joint states and IMU data." | Guidelines, 4, Allowed | A critic or reward may use anything in training. |
| "Pretrained models and public codebases are allowed when their licences permit this use and the sources and licences are declared." | Guidelines, 4, Allowed | A pretrained vision model is allowed if it is declared with its licence in the report. |
| "Perceptive input at deployment is prohibited, including LiDAR, cameras, height maps and terrain estimators fed by external sensors." | Guidelines, 4, Not Allowed | The actor stays blind. |
| "The xTerra team may re-run training or evaluation from the repository to verify results." | Guidelines, 1.2 | A reward that calls an online model cannot be re-run to the same result. **[estimate]**: this is a risk for any hosted vision-language model; a local, pinned model avoids it. |
| "The onboard compute will be equivalent to a Raspberry Pi." | Problem statement, Onboard Compute | No vision model at run time, even without the sensing rule. |

---

## 3. What our training has today

- **Actor:** 360 values, joint states and IMU only. **[code]**
- **Critic (414 values)**, `config/dhav1w/env_cfgs.py` (the `critic` group) and `phase1_env_cfg.py` (lines 385-409). **[code]** It gets:
  - the smoothed command, body turn rate, gravity direction, joint positions and speeds, the last action;
  - **the true body velocity;**
  - **a ray-cast terrain height scan around the body** (`terrain_scan`);
  - **the terrain height under each wheel, with 4 past samples** (`foot_terrain_history`);
  - wheel air time, wheel contact flags and **wheel contact forces**.
- **The critic does not get** the push force, the payload mass or its position, the ground grip, the motor strength or the command delay. No critic term supplies them. **[code]**
- **Rewards:** every term is computed from simulator numbers. **[code]**
- **Critic fit:** explained variance about 0.97 in the one pair of runs where it is written down (item 38). **[measured]**
- **Rendering:** mjlab 1.5.3 ships a camera sensor for colour, depth and segmentation (`mjlab/sensor/camera_sensor.py`). **[code]** Its speed on our scene was not measured.

So the common form of "seeing" in a critic, terrain heights from ray casts, is already in ours.

---

## 4. Vision in the critic: what the papers say

**4.1 State beats pictures when both are available.**
- Pinto et al. [1] train a robot arm whose actor sees pictures. They give the critic the simulator state instead: "the critic is trained on full states while the actor (or policy) gets rendered images as input". **[quoted]**
- They test a critic that also sees pictures. Result: "the asymmetric version of HER performs significantly better than the symmetric version". **[quoted]** Reason given: "Since the critic works on full state, it learns the state-action value function much faster". **[quoted]**
- This is the opposite direction to our question: the field moved pictures *out of* the critic.

**4.2 What blind-locomotion papers give the critic.**

| Paper | Deployed policy | Critic gets | Tag |
|---|---|---|---|
| DreamWaQ [2] | proprioception only | "the height map scan of the robot's surroundings", "the disturbance force applied randomly on the robot's body", true velocity | quoted |
| Hybrid Internal Model [3] | proprioception only | "current external force" and "surrounding ground height" | quoted |
| Light-Loco-Parkour [8] | one depth camera | "oracle information such as under-foot height scans" | quoted |
| SLR [9] | proprioception only | nothing extra: "shares the same input as the policy" | quoted |

- None gives the critic a camera picture or a vision model.
- Two give the critic the **push force** [2][3]. Ours does not have it.

**4.3 The one paper with a camera as a training-only sensor.**
- Scaffolder [4] has a "Blind Locomotion" task: target sensors "Proprio", privileged sensors "Cam". **[quoted]** The robot is a Half Cheetah that must jump random hurdles. **[summary]**
- It is a model-based method. It reports that a plain privileged critic "is much more sample-inefficient". **[quoted]** Its ablation credits the world model, not the critic, on this task. **[summary]**
- There the camera is the only way training can see the hurdles. Our critic gets the terrain heights directly, so the camera would add nothing. **[estimate]**

**4.4 Theory.**
- A privileged critic "eliminates error terms arising from aliasing in the agent state" [5]. **[quoted, abstract]** This supports a privileged critic, which we have. It says nothing about pictures.
- A critic that sees only the state has "fundamental issues which undermine the validity of a common variant" [6]. **[quoted, abstract]** The fix in that paper is a critic that sees the state and the history. Our critic sees the state without the actor's 6-frame history. Whether that matters for us is untested.

**4.5 A different use of privileged terrain.**
- SleepWalking [7] does not route the "privileged terrain height scan" into the critic. It makes the network predict it as a training-only target. **[quoted]** It reports "a 15.0% higher peak mean terrain level than DWAQ". **[quoted]**
- It uses a recurrent network. Ours must stay a plain 360-input MLP, so this fits only as a training-only head dropped at export (§8, use 5 of `CLAUDE.md`).

**[MATERIAL GAP]** No opened paper tests each critic input on its own. We cannot cite a number for what the push force or the height scan in the critic is worth.

---

## 5. Vision in the reward: three kinds

### 5.1 A reward computed from pictures at every step

| Paper | What gives the reward | What was learned | Robot and world | Tag |
|---|---|---|---|---|
| VLM-RM [10] | CLIP: picture against a sentence | 5 of 8 static poses (kneel, lotus, stand, arms up, splits). Failed: one leg, arms crossed, hands on hips | MuJoCo humanoid, simulation | quoted |
| TADPoLe [11] | a text-to-video diffusion model | "a person walking", "a dog walking" | DeepMind Control humanoid and dog, simulation | quoted |
| NIL [12] | match to a *generated* video, plus body-outline overlap, plus five numeric penalties | walking | Unitree H1, G1, A1 and Talos, in simulation; hardware not stated | quoted |
| RoboCLIP [13] | video against one demonstration or sentence | arm tasks | Metaworld, Franka Kitchen | abstract |
| AnySkill [14] | CLIP, on top of a motion-capture-trained controller | open-vocabulary humanoid skills | simulation | abstract |

What these papers report about their own limits:
- **Poses, not motion.** No task in VLM-RM is walking or running. **[quoted]**
- **Only the largest model worked.** "we can only learn the humanoid tasks in Figure 1 with the largest publicly available CLIP model". **[quoted]** Smaller models scored 0%. **[summary]**
- **The scene had to be repainted.** "the texture change is critical". **[quoted]**
- **Heavy compute.** "we perform rendering and CLIP inference distributed over 4 NVIDIA RTX A6000 GPUs". **[quoted]**
- **Walking learned this way is far from a numeric reward.** Video-TADPoLe scores 145.6 against 275.1 for the ground-truth reward on humanoid walking, and 60.2 against 280.1 on dog walking. **[summary]** The authors note the agent may "remain stationary" because the model looks at the noun. **[summary]**
- **The reference video decides the gait.** In NIL one generated video "leads to an unbalanced gait with asymmetric leg movements". **[quoted]** NIL still needs numeric penalties on torque, action change, joint speed, foot contact and tilt. **[quoted]**

What other papers report about picture rewards in general:
- Raw scores from a vision-language model "can be noisy and inconsistent" [15]. **[quoted]** That paper's 7 tasks are cart-pole and arm tasks; none is a legged robot. **[quoted]**
- False rewards for the wrong behaviour are the main failure [16]; such rewards can trap the agent [17]; learned rewards are "notorious for noise" [18]. **[abstract]**
- Rewording the instruction changes the reward: "paraphrase-induced instability is widespread and severe" [19]. **[quoted, abstract]**
- In a 2026 test of open and closed models, "no model excels across tasks" [20]. **[quoted, abstract]** The 2026 reward models we found target arm tasks [20][21]. **[abstract]**
- "existing VLMs perform poorly in understanding fine-grained motions" [22]. **[quoted, abstract]**
- A vision-language model can also act as a value estimate of task progress [23], shown on arm tasks. **[abstract]**

**[MATERIAL GAP]** No opened paper uses a picture reward on a wheeled-legged robot, on hardware at speed, or measures top speed, cost of transport, push recovery or self-collision.

### 5.2 A model that writes reward code between runs

| Paper | What the model sees | Result | Tag |
|---|---|---|---|
| Eureka [24] | reward code, in a search loop | beats human rewards "on 83% of the tasks" of 29 | quoted, abstract |
| DrEureka [25] | environment code and training numbers; no pictures [summary] | Unitree Go1 asked for 2 m/s: 1.83 ± 0.07 m/s against 1.32 ± 0.44 for the human-designed reward | quoted |
| SDS [26] | one video of an animal, then training footage | 4 gaits on a Go1; gait pattern matched; speed tracking not measured | quoted |
| MA-ROESL [27] | one video, then rollouts | the same 4 gaits on a Go2; 14.49 h → 4.54 h per skill | quoted |
| Video2Reward [28] | video turned into keypoints | "over 37.6%" better human-normalized score | quoted, abstract |

- Even in SDS the reward runs on numbers: "Sub-rewards are computed over environment variables such as Boolean foot contacts". **[quoted]** The model only writes the formula.
- SDS needed 55 rounds per skill on an RTX 4090. **[quoted]** Its fastest gait was its worst: "tracking errors caused by motion blur". **[quoted]**
- DrEureka warns that "a higher simulation score can often be achieved by over-exerting the robot motors". **[quoted]** The plain Eureka reward scored 0.00 m/s on the real robot. **[quoted]** Our fast gaits already run the knee at its speed limit, so this warning applies to us.
- DrEureka's baseline was a 1.32 m/s reward on a robot asked for 2 m/s. Ours is a reward set tuned over 45 logged experiments and running 4.8-6.0 m/s with 10 kg. **[measured]** A gain over a simple baseline does not carry over. **[estimate]**
- We already run this loop by hand: read the scorecard, change one reward term, train a 150-iteration twin. **[estimate]**

### 5.3 A model that ranks pairs of rollouts

- LAPP [29] trains a reward predictor from an LLM's choice between two rollouts, on a Unitree Go2 in simulation and on hardware.
- It is not a vision method, by choice: "we feed LLMs structured numerical state-action logs" (velocity, orientation, foot contacts), because video understanding "lacks fine-grained video understanding with high costs and slow responses". **[quoted]**
- Reported: faster learning on flat ground, stairs and obstacles, and a backflip that the other methods missed. **[summary]** Speed tracking numbers are not reported. **[summary]**
- This is the closest paper to our task, and its authors turned vision down.

---

## 6. Why it does not fit our limits

1. **Our limits are physical and already measured.** Speed is rim speed plus leg sweep, set by the motor curve, the stroke, the cadence and the ground time (item 42). **[measured]** A reward that judges looks cannot move these. The term that did move speed was numeric and aimed: the wheel charge from 39 to 43 rad/s gave 5.63 → 5.87 m/s (item 27). **[measured]**
2. **Our failures are too small to see.** Self-collisions happen at gaps of 2-8 cm (item 39), with torque and joint-limit use that no picture shows. The simulator gives all of these exactly. **[measured]**
3. **There is no video of the gait we want.** "No published wheeled-legged robot exceeds its rim speed. Our sweep gait has no template" (§8 of `CLAUDE.md`). Video-matching rewards [12][26][27][28] need that video. **[estimate]**
4. **Cost.** One iteration is 48 steps of 1024 robots: 49,152 pictures (196,608 at 4096 robots). An iteration takes about 5 s on the laptop now (item 34). To add no more than that again, the renderer and the vision model together must handle about 10,000 pictures per second on an 8 GB GPU the simulator already fills. **[estimate]** VLM-RM used four 48 GB GPUs for this part [10].
5. **Reproducibility.** A hosted model in the reward cannot be re-run by the organizers to the same result. **[estimate]**

---

## 7. What to do

**Do not train with a vision model in the critic or the reward.** Evidence for a gain: none found. Cost: high.

**If one run is to be spent on a better critic, this is the paper-backed form** (untested here):
- **What:** add the push force (3 values) and the payload mass and position (4 values) to the critic [2][3].
- **How:** two new observation terms; a 150-iteration twin of the current recipe with `--critic_warmup`. On a warm start the new first-layer columns start at zero, so the loaded critic gives the same values at iteration 0.
- **Judge on:** survived pushes and realistic falls against the control twin.
- **Expected gain:** small. The critic already explains 97% of the return, no paper isolates this input, and SLR [9] beat a privileged-critic method with no privileged critic at all.
- **Check first:** the critic would no longer be 414 values. Whether the organizers' loader reads the critic from `final.pt` is unverified. Confirm it before any such checkpoint could be submitted.

**Not now:** a training-only terrain head on the actor [7]; a critic that also sees the actor's history [6]. Both are untested ideas with a code cost.

---

## 8. Where the sources disagree

- **Is a privileged critic needed at all?** DreamWaQ [2] and HIM [3] use one. SLR [9] uses none and reports "a higher terrain level than HIM". **[quoted]** So more critic inputs are not a sure gain.
- **Do picture rewards work for walking?** TADPoLe [11] and NIL [12] say yes for a walking style in simulation. LAPP [29] and the noise papers [15][16][19][22] say pictures are too coarse and too noisy for fine motion. The two sides measure different things: style against performance. We need performance.
- **Do model-written rewards beat human ones?** Eureka [24] and DrEureka [25] say yes, against simple human baselines. Neither tests against a reward tuned over a month for one robot.

---

## 9. Limits of this review

- One reviewer, one day, a narrative review. Papers were not screened by a fixed rule, so a relevant paper may be missing.
- Long papers were read in part. Claims tagged **[summary]** or **[abstract]** were not read word for word and may be wrong. The TADPoLe scores, the LAPP results and the Scaffolder ablation are in this group.
- "No paper does X" means: not found in the 22 searches below and the 30 sources read. It is not proof that none exists.
- Nothing here was tested on our robot. The camera sensor's speed was not measured.
- Explained variance 0.97 comes from one pair of runs.
- Venues marked in section 10 come from search results where the paper's own page did not show one.

**Searches run (2026-11-29, web search):** vision-language reward for quadruped gait; VLM-RM; RL-VLM-F; DrEureka; LAPP; SDS; asymmetric critic with height scan (DreamWaQ); theory of asymmetric actor-critic; Pinto asymmetric actor critic; Scaffolder; FuRL; reward model noise; TADPoLe; NIL; Generative Value Learning; Eureka; VLM reward or critic for legged robots 2026; RoboCLIP; AnySkill; LAMP; unbiased asymmetric RL; VLM fine-grained motion benchmark.

**AI disclosure.** This review was searched, read and written with an AI research assistant. Quotes were taken from the pages opened; they were not checked by a second person.

---

## 10. Sources

Critic:
1. Pinto, Andrychowicz, Welinder, Zaremba, Abbeel. *Asymmetric Actor Critic for Image-Based Robot Learning.* RSS 2018. https://arxiv.org/abs/1710.06542
2. Nahrendra, Yu, Myung. *DreamWaQ: Learning Robust Quadrupedal Locomotion With Implicit Terrain Imagination via Deep Reinforcement Learning.* ICRA 2023. https://arxiv.org/abs/2301.10602
3. Long, Wang, Li, Gao, Cao, Pang. *Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot Response.* ICLR 2024. https://arxiv.org/abs/2312.11460
4. Hu, Springer, Rybkin, Jayaraman. *Privileged Sensing Scaffolds Reinforcement Learning.* ICLR 2024. https://arxiv.org/abs/2405.14853
5. Lambrechts, Ernst, Mahajan. *A Theoretical Justification for Asymmetric Actor-Critic Algorithms.* ICML 2025. https://arxiv.org/abs/2501.19116
6. Baisero, Amato. *Unbiased Asymmetric Reinforcement Learning under Partial Observability.* AAMAS 2022. https://arxiv.org/abs/2105.11674
7. Pan et al. *SleepWalking: Privileged Representation Shaping for End-to-End Blind Locomotion in Legged Robots.* arXiv, 2026. https://arxiv.org/abs/2608.30883
8. Chen et al. *Light-Loco-Parkour: Versatile Perceptive Whole-Body Locomotion via Multi-Skill Distillation.* arXiv, 2026. https://arxiv.org/abs/2608.02653
9. Chen et al. *SLR: Learning Quadruped Locomotion without Privileged Information.* CoRL 2024. https://arxiv.org/abs/2406.04835

Reward from pictures:
10. Rocamonde, Montesinos, Nava, Perez, Lindner. *Vision-Language Models are Zero-Shot Reward Models for Reinforcement Learning.* ICLR 2024. https://arxiv.org/abs/2310.12921
11. Luo, He, Zeng, Sun. *Text-Aware Diffusion for Policy Learning.* NeurIPS 2024. https://arxiv.org/abs/2407.01903
12. Albaba, Li, Diomataris, Taheri, Krause, Black. *NIL: No-data Imitation Learning by Leveraging Pre-trained Video Diffusion Models.* CVPR 2026. https://arxiv.org/abs/2503.10626
13. Sontakke et al. *RoboCLIP: One Demonstration is Enough to Learn Robot Policies.* NeurIPS 2023. https://arxiv.org/abs/2310.07899
14. Cui, Liu, Liu, Yang, Zhu, Huang. *AnySkill: Learning Open-Vocabulary Physical Skill for Interactive Agents.* CVPR 2024. https://arxiv.org/abs/2403.12835

Noise and limits of picture rewards:
15. Wang, Sun, Zhang, Xian, Bıyık, Held, Erickson. *RL-VLM-F: Reinforcement Learning from Vision Language Foundation Model Feedback.* ICML 2024. https://arxiv.org/abs/2402.03681
16. Huang et al. *The Dark Side of Rich Rewards: Understanding and Mitigating Noise in VLM Rewards.* arXiv, 2024. https://arxiv.org/abs/2409.15922
17. Fu, Zhang, Wu, Xu, Boulet. *FuRL: Visual-Language Models as Fuzzy Rewards for Reinforcement Learning.* ICML 2024. https://arxiv.org/abs/2406.00645
18. Adeniji et al. *Language Reward Modulation for Pretraining Reinforcement Learning.* arXiv, 2023. https://arxiv.org/abs/2308.12270
19. Jeung et al. *Same Trajectory, Contradictory Rewards (ROBORMBENCH): Paraphrase Fragility in Vision Language Reward Models.* arXiv, 2026. https://arxiv.org/abs/2609.05401
20. Lee, Wagenmaker, Pertsch, Liang, Levine, Finn. *RoboReward: General-Purpose Vision-Language Reward Models for Robotics.* arXiv, 2026. https://arxiv.org/abs/2601.00675
21. Wu et al. *Large Reward Models: Generalizable Online Robot Reward Generation with Vision-Language Models.* arXiv, 2026. https://arxiv.org/abs/2603.16065
22. Hong et al. *MotionBench: Benchmarking and Improving Fine-grained Video Motion Understanding for Vision Language Models.* CVPR 2025. https://arxiv.org/abs/2501.02955
23. Ma et al. *Vision Language Models are In-Context Value Learners.* ICLR 2025. https://arxiv.org/abs/2411.04549

Reward code written by a model:
24. Ma et al. *Eureka: Human-Level Reward Design via Coding Large Language Models.* ICLR 2024. https://arxiv.org/abs/2310.12931
25. Ma, Liang, Wang, Wang, Zhu, Fan, Bastani, Jayaraman. *DrEureka: Language Model Guided Sim-To-Real Transfer.* RSS 2024. https://arxiv.org/abs/2406.01967
26. Stamatopoulou, Li, Kanoulas. *SDS – See it, Do it, Sorted: Quadruped Skill Synthesis from Single Video Demonstration.* CoRL 2025. https://arxiv.org/abs/2410.11571
27. Wang, Zhang, Chen, Shen, Zhang. *MA-ROESL: Motion-aware Rapid Reward Optimization for Efficient Robot Skill Learning from Single Videos.* arXiv, 2025. https://arxiv.org/abs/2505.08367
28. Zeng et al. *Video2Reward: Generating Reward Function from Videos for Legged Robot Behavior Learning.* ECAI 2024. https://arxiv.org/abs/2412.05515

Ranking rollouts:
29. Jian, Wei, Liu, Moore, Zavlanos, Chen. *LAPP: Large Language Model Feedback for Preference-Driven Reinforcement Learning.* RSS 2025. https://arxiv.org/abs/2504.15472

Vision at run time (not allowed for us; listed so it is not mistaken for a training method):
30. Nahrendra, Lee, Lee, Myung. *LocoVLM: Grounding Vision and Language for Adapting Versatile Legged Locomotion Policies.* arXiv, 2026. https://arxiv.org/abs/2602.10399
