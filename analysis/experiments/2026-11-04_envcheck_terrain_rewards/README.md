<!-- Experiment record (retrospective, written 2026-11-10 from logs and docs): 2026-11-04_envcheck_terrain_rewards. -->
# Experiment: envcheck_terrain_rewards

**Retrospective record.** This run happened before `scripts/experiment.py` existed. It was reconstructed on 2026-11-10 from the TensorBoard logs, `progress.md` and `docs/`. The "testing" and "judge" sections give the intent at the time as far as the docs record it.

## Goal
Short checks of the terrain and reward changes made before the skating attempt.

## What we are testing and why
Before spending hours on skating, check that the changed terrain mix and the new skating-related rewards train cleanly from final.pt's level.

## How we judge it
100 iterations each without NaN or a collapse. Survival stays high, and the terrain curriculum moves.

## What changed
Terrain changes and the skating reward terms (`skate_push`, `skate_gait`, `wheel_air_dwell`, ...). `envcheck_dbg` was a 1-iteration debug launch.

## Setup
`envcheck_dbg` 1 iteration; `envcheck_terrain` 100 iterations from scratch (cap 0.5); `envcheck_rewards` 100 iterations at a 3.2 m/s cap.

## Results
- **terrain:** cap 0.5 → 0.8, survival 0.98, terrain level 0 → 2.1.
- **rewards:** at a 3.2 cap, survival 0.82 → 0.90, falls 0.22 → 0.32 per iteration.

**dbg** (`logs/him_rsl_rl/mjlab/phase1/phase1/2026-11-04_00-51-30_envcheck_dbg`), mean of the 50 iterations up to each point:

| iteration | speed_cap | cap_survival | terrain_level | reward | episode_steps | value_loss | falls | trunk_hits | timeouts |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.5 | 0.0 | 0.0 | -0.6203 | 6.0 | 0.809 | 0.0 | 0.0 | 1.0 |
**terrain** (`logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-04_00-52-12_envcheck_terrain`), mean of the 50 iterations up to each point:

| iteration | speed_cap | cap_survival | terrain_level | reward | episode_steps | value_loss | falls | trunk_hits | timeouts |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.5 | 0.0 | 0.0 | -0.2608 | 12.1471 | 0.4723 | 0.0 | 0.0 | 1.8333 |
| 50 | 0.5442 | 0.4325 | 0.5358 | -19.451 | 500.2114 | 0.0836 | 0.0361 | 0.0 | 2.4005 |
| 99 | 0.711 | 0.9829 | 1.7036 | -8.2783 | 691.3602 | 0.0557 | 0.0428 | 0.001 | 2.4371 |
**rewards** (`logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-04_01-08-01_envcheck_rewards`), mean of the 50 iterations up to each point:

| iteration | speed_cap | cap_survival | terrain_level | reward | episode_steps | value_loss | falls | trunk_hits | timeouts |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 3.2 | 0.0 | 0.0 | -0.1917 | 14.1132 | 0.3366 | 0.0 | 0.0 | 2.4286 |
| 50 | 3.2 | 0.4429 | 0.1367 | -6.0535 | 465.2558 | 0.1777 | 0.3886 | 0.0018 | 2.27 |
| 99 | 3.2 | 0.8802 | 0.717 | 3.0052 | 656.9958 | 0.1961 | 0.2337 | 0.0 | 2.2668 |

## Evidence
- TensorBoard logs only (linked as `run*`).
## Conclusions
### What happened
Both checks ran cleanly.

### What it means
The setup was stable enough to try a long skating run.

### Next step
`2026-11-04_skate_ablation`.
