"""Measure collision geometry across every row and column of the field preset."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import TerrainGenerator

from validate_field import TRIALS, make_scene
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import (
    configure_training_stage, dhav1w_phase1_highspeed_env_cfg,
)


def ground_samples(model, data, xs, ys, group=None):
    hit = np.empty(1, dtype=np.int32)
    z = np.empty((len(ys), len(xs)))
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            # A ray precisely on a shared triangle seam can hit the hfield base.
            # Sub-mm offsets sample the upper face inside the cell.
            distance = mujoco.mj_ray(model, data, [x + 0.00013, y + 0.00031, 12], [0, 0, -1],
                                     group, True, -1, hit)
            if distance < 0:
                raise ValueError(f"Missing ground at ({x:g}, {y:g})")
            z[i, j] = 12 - distance
    return z


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("field", "rolling", "robust"), default="field")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--out", type=Path, default=Path("analysis/field_audit"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = dhav1w_phase1_highspeed_env_cfg()
    configure_training_stage(cfg, args.stage)
    terrain = cfg.scene.terrain.terrain_generator
    terrain.seed = args.seed
    gen = TerrainGenerator(terrain, device="cpu")
    spec = mujoco.MjSpec()
    gen.compile(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rows = []
    count = len(terrain.sub_terrains)
    cols = min(4, count)
    nrows = (count + cols - 1)//cols
    fig, axes = plt.subplots(nrows, cols, figsize=(3.25*cols, 3.25*nrows),
                             layout="constrained", squeeze=False)
    for ax in axes.flat[count:]:
        ax.set_visible(False)
    step = 0.4
    offsets = np.arange(-terrain.size[0]/2 + step/2, terrain.size[0]/2, step)
    for col, (name, sub) in enumerate(terrain.sub_terrains.items()):
        for row in range(terrain.num_rows):
            x, y, spawn_z = gen.terrain_origins[row, col]
            z = ground_samples(model, data, x + offsets, y + offsets)
            spawn_error = abs(ground_samples(model, data, [x], [y])[0, 0] - spawn_z)
            if args.stage == "field" and spawn_error > 0.005:
                raise ValueError(f"{name} row {row}: spawn height error {spawn_error:.3f} m")
            dy, dx = np.gradient(z, step)
            gentle = np.hypot(dy, dx) < np.tan(np.radians(2))
            rows.append(dict(terrain=name, row=row, spawn_weight=sub.proportion,
                             sampled_area_below_2deg_pct=100*float(gentle.mean()),
                             relief_cm=100*float(np.ptp(z)), spawn_error_mm=1000*spawn_error))
            if row == terrain.num_rows // 2:
                ax = axes.flat[col]
                img = ax.imshow(100*z, origin="lower", extent=(-12, 12, -12, 12),
                                cmap="terrain", vmin=min(0, 100*z.min()), vmax=max(1, 100*z.max()))
                ax.plot(0, 0, marker="+", color="black")
                ax.set_title(name.replace("_", " "))
                ax.set_xticks([-10, 0, 10])
                ax.set_yticks([-10, 0, 10])
                fig.colorbar(img, ax=ax, shrink=0.72, label="cm")
        spans = [r["relief_cm"] for r in rows if r["terrain"] == name]
        print(f"{name:17} {min(spans):6.1f} – {max(spans):6.1f} cm", flush=True)
    fig.suptitle(f"Training collision heights · row {terrain.num_rows//2} · seed {args.seed}\n"
                 "Each map is 24 m square. Crosses mark spawns. Colour scales are per terrain.")
    fig.savefig(args.out/"training.png", dpi=150)
    plt.close(fig)
    with (args.out/"tiles.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if args.stage != "field":
        return
    # Validation geoms are on the world body, robot geoms have other groups.
    group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    fig, ax = plt.subplots(figsize=(12, 3.2), layout="constrained")
    for trial in TRIALS:
        model, surface = make_scene(trial, 7301)
        model.geom_group[model.geom_bodyid != 0] = 5  # exclude the robot and load from rays
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        xs = np.linspace(0, trial.distance, int(trial.distance*20)+1)
        z = ground_samples(model, data, xs, [-3, 0, 3], group)
        print(f"{trial.name}: three-lane relief {np.ptp(z)*100:.1f} cm, grip {surface['grip']:.3f}")
        if trial.name == "grass_dash":
            for track, y in zip(z, [-3, 0, 3]):
                ax.plot(xs, 100*track, lw=1.4, label=f"y = {y} m")
    ax.set(xlabel="Distance from start (m)", ylabel="Ground height (cm)",
           title="100 m football-grass course · MuJoCo collision surface · validation seed 7301")
    ax.grid(alpha=0.2)
    ax.legend(ncol=3)
    fig.savefig(args.out/"grass_dash.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
