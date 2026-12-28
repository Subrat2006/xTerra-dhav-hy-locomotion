# Makes the training-curve figures and runs_summary.csv in logs/ from TensorBoard event files.
# It was run once on the full local logs folder (every run, about 13 GB); only the runs behind
# final.pt ship with their raw logs (logs/main_lineage/), the rest are summarized by these figures.
#
#   python logs/make_log_figures.py --logs <folder with run folders> --experiments analysis/experiments \
#       --extra-events <event files...> --out logs
import argparse
import csv
import glob
import os
import re
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# The runs behind final.pt, in training order: (stage label, run folders; resumed runs have several).
LINEAGE = [
    ("1 from scratch", ["2026-11-03_01-44-08_hs_scratch_20261103_014403", "2026-11-03_18-02-02_hs_scratch_20261103_180157",
                        "2026-11-03_18-26-32_hs_scratch_20261103_182628"]),
    ("2 field_v1", ["2026-11-06_14-31-34_field_v1_20261106_142108"]),
    # sprint_v2: cloud run 0-1200, then its resume 1200-1998 (the 17-07-23 folder is a laptop copy, not in the chain)
    ("3 sprint_v2", ["2026-11-11_14-51-24_sprint_v2_20261111_012006", "2026-11-11_19-01-25_sprint_v2_20261111_012006"]),
    ("4 polish_dr", ["2026-11-15_17-30-03_polish_dr_check_20261113_212134"]),
    ("5 agile_v1", ["2026-11-23_10-40-58_agile_v1_20261123_023751"]),
    ("6 ts_16", ["2026-12-02_20-13-24_ts_16_split6_side1_20261203_012623"]),
    ("7 ft_27 (mid teacher)", ["2026-12-03_15-15-03_ft_27_slow_wheel_ts16_20261203_151022"]),
    ("8 ft_29", ["2026-12-03_17-14-19_ft_29_slow_wheel_pull1_20261203_171001"]),
    ("9 ft_31", ["2026-12-03_20-44-39_ft_31_three_teachers_20261203_202851"]),
    ("10 ft_32 = final.pt", ["2026-12-04_18-18-24_ft_32_three_teachers_more_20261203_220120"]),
]
LINEAGE_FOLDERS = {f for _, fs in LINEAGE for f in fs}

TAGS = {  # first tag present wins
    "reward": ["Train/mean_reward"],
    "episode_s": ["Train/mean_episode_length"],
    "speed_cap": ["Curriculum/speed_levels/speed_cap_x", "Curriculum/speed_levels"],
    "std": ["Policy/mean_std", "Policy/mean_noise_std", "Train/mean_noise_std"],
}
PANELS = [("reward", "mean reward"), ("episode_s", "mean episode length (s)"),
          ("speed_cap", "forward speed cap (m/s)"), ("std", "action noise std")]
STEPS_PER_S = 50.0  # rsl_rl logs episode length in policy steps; the policy runs at 50 Hz

# Reference categorical palette, fixed order (never cycled; families are split into pages of 8).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"

FAMILIES = [  # (family, regex on the run label); first match wins
    ("nov28-dec02_cat_and_critic", r"^(CaT|critic)"),
    ("nov01-05_scratch_and_ablations", r"^(hs_|envcheck|check$|shtest|field_integration|field_warm|football|field_speed)"),
    ("nov05-10_field_and_cap", r"^(field|capc)"),
    ("nov11-20_sprint_polish_stride_np3o", r"^(sprint|polish|stride|np3o|noise|newppo)"),
    ("nov22-29_agile_omnidirectional", r"^(agile|terrain_border|crouch|speed_steps)"),
    ("dec01-02_teacher_student", r"^ts_"),
    ("nov29-dec02_fine_tunes_ft0-21", r"^ft_([0-9]|1[0-9]|2[01])_"),
    ("dec03-05_fine_tunes_ft22-33", r"^ft_"),
]


def label_of(folder):
    s = re.sub(r"^\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d_", "", folder)
    return re.sub(r"_\d{8}_\d{4,6}$", "", s)


def read_events(path):
    ea = EventAccumulator(path, size_guidance={"scalars": 0})
    ea.Reload()
    have = set(ea.Tags()["scalars"])
    out = {}
    for key, cands in TAGS.items():
        tag = next((t for t in cands if t in have), None)
        if tag:
            ev = ea.Scalars(tag)
            out[key] = (np.array([e.step for e in ev]), np.array([e.value for e in ev], dtype=float))
    if "speed_cap" in out:  # logged as float32 means: 4.2 comes back as 4.1999998
        out["speed_cap"] = (out["speed_cap"][0], np.round(out["speed_cap"][1], 3))
    if "episode_s" in out:
        out["episode_s"] = (out["episode_s"][0], out["episode_s"][1] / STEPS_PER_S)
    return path, out


def merge(parts):
    """Join the event files of one run (resumes), sorted by iteration, later files winning on overlap."""
    run = {}
    for part in parts:
        for key, (x, y) in part.items():
            if key in run:
                keep = run[key][0] < x.min()
                run[key] = (np.concatenate([run[key][0][keep], x]), np.concatenate([run[key][1][keep], y]))
            else:
                run[key] = (x, y)
    return run


def smooth(y, w=10):
    if len(y) < w:
        return y
    k = np.ones(w)
    return np.convolve(y, k, "same") / np.convolve(np.ones_like(y), k, "same")


def style(ax, title):
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")


def last(run, key, n=20):
    if key not in run or len(run[key][1]) == 0:
        return ""
    return round(float(np.mean(run[key][1][-n:])), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True, help="folder searched recursively for run folders with event files")
    ap.add_argument("--experiments", required=True, help="analysis/experiments, to link each run to its record")
    ap.add_argument("--extra-events", nargs="*", default=[], help="loose event files named <run>__events...")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.logs, "**", "events.out.tfevents*"), recursive=True))
    with Pool(8) as pool:
        loaded = dict(pool.map(read_events, files + a.extra_events))

    # run folder (or loose event file) -> list of parsed event files
    runs = {}
    for f in files:
        runs.setdefault(os.path.basename(os.path.dirname(f)), []).append(loaded[f])
    extra = {}
    for f in a.extra_events:
        name = os.path.basename(f).split("__")[0].rstrip(".")
        m = re.match(r"KitKat(\d+)", name)
        lab = f"CaT_v{m.group(1)}" if m else ("critic_v3_extended_terrain" if name.startswith("CriticV3") else name)
        extra[lab] = loaded[f]

    # run name -> experiment folder, from each record's train.sh and the run links of the older records
    exp_of = {}
    for d in sorted(glob.glob(os.path.join(a.experiments, "*"))):
        t = os.path.join(d, "train.sh")
        if os.path.exists(t):
            m = re.search(r"RUN_NAME=(\S+)", open(t).read())
            if m:
                exp_of[m.group(1)] = os.path.basename(d)
        for link in glob.glob(os.path.join(d, "run*")):
            if os.path.islink(link):
                exp_of[os.path.basename(os.readlink(link))] = os.path.basename(d)

    def exp_for(folder):
        run_name = re.sub(r"^\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d_", "", folder)
        return exp_of.get(folder) or exp_of.get(run_name, "")

    rows, others = [], {}
    for folder, parts in sorted(runs.items()):
        run = merge(parts)
        lab = label_of(folder)
        n = max((len(v[0]) for v in run.values()), default=0)
        fam = "main_lineage" if folder in LINEAGE_FOLDERS else next(
            (fm for fm, rx in FAMILIES if re.search(rx, lab)), "other")
        rows.append([lab, folder, fam, "this code base", n, last(run, "reward"), last(run, "episode_s"),
                     last(run, "speed_cap"), max(run["speed_cap"][1]) if "speed_cap" in run else "",
                     last(run, "std"), exp_for(folder)])
        if fam != "main_lineage" and n >= 20:
            others.setdefault(fam, []).append((lab, run))
    for lab, part in sorted(extra.items()):
        run = merge([part])
        n = max((len(v[0]) for v in run.values()), default=0)
        rows.append([lab, "(event file only)", "nov28-dec02_cat_and_critic", "second code line (CaT, critic)", n,
                     last(run, "reward"), last(run, "episode_s"), last(run, "speed_cap"),
                     max(run["speed_cap"][1]) if "speed_cap" in run else "", last(run, "std"), ""])
        others.setdefault("nov28-dec02_cat_and_critic", []).append((lab, run))

    os.makedirs(os.path.join(a.out, "other_runs"), exist_ok=True)
    with open(os.path.join(a.out, "other_runs", "runs_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["run", "run_folder", "family", "source", "iterations_logged", "final_mean_reward",
                    "final_episode_s", "final_speed_cap", "max_speed_cap", "final_action_std", "experiment_folder"])
        w.writerows(rows)

    # one figure page per family, at most 8 runs per page
    for fam, items in sorted(others.items()):
        pages = [items[i:i + 8] for i in range(0, len(items), 8)]
        for p, page in enumerate(pages, 1):
            fig, axes = plt.subplots(2, 2, figsize=(11, 7))
            for ax, (key, title) in zip(axes.flat, PANELS):
                style(ax, title)
                for c, (lab, run) in zip(COLORS, page):
                    if key in run:
                        y = run[key][1] if key == "speed_cap" else smooth(run[key][1])  # the cap is a step
                        ax.plot(run[key][0], y, color=c, linewidth=1.5, label=lab)
                ax.set_xlabel("iteration", fontsize=8, color=INK2)
            handles, labels = axes.flat[0].get_legend_handles_labels()
            for ax in axes.flat[1:]:  # a run may lack the reward tag
                for h, l in zip(*ax.get_legend_handles_labels()):
                    if l not in labels:
                        handles.append(h)
                        labels.append(l)
            fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False, labelcolor=INK)
            suffix = f" (page {p} of {len(pages)})" if len(pages) > 1 else ""
            fig.suptitle(f"{fam}{suffix}: training curves, 10-iteration rolling mean", fontsize=11, color=INK,
                         x=0.01, ha="left")
            fig.tight_layout(rect=(0, 0.08, 1, 0.96))
            name = f"{fam}_p{p}.png" if len(pages) > 1 else f"{fam}.png"
            fig.savefig(os.path.join(a.out, "other_runs", name), dpi=110)
            plt.close(fig)

    # the lineage behind final.pt, stage after stage on one iteration axis
    fig, all_axes = plt.subplots(5, 1, figsize=(13, 11), sharex=True, gridspec_kw={"height_ratios": [1, 3, 3, 3, 3]})
    strip, axes = all_axes[0], all_axes[1:]  # strip: stage names above the panels
    offset, bounds = 0, []
    for stage, folders in LINEAGE:
        run = merge([p for f in folders for p in runs[f]])
        x0 = min(v[0].min() for v in run.values())
        span = max(v[0].max() for v in run.values()) - x0 + 1
        for ax, (key, title) in zip(axes, [PANELS[2], PANELS[3], PANELS[1], PANELS[0]]):
            if key in run:
                y = run[key][1] if key == "speed_cap" else smooth(run[key][1])
                ax.plot(run[key][0] - x0 + offset, y, color=COLORS[0], linewidth=1.5)
        bounds.append((offset, stage))
        offset += span
    for ax, (key, title) in zip(axes, [PANELS[2], PANELS[3], PANELS[1], PANELS[0]]):
        style(ax, title + (" (each stage has its own reward table)" if key == "reward" else ""))
        for x, _ in bounds[1:]:
            ax.axvline(x, color="#c2c2c2", linewidth=0.8)
    strip.axis("off")
    prev = -1e9
    for x, stage in bounds:
        nudge = 12 if x - prev < 300 else 0  # polish_dr is only 76 iterations long
        strip.annotate(stage, (x, 0.0), xycoords=("data", "axes fraction"), xytext=(nudge, 0),
                       textcoords="offset points", fontsize=8, color=INK, rotation=60, ha="left", va="bottom",
                       rotation_mode="anchor")
        prev = x
    axes[-1].set_xlabel("training iteration, stages joined end to end", fontsize=8, color=INK2)
    fig.suptitle("The ten training stages behind final.pt (10-iteration rolling mean)", fontsize=11, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(a.out, "main_lineage", "lineage_curves.png"), dpi=110)
    plt.close(fig)
    print(f"{len(rows)} runs summarized; figures in {a.out}")


if __name__ == "__main__":
    main()
