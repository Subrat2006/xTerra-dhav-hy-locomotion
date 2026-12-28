# Create, record and analyse one training experiment in its own folder under analysis/experiments/.
"""One folder per experiment, so every result says what was tried and why.

    # 1. Record the experiment before training (writes README, code snapshot, train.sh):
    .venv/bin/python scripts/experiment.py new field_v1 \\
        --goal "Field preset from final.pt: 10 kg dashes on turf" \\
        --changes "field stage; impratio 100; mirror augmentation; dash lane 35%"

    # 2. Train (you run it; it is long):
    bash analysis/experiments/<date>_field_v1/train.sh

    # 3. Analyse checkpoints into the same folder (CPU; safe while training runs):
    .venv/bin/python scripts/experiment.py analyze analysis/experiments/<date>_field_v1

Folder contents:

* ``README.md``: goal, changes, exact command, run folder, results table, and a
  conclusions section to fill in by hand.
* ``experiment.json``: the same facts, machine-readable.
* ``code_state.diff`` / ``code_state.txt``: uncommitted diff and file list at
  creation, so the code behind a result can be recovered.
* ``train.sh``: the launch command.
* ``scorecard.csv``: ``scorecard_dhav1w.py`` rows (10 kg payload unless ``--payloads``).
* ``field/<checkpoint>.csv``: ``validate_field.py`` trials per checkpoint.
* ``training_curves.csv``: TensorBoard scalars at each analysed iteration.
* ``summary.md``: the tables, also copied into the README.
* ``run``: link to the training run folder (checkpoints, params/, TensorBoard).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXP_ROOT = REPO / "analysis" / "experiments"
PY = str(REPO / ".venv" / "bin" / "python")
TASKS = {
    "field": ("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Field", []),
    "robust": ("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1", ["--training_stage", "robust"]),
    "rolling": ("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1", ["--training_stage", "rolling"]),
    "sprint": ("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1", ["--training_stage", "sprint"]),
    "stride": ("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1", ["--training_stage", "stride"]),
    "sprint_dr": ("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1", ["--training_stage", "sprint_dr"]),
    "polish": ("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1", ["--training_stage", "polish"]),
    "polish_dr": ("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1", ["--training_stage", "polish_dr"]),
    "agile": ("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1", ["--training_stage", "agile"]),
}
CURVES = {  # TensorBoard tag -> column name
    "Curriculum/speed_levels/speed_cap_x": "speed_cap",
    "Curriculum/speed_levels/survival": "cap_survival",
    "Curriculum/speed_levels/at_cap_rmse": "at_cap_rmse",
    "Curriculum/terrain_levels/mean": "terrain_level",
    "Train/mean_reward": "reward",
    "Train/mean_episode_length": "episode_steps",
    "Loss/value": "value_loss",
    "Loss/diag/explained_variance": "explained_variance",
    "Loss/diag/kl": "post_update_kl",
    "Loss/diag/post_update_clip_fraction": "post_update_clip_fraction",
    "Loss/diag/nonfinite_terminal_values": "nonfinite_terminal_values",
    "Episode_Metrics/forward_tracking_outside_support": "forward_outside_support",
    "Episode_Metrics/invalid_progress_sample": "invalid_progress_sample",
    "Metrics/twist/invalid_contact_reads": "invalid_contact_reads",
    "Perf/collection_time": "collection_s",
    "Perf/learning_time": "learning_s",
    "Episode_Termination/fell_over": "falls",
    "Episode_Termination/base_contact": "trunk_hits",
    "Episode_Termination/self_contact": "self_contacts",
    "Episode_Termination/out_of_terrain_bounds": "off_grid",
    "Episode_Termination/time_out": "timeouts",
}
SCORE_COLS = ("status", "top_speed", "top_speed_empty", "top_vy", "top_vy_empty", "top_wz", "top_wz_empty",
              "mix_lin_err", "mix_yaw_err", "agile_falls", "cruise_err", "cot", "accel_s", "brake_s", "peak_accel",
              "peak_brake", "step_tilt_deg", "yaw_err", "lat_err", "lat_vy_pos", "lat_vy_neg",
              "lat_rmse_pos", "lat_rmse_neg", "cruise_vy", "cruise_vy_rmse", "push_ok",
              "terrain_ok", "falls", "vel_viol_pct", "pos_viol_pct")
RESULTS_START, RESULTS_END = "<!-- results:start -->", "<!-- results:end -->"


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout


def cmd_new(a) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.name):
        sys.exit("name: letters, digits, _ and - only")
    stamp = datetime.now()
    folder = EXP_ROOT / f"{stamp:%Y-%m-%d}_{a.name}"
    if folder.exists():
        sys.exit(f"{folder} already exists; pick another name")
    folder.mkdir(parents=True)
    run_name = f"{a.name}_{stamp:%Y%m%d_%H%M%S}"
    task, stage_args = TASKS[a.stage]
    train_args = [*stage_args, "--seed", str(a.seed)]
    if a.warm_start:
        train_args += ["--warm_start", a.warm_start]
        if a.keep_cap:
            train_args.append("--warm_start_keep_cap")
    train_args += a.extra
    env = (f"TASK={task} PY=.venv/bin/python NUM_ENVS={a.envs} MAX_ITER={a.iters} "
           f"RUN_NAME={run_name}")
    if a.no_symmetry:
        env += " XTERRA_SYMMETRY=0"
    # "$@" lets `bash train.sh --watch` (or any train.py flag) reach the launcher.
    command = f'{env} \\\n  scripts/train_hs_dhav1w.sh {shlex.join(train_args)} "$@"'
    (folder / "train.sh").write_text(
        "#!/usr/bin/env bash\n"
        f"# Launch training for experiment {a.name} (written by scripts/experiment.py).\n"
        "set -euo pipefail\n"
        'cd "$(dirname "$0")/../../.."\n'
        "nvidia-smi --query-gpu=memory.used,memory.total --format=csv\n"
        f"{command}\n")
    (folder / "train.sh").chmod(0o755)
    (folder / "code_state.diff").write_text(_git("diff", "HEAD"))
    (folder / "code_state.txt").write_text(
        f"HEAD {_git('rev-parse', 'HEAD').strip()}\n\n{_git('status', '--short')}")
    meta = dict(name=a.name, created=stamp.isoformat(timespec="seconds"), goal=a.goal,
                hypothesis=a.hypothesis, success=a.success, changes=a.changes, run_name=run_name, task=task, stage=a.stage,
                iterations=a.iters, num_envs=a.envs, seed=a.seed, warm_start=a.warm_start,
                keep_cap=bool(a.keep_cap), symmetry=not a.no_symmetry,
                baseline=a.baseline, train_command=command)
    (folder / "experiment.json").write_text(json.dumps(meta, indent=2) + "\n")
    (folder / "README.md").write_text(f"""<!-- Experiment record: goal, changes, command and results for {a.name}. -->
# Experiment: {a.name}

Created {meta['created']}. Run name `{run_name}`.

## Goal
{a.goal}

## What we are testing and why
{a.hypothesis or '(fill in: the question this experiment answers and why it matters)'}

## How we judge it
{a.success or '(fill in: which numbers decide success or failure, and their thresholds)'}

## What changed
{a.changes or '(describe the changes against the previous experiment)'}

Code at creation: `code_state.diff` (uncommitted diff against HEAD) and `code_state.txt`.

## Setup
- Task `{task}` (stage `{a.stage}`), {a.envs} envs, {a.iters} iterations, seed {a.seed}.
- Warm start: {a.warm_start or 'none (from scratch)'}{' with its speed cap' if a.keep_cap and a.warm_start else ''}.
- Mirror augmentation: {'off' if a.no_symmetry else 'on'}.
- Baseline for comparison: `{a.baseline}`.

## Command
```bash
bash {folder.relative_to(REPO)}/train.sh            # background, log to file
bash {folder.relative_to(REPO)}/train.sh --watch    # foreground + live MuJoCo window
```

## Analysis
```bash
.venv/bin/python scripts/experiment.py analyze {folder.relative_to(REPO)}
```

## Results
{RESULTS_START}
Not analysed yet.
{RESULTS_END}

## Conclusions
Fill in after the analysis, in plain words:
- **What happened:** the result against "How we judge it", with the numbers.
- **What it means:** why it happened, and what is still unverified.
- **Next step:** what to try next.
""")
    index = EXP_ROOT / "INDEX.md"
    if not index.exists():
        index.write_text("<!-- One line per experiment, newest last. -->\n# Experiments\n\n")
    with index.open("a") as f:
        f.write(f"- [{folder.name}]({folder.name}/README.md): {a.goal}\n")
    print(f"Experiment folder: {folder.relative_to(REPO)}")
    print(f"Train with:\n  bash {folder.relative_to(REPO)}/train.sh            # background\n"
          f"  bash {folder.relative_to(REPO)}/train.sh --watch    # foreground + live window")


def _run_dir(run_name: str) -> Path | None:
    hits = [p for p in (REPO / "logs").rglob(f"*_{run_name}") if p.is_dir()
            and any(p.glob("model_*.pt"))]
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


def _rel(path: Path) -> Path:
    return Path(os.path.relpath(path, REPO))


def _iteration(path: Path) -> int:
    return int(re.findall(r"\d+", path.stem)[-1])


def _choose(run: Path, every: int, picks: list[int] | None) -> list[Path]:
    ckpts = sorted(run.glob("model_*.pt"), key=_iteration)
    if picks:
        chosen = [c for c in ckpts if _iteration(c) in set(picks)]
        missing = set(picks) - {_iteration(c) for c in chosen}
        if missing:
            raise SystemExit(f"missing requested checkpoint iterations {sorted(missing)} in {run}")
    else:
        chosen = [c for c in ckpts if _iteration(c) > 0 and _iteration(c) % every == 0]
        if ckpts and ckpts[-1] not in chosen:
            chosen.append(ckpts[-1])
    return chosen


def _label(path: Path) -> str:
    return "baseline_" + path.stem if "submission" in path.parts else path.stem


def _is_dash(trial: str) -> bool:
    """The 100 m trials of validate_field.py (the others are short courses)."""
    return "dash" in trial or trial.endswith("battery")


def _field_csv_matches(out: Path, ckpt: Path, speeds: list[str], seeds: list[str]) -> bool:
    """True if ``out`` already holds this exact checkpoint, seeds and dash speeds."""
    if not out.exists():
        return False
    rows = list(csv.DictReader(out.open()))
    if not rows:
        return False
    digest = hashlib.sha256((REPO / ckpt).read_bytes()).hexdigest()
    from validate_field import SUITE_VERSION, TRIALS
    expected = Counter((seed, trial.name, speed) for seed in seeds for trial in TRIALS
                       for speed in (list(map(float, speeds)) if trial.distance == 100 else [1.5]))
    actual = Counter((r.get("seed"), r.get("trial"), float(r["command_mps"])) for r in rows)
    return (expected == actual and {r.get("suite_version") for r in rows} == {SUITE_VERSION}
            and {r.get("sha256") for r in rows} == {digest})


def _validate(ckpt: Path, out: Path, speeds: list[str], seeds: list[str], watch: bool = False) -> None:
    # Reuse earlier results only when they describe the same test; a new
    # checkpoint file, seed list or dash speed list reruns the trials.
    if _field_csv_matches(out, ckpt, speeds, seeds):
        return
    log = out.with_suffix(".log")
    if out.exists() and out.stat().st_size:
        from validate_field import SUITE_VERSION
        old = {r.get("suite_version") or "legacy" for r in csv.DictReader(out.open())}
        if old != {SUITE_VERSION}:   # an archived older-suite result is kept, never overwritten
            tag = "+".join(sorted(old))
            for f in (out, log):
                if f.exists():
                    f.rename(f.with_name(f"{f.stem}_{tag}{f.suffix}"))
    with log.open("w") as f:
        subprocess.run([PY, "scripts/validate_field.py", str(ckpt), "--out", str(_rel(out)),
                        "--seeds", *seeds, "--dash-cmd", *speeds, *(["--viz"] if watch else [])],
                       cwd=REPO, stdout=f, stderr=subprocess.STDOUT, check=True)


def _curves(run: Path, iterations: list[int]) -> list[dict]:
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return []
    ea = EventAccumulator(str(run), size_guidance={"scalars": 0})
    ea.Reload()
    tags = [t for t in CURVES if t in ea.Tags()["scalars"]]
    count_series = {tag: ea.Scalars(tag) for tag in ea.Tags()["scalars"] if tag.startswith("ResetCount/")}
    rows = []
    for it in iterations:
        row = {"iteration": it}
        for tag in tags:
            events = ea.Scalars(tag)
            # Mean over the 50 iterations up to this checkpoint smooths noise.
            window = [e.value for e in events if it - 50 < e.step <= it]
            row[CURVES[tag]] = round(sum(window) / len(window), 4) if window else ""
        counts = {tag: sum(e.value for e in events if it - 50 < e.step <= it)
                  for tag, events in count_series.items()}
        for tag, count in sorted(counts.items()):
            _, lane, reason = tag.split("/")
            ended = counts[f"ResetCount/{lane}/ended"]
            column = f"{lane}_{reason}"
            if reason == "ended":
                row[column] = int(count)
            else:
                row[column + "_rate"] = round(count / ended, 5) if ended else ""
        rows.append(row)
    return rows


def _table(rows: list[dict], cols: list[str]) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def _fmt(v) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v or "")
    return f"{f:.2f}"


def _field_summary(csv_path: Path) -> dict:
    rows = list(csv.DictReader(csv_path.open()))
    dashes = [r for r in rows if _is_dash(r["trial"])]
    short = [r for r in rows if r not in dashes]
    out = {}
    for r in dashes:
        key = f"{r['trial']}@{float(r['command_mps']):g}"
        cell = out.setdefault(key, [])
        cell.append(f"{float(r['elapsed_s']):.1f}s" if r["status"] == "finished"
                    else f"{r['status']} {float(r['progress_m']):.0f}m")
    reasons = Counter(r["status"] for r in rows)
    return {
        "dash_finished": f"{sum(r['status'] == 'finished' for r in dashes)}/{len(dashes)}",
        "short_finished": f"{sum(r['status'] == 'finished' for r in short)}/{len(short)}",
        "outcomes": ", ".join(f"{k} {v}" for k, v in reasons.most_common()),
        "per_dash": {k: " / ".join(v) for k, v in out.items()},
    }


def cmd_analyze(a) -> None:
    folder = Path(a.folder).resolve()
    meta = json.loads((folder / "experiment.json").read_text())
    run = _run_dir(meta["run_name"])
    if run is None:
        sys.exit(f"no run folder with checkpoints for {meta['run_name']} under logs/")
    ckpts = _choose(run, a.every, a.iterations)
    link = folder / "run"
    if not link.exists():
        link.symlink_to(os.path.relpath(run, folder))  # the checkpoints, params/ and TensorBoard events
    baseline = REPO / meta["baseline"] if meta.get("baseline") else None
    targets = ([baseline] if baseline and baseline.exists() and not a.no_baseline else []) + ckpts
    # Repo-relative paths (subprocesses run in REPO), so no home-directory path lands in the results.
    targets = [_rel(t) for t in targets]
    print(f"run {run.relative_to(REPO)}: analysing {[ _label(t) for t in targets ]}")

    # Scorecard: one call per payload, all checkpoints in parallel.
    for payload in a.payloads:
        subprocess.run([PY, "scripts/scorecard_dhav1w.py", *map(str, targets),
                        "--payload-kg", str(payload), "--jobs", str(a.jobs),
                        "--top-cmd", str(a.top_cmd),
                        "--csv", str(_rel(folder / "scorecard.csv"))], cwd=REPO, check=True)

    # Field validation: one process per checkpoint, in parallel. With --watch,
    # one at a time, so each dash plays in its own viewer window.
    field_dir = folder / "field"
    field_dir.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=1 if a.watch else a.jobs) as pool:
        list(pool.map(lambda t: _validate(t, field_dir / f"{_label(t)}.csv",
                                          [str(s) for s in a.dash_speeds],
                                          [str(s) for s in a.seeds], a.watch), targets))

    # Training curves at the analysed iterations.
    curves = _curves(run, [_iteration(c) for c in ckpts])
    if curves:
        with (folder / "training_curves.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(curves[0]))
            w.writeheader()
            w.writerows(curves)

    # Summary tables.
    parts = [f"Run folder: `{run.relative_to(REPO)}`. Analysed {datetime.now():%Y-%m-%d %H:%M}.\n"]
    score_rows = []
    if (folder / "scorecard.csv").exists():
        wanted = {str(t) for t in targets}
        # The scorecard appends new rows after old ones, so the last row per
        # (checkpoint, payload) is the newest test suite's result.
        latest = {}
        from scorecard_dhav1w import SUITE_VERSION
        for r in csv.DictReader((folder / "scorecard.csv").open()):
            if (r["checkpoint"] in wanted and r.get("suite_version") == SUITE_VERSION
                    and float(r["top_cmd"]) == a.top_cmd and float(r["payload_kg"]) in a.payloads):
                latest[(r["checkpoint"], r.get("payload_kg"))] = r
        for r in latest.values():
            row = {"model": _label(Path(r["checkpoint"])), "payload": _fmt(r.get("payload_kg"))}
            row.update({c: _fmt(r.get(c)) for c in SCORE_COLS if c in r})
            score_rows.append(row)
    if score_rows:
        parts.append("### Scorecard (flat ground, fixed tests)\n")
        parts.append(_table(score_rows, ["model", "payload", *[c for c in SCORE_COLS if c in score_rows[0]]]))
        parts.append("\nLower is better except top_speed, top_speed_empty (no payload, 8 m/s request), top_vy and top_wz "
                     "(1 m/s sideways and 1.5 rad/s turn requests; _empty = no payload) and push_ok/terrain_ok. "
                     "peak_accel/peak_brake/step_tilt_deg measure the 0->3->0 m/s step.\n")
    field_rows, per_dash = [], defaultdict(dict)
    for t in targets:
        path = field_dir / f"{_label(t)}.csv"
        if path.exists() and path.stat().st_size:
            s = _field_summary(path)
            field_rows.append({"model": _label(t), "100 m dashes finished": s["dash_finished"],
                               "short trials finished": s["short_finished"], "outcomes": s["outcomes"]})
            for k, v in s["per_dash"].items():
                per_dash[k][_label(t)] = v
    if field_rows:
        parts.append("### Field validation (10 kg load, CPU MuJoCo, seeds "
                     f"{' '.join(map(str, a.seeds))})\n")
        parts.append(_table(field_rows, ["model", "100 m dashes finished",
                                         "short trials finished", "outcomes"]))
        models = [_label(t) for t in targets]
        rows = [{"trial@request": k, **v} for k, v in sorted(per_dash.items())]
        parts.append("\nPer 100 m dash (finish time, or failure and distance, per seed):\n")
        parts.append(_table(rows, ["trial@request", *models]))
    if curves:
        parts.append("\n### Training curves (mean of the 50 iterations up to each checkpoint)\n")
        parts.append(_table(curves, list(curves[0])))
    summary = "\n".join(parts) + "\n"
    (folder / "summary.md").write_text(summary)
    readme = folder / "README.md"
    text = readme.read_text()
    if RESULTS_START in text and RESULTS_END in text:
        head, rest = text.split(RESULTS_START, 1)
        _, tail = rest.split(RESULTS_END, 1)
        readme.write_text(f"{head}{RESULTS_START}\n{summary}{RESULTS_END}{tail}")
    print(summary)
    print(f"Wrote {folder.relative_to(REPO)}/summary.md and updated README.md")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new", help="Create the experiment folder and its train.sh.")
    n.add_argument("name")
    n.add_argument("--goal", required=True, help="What this experiment tests, in one or two sentences.")
    n.add_argument("--hypothesis", default="", help="What we are testing and why.")
    n.add_argument("--success", default="", help="Which numbers decide success or failure.")
    n.add_argument("--changes", default="", help="What differs from the previous experiment.")
    n.add_argument("--stage", choices=tuple(TASKS), default="field")
    n.add_argument("--iters", type=int, default=3000)
    n.add_argument("--envs", type=int, default=1024)
    n.add_argument("--seed", type=int, default=41)
    n.add_argument("--warm-start", default="submission/final.pt")
    n.add_argument("--keep-cap", action="store_true", help="Start at the donor's speed cap.")
    n.add_argument("--no-symmetry", action="store_true")
    n.add_argument("--baseline", default="submission/final.pt")
    n.add_argument("extra", nargs="*", help="Extra train.py arguments, after --.")
    z = sub.add_parser("analyze", help="Score checkpoints into the experiment folder.")
    z.add_argument("folder")
    z.add_argument("--every", type=int, default=1000, help="Analyse every N iterations, plus the last.")
    z.add_argument("--iterations", type=int, nargs="+", help="Analyse exactly these iterations.")
    z.add_argument("--payloads", type=float, nargs="+", default=[10.0])
    z.add_argument("--top-cmd", type=float, default=5.0,
                   help="Forward request for the scorecard's top-speed test.")
    z.add_argument("--dash-speeds", type=float, nargs="+", default=[3.0, 4.0, 5.0])
    z.add_argument("--seeds", type=int, nargs="+", default=[7301, 7302])
    z.add_argument("--jobs", type=int, default=4)
    z.add_argument("--watch", action="store_true",
                   help="Watch the field-validation dashes in the MuJoCo viewer (real time, one at a time).")
    z.add_argument("--no-baseline", action="store_true")
    a = ap.parse_args()
    cmd_new(a) if a.cmd == "new" else cmd_analyze(a)


if __name__ == "__main__":
    main()
