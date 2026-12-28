# One comparison table for a batch of scored experiment folders (scripts/score_experiment.sh output).
# One row per folder, for its last scored checkpoint (or --model N): flat top speed, realistic falls,
# gate box, sideways and turning, the flat-plane 100 m time, and the speed split from cot_probe.
# Usage (repo root): .venv/bin/python scripts/batch_table.py analysis/experiments/2026-11-25_spd_* > table.md
import argparse
import csv
import re
from pathlib import Path

COLUMNS = ("run", "model", "top 10kg", "top 0kg", "bench motors 10kg", "falls /105", "gate box /42", "side at 1.0",
           "turn at 1.5", "step tilt deg", "plane 100 m s", "plane stop m", "plane finished", "pair share", "ground share", "stroke m", "strides /s",
           "lift m", "CoT at 5", "CoT cruise")


def rows(path):
    return list(csv.DictReader(path.open())) if path.exists() else []


def model_of(row):
    return int(re.findall(r"model_(\d+)", row["checkpoint"])[-1])


def pick(path, model, **where):
    """First row of a result file for this checkpoint that matches the other columns as numbers."""
    for r in rows(path):
        if model_of(r) == model and all(float(r[k]) == v if isinstance(v, float) else r[k] == v for k, v in where.items()):
            return r
    return {}


def line(folder, model):
    score = rows(folder / "scorecard.csv")
    if not score:
        return [folder.name.split("_", 1)[-1], "not scored"] + [""] * (len(COLUMNS) - 2)
    model = max(map(model_of, score)) if model is None else model
    s = pick(folder / "scorecard.csv", model)
    falls = [pick(folder / f, model).get("falls") for f in ("realworld_summary.csv", "realworld_days106-115_summary.csv")]
    box = [r for r in rows(folder / "gate_box.csv") if model_of(r) == model]
    bad = sum(bool(int(r["fell"]) or int(r["self_contact_steps"]) or r["invalid"]) for r in box)
    cot = folder / "cot.csv"
    top = pick(cot, model, leg_motors="official", payload_kg=10.0, cmd_vx=8.0)
    plane = pick(folder / "realworld_plane_summary.csv", model)
    return [folder.name.split("_", 1)[-1], model, s.get("top_speed"), s.get("top_speed_empty"),
            pick(cot, model, leg_motors="bench", payload_kg=10.0, cmd_vx=8.0).get("vx"),
            sum(map(int, falls)) if all(falls) else "?", bad if box else "?", s.get("top_vy"), s.get("top_wz"),
            s.get("step_tilt_deg"), plane.get("median_100m_s"), plane.get("median_stop_m"), plane.get("steered_dash"),
            top.get("diagonal_pair_share"), top.get("duty"), top.get("stroke_m"), top.get("stride_hz"), top.get("lift_m"),
            pick(cot, model, leg_motors="official", payload_kg=10.0, cmd_vx=5.0).get("cot"), s.get("cot")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--model", type=int, help="checkpoint iteration (default: the last one scored)")
    a = ap.parse_args()
    print("| " + " | ".join(COLUMNS) + " |\n|" + "---|" * len(COLUMNS))
    for folder in a.folders:
        print("| " + " | ".join("" if v is None else str(v) for v in line(folder, a.model)) + " |")
