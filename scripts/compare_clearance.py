"""Compare the matched clearance experiment from existing CSVs. Does not launch rollouts."""
import argparse
import csv
import math
from collections import Counter
from pathlib import Path
from statistics import median

ITERATIONS = (100, 125, 149)
TRIALS = ("dash_open@4", "dash_open@5", "dash_open@6", "dash_steered@5",
          "dash_steered@6", "push@5", "joystick_course")
FALLS = {"tilt", "trunk_contact", "self_collision"}


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def collect(folder):
    suite = []
    for name in ("realworld.csv", "realworld_days106-115.csv"):
        suite.extend(rows(folder / name))
    scores = rows(folder / "scorecard.csv")
    gates = rows(folder / "gate_box.csv")
    result = {}
    for it in ITERATIONS:
        def matches(row):
            return Path(row["checkpoint"]).stem == f"model_{it}"
        trials = [r for r in suite if matches(r)]
        expected = Counter((s, t) for s in range(101, 116) for t in TRIALS)
        actual = Counter((int(r["seed"]), r["trial"]) for r in trials)
        if actual != expected or any(r["suite_version"] != "realworld_v2" for r in trials):
            raise ValueError(f"{folder}, iteration {it}: expected one realworld_v2 trial per day and task")
        if len({(r["checkpoint"], r["sha256"]) for r in trials}) != 1:
            raise ValueError(f"{folder}, iteration {it}: mixed checkpoints")
        selected = [r for r in scores if r["checkpoint"] == trials[0]["checkpoint"]
                    and r["suite_version"] == "stability_v4"
                    and float(r["payload_kg"]) == 10 and float(r["top_cmd"]) == 8]
        if len(selected) != 1:
            raise ValueError(f"{folder}, iteration {it}: expected one loaded 8 m/s scorecard row")
        # A fall in the speed test leaves no speed (nan: fails the speed check); a numerical
        # failure counts as invalid, which makes the pair inconclusive.
        speed = float(selected[0]["top_speed"] or "nan")
        bad_scorecard = selected[0]["status"] != "ok"
        gate = [r for r in gates if matches(r)]
        grid = {(float(r["payload_kg"]), r["cmd_vx"]) for r in gate}
        if len(gate) != 42 or len(grid) != 42 or {p for p, _ in grid} != {0., 10.}:
            raise ValueError(f"{folder}, iteration {it}: incomplete 42-trial gate box")
        statuses = Counter(r["status"] for r in trials)
        def finished(prefix):
            return sum(r["status"] == "finished" for r in trials
                       if int(r["seed"]) >= 106 and r["trial"].startswith(prefix))
        result[it] = dict(speed=speed, contacts=statuses["self_collision"],
                          falls=sum(statuses[k] for k in FALLS),
                          invalid=bad_scorecard + sum(n for k, n in statuses.items() if k.startswith("invalid_")),
                          steered=finished("dash_steered"), push=finished("push"), open=finished("dash_open"),
                          gate_fail=sum(int(r["fell"]) > 0 or int(r["self_contact_steps"]) > 0 for r in gate))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("clearance", type=Path)
    args = parser.parse_args()
    control, treatment = collect(args.control), collect(args.clearance)
    print("arm        iter   m/s   self   falls/105  invalid  steered/20  push/10  open/30  gate_fail/42")
    for name, arm in (("control", control), ("clearance", treatment)):
        for it, m in arm.items():
            print(f"{name:9} {it:4} {m['speed']:5.2f} {m['contacts']:6} {m['falls']:10} {m['invalid']:8}"
                  f" {m['steered']:11} {m['push']:8} {m['open']:8} {m['gate_fail']:13}")
    before = sum(m["contacts"] for m in control.values())
    after = sum(m["contacts"] for m in treatment.values())
    diffs = [treatment[it]["speed"] - control[it]["speed"] for it in ITERATIONS]
    delta = median(diffs) if all(map(math.isfinite, diffs)) else math.nan   # a fall in the speed test fails the guardrail
    print(f"Self-collisions over 315 trials per arm: {before} -> {after}. Median paired speed change: {delta:+.3f} m/s.")
    clean = all(m["invalid"] == 0 for arm in (control, treatment) for m in arm.values())
    enough = any(m["falls"] <= 3 and m["steered"] >= 17 and m["push"] >= 9 and m["gate_fail"] == 0
                 and m["speed"] >= control[it]["speed"] - 0.1 for it, m in treatment.items())
    if not clean or before == 0:
        print("Inconclusive: numerical failures or no control self-collisions.")
    elif after <= 2 and after <= before / 2 and enough and delta >= -0.1:
        print("Meets this seed's selection criteria. Repeat both arms with a new optimizer seed.")
    else:
        print("Does not meet the selection criteria. Inspect the per-checkpoint outcomes above.")


if __name__ == "__main__":
    main()
