"""Rank the checkpoints scored by scripts/score_models.sh with one number: the safe dash speed (m/s).

    score = (100 m / median realistic 100 m time) x (1 - failures / safety trials)

- Realistic 100 m time: the median over dashes that finished and braked, test days 101-115 (realworld_v2).
  It stands in for the real 100 m dash (60% of the marks).
- Failures: realistic falls (tilt, trunk contact, self-collision) and numerical failures over 105 trials, plus
  gate-box commands that fell or touched itself over 42. In the hidden evaluation a fall or self-collision
  disqualifies (25% of the marks).
A checkpoint that never fails scores its realistic dash speed; each failure takes its share off.
Writes <folder>/ranking.csv and ranking.md and prints the table.
Usage: .venv/bin/python scripts/rank_models.py analysis/experiments/<folder>
"""
import csv
import sys
from pathlib import Path


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def rank(folder):
    folder = Path(folder)
    sc = folder / "scorecard.csv"
    cards = {r["checkpoint"]: r for r in read(sc) if r.get("suite_version") == "stability_v4"} if sc.exists() else {}
    out = []
    for trials_csv in sorted((folder / "realworld").glob("*.csv")):
        gate_csv = folder / "gate_box" / trials_csv.name
        if trials_csv.stem.endswith("_summary") or not gate_csv.exists():   # a summary, or still being scored
            continue
        trials, gate = read(trials_csv), read(gate_csv)
        s = read(trials_csv.with_name(trials_csv.stem + "_summary.csv"))[0]
        fails = int(s["falls"]) + int(s["invalid_trials"])
        gate_fails = sum(int(r["fell"]) > 0 or int(r["self_contact_steps"]) > 0 or bool(r.get("invalid")) for r in gate)
        dash = 100 / float(s["median_100m_s"]) if s["median_100m_s"] else 0.0   # no braked dash: no dash score
        card = cards.get(trials[0]["checkpoint"], {})
        out.append(dict(
            model=trials_csv.stem.replace("__", "/"),
            score=round(dash * (1 - (fails + gate_fails) / (len(trials) + len(gate))), 3),
            dash_mps=round(dash, 2), median_100m_s=s["median_100m_s"],
            realistic_fails=f"{fails}/{len(trials)}",
            self_collisions=sum(r["status"] == "self_collision" for r in trials),
            gate_fails=f"{gate_fails}/{len(gate)}", steered=s["steered_dash"], push=s["push"], course=s["course"],
            top_speed_10kg=card.get("top_speed", ""), top_speed_0kg=card.get("top_speed_empty", ""),
            cot=card.get("cot", ""), yaw_err=card.get("yaw_err", ""), shoves=card.get("push_ok", ""),
            joint_pos_viol_pct=card.get("pos_viol_pct", ""), checkpoint=trials[0]["checkpoint"]))
    return sorted(out, key=lambda r: -r["score"])


def main():
    folder = Path(sys.argv[1])
    rows = rank(folder)
    if not rows:
        sys.exit(f"nothing scored yet in {folder}")
    with open(folder / "ranking.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cols = [k for k in rows[0] if k != "checkpoint"]
    lines = ["| # | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    lines += [f"| {i} | " + " | ".join(str(r[k]) for k in cols) + " |" for i, r in enumerate(rows, 1)]
    text = ("score = realistic dash speed (100 m / median 100 m time, days 101-115) x (1 - failures / "
            "safety trials); failures = realistic falls + invalid (of 105) + gate-box falls or self-contact (of 42).\n\n"
            + "\n".join(lines) + "\n")
    (folder / "ranking.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
