# Side-by-side summary of defects.csv files written by defects_probe.py: one column per checkpoint,
# one row per defect number, so a new checkpoint can be read against the 2026-11-22 baseline.
# Usage (repo root): .venv/bin/python analysis/experiments/2026-11-22_policy_defects_probe/compare_defects.py CSV [CSV ...]
import csv
import sys

rows = [r for path in sys.argv[1:] for r in csv.DictReader(open(path))]
names = list(dict.fromkeys(r["checkpoint"] for r in rows))


def get(name, test, key, payload="10.0"):
    hit = [r for r in rows if (r["checkpoint"], r["test"], r["payload_kg"]) == (name, test, payload)]
    return float(hit[0][key]) if hit and hit[0].get(key) not in (None, "") else float("nan")


def both_ways(name, stem, mag, key, payload="10.0"):
    """Mean speed in the requested direction over the + and - request."""
    return 0.5 * (get(name, f"{stem}+{mag}", key, payload) - get(name, f"{stem}-{mag}", key, payload))


def track(name, test):
    return 0.5 * (get(name, test, "track_front") + get(name, test, "track_rear"))


FAST = ("vx4", "vx5", "vx6", "vx8")
LINES = [
    ("1 sideways speed at 0.5 m/s request [m/s]", lambda n: both_ways(n, "vy", "0.5", "vy")),
    ("1 sideways speed at 1.0 m/s request", lambda n: both_ways(n, "vy", "1", "vy")),
    ("1 sideways at 0.5, no payload", lambda n: both_ways(n, "vy", "0.5", "vy", "0.0")),
    ("1 turn on the spot at 1.0 rad/s [rad/s]", lambda n: both_ways(n, "wz", "1", "wz")),
    ("1 turn on the spot at 1.5 rad/s", lambda n: both_ways(n, "wz", "1.5", "wz")),
    ("1 yaw at 2 m/s, 1.0 rad/s request", lambda n: get(n, "mix2_+0_+1", "wz")),
    ("1 yaw at 4 m/s, 0.6 rad/s request", lambda n: get(n, "mix4_+0_+0.6", "wz")),
    ("1 sideways in (1, 0.5, 0) request", lambda n: get(n, "mix1_+0.5_+0", "vy")),
    ("4 speed at 1 m/s request", lambda n: get(n, "vx1", "vx")),
    ("4 speed at 3 m/s request", lambda n: get(n, "vx3", "vx")),
    ("4 speed at 5 m/s request", lambda n: get(n, "vx5", "vx")),
    ("  top speed, 8 m/s request, 10 kg", lambda n: get(n, "vx8", "vx")),
    ("  top speed, 8 m/s request, no payload", lambda n: get(n, "vx8", "vx", "0.0")),
    ("4 stand, 10 kg: speed [m/s]", lambda n: abs(get(n, "stand", "vx"))),
    ("4 stand, no payload: speed", lambda n: abs(get(n, "stand", "vx", "0.0"))),
    ("2 track width at 1 m/s (default 0.395) [m]", lambda n: track(n, "vx1")),
    ("2 track width at 3 m/s", lambda n: track(n, "vx3")),
    ("2 track width at 4-8 m/s, mean", lambda n: sum(track(n, t) for t in FAST) / 4),
    ("2 smallest same-side axle gap at 4-8 m/s", lambda n: min(min(get(n, t, "gap_left_min"), get(n, t, "gap_right_min")) for t in FAST)),
    ("5 mean hip angle at 4-8 m/s [rad]", lambda n: sum(get(n, t, "hip_absdev") for t in FAST) / 4),
    ("3 hip speed RMS at 4-8 m/s [rad/s]", lambda n: sum(get(n, t, "hip_vel_rms") for t in FAST) / 4),
    ("6 front axle behind default at 1 m/s [m]", lambda n: get(n, "vx1", "front_x_0") - get(n, "vx1", "front_x")),
    ("6 front axle behind default at 3 m/s", lambda n: get(n, "vx3", "front_x_0") - get(n, "vx3", "front_x")),
    ("6 pitch at 1 m/s (minus = nose up) [deg]", lambda n: get(n, "vx1", "pitch_mean")),
    ("7 track width standing after a stop", lambda n: track(n, "stop_from3")),
    ("8 step 0->3 m/s: peak tilt [deg]", lambda n: get(n, "accel0to3", "tilt_peak")),
    ("8 step 0->3 m/s: front axle sweep [m]", lambda n: get(n, "accel0to3", "front_x_range")),
    ("8 step 0->6 m/s: peak tilt", lambda n: get(n, "accel0to6", "tilt_peak")),
    ("  falls, all rollouts", lambda n: sum(float(r["fell"]) for r in rows if r["checkpoint"] == n)),
    ("  rollouts with self-contact", lambda n: sum(float(r.get("self_contact_steps") or 0) > 0 for r in rows if r["checkpoint"] == n)),
]

width = max(len(n) for n in names) + 2
print("defect / measure".ljust(44) + "".join(n.rjust(width) for n in names))
for label, fn in LINES:
    print(label.ljust(44) + "".join(f"{fn(n):{width}.3f}" for n in names))
