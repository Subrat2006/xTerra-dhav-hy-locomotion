# Builds the new figures of the final IEEE report (figures/fig_*.pdf). Every number is either computed here from
# the robot constants (actuator curves, servo loops, tip-over limits) or copied from the team's own result files
# (model cards, scorecards, stability studies, experiment folders); the source is named beside each data block.
# Nothing here trains or scores a policy. Run: python -I make_figures.py [preview_folder_for_png]
import csv, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from scipy.linalg import expm

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"; OUT.mkdir(exist_ok=True)
PREVIEW = Path(sys.argv[1]) if len(sys.argv) == 2 else None

# One colour and one marker per line of work; text stays in ink colours.
BLUE, ORANGE, AQUA, PURPLE, GOLD, PINK = "#2a78d6", "#eb6834", "#1baf7a", "#7d5fc0", "#b8860b", "#d1498b"
INK, MUTED, GRID, BAND = "#0b0b0b", "#52514e", "#dddcd8", "#f2f1ee"
TRACK = {"stage": ("Stage chain (PPO)", BLUE, "o"), "con": ("Constraints (N-P3O, CaT)", ORANGE, "s"),
         "critic": ("Richer critic", AQUA, "^"), "off": ("Off-policy fine-tune", PURPLE, "D"),
         "cap": ("Larger actors, pruning", GOLD, "v"), "ts": ("Teacher-student, noise ceiling", PINK, "P")}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.6,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.4, "lines.markersize": 4,
    "pdf.fonttype": 42, "figure.dpi": 300})
RIM, BASELINE = 3.44, 5.54  # wheel rim speed at 40 rad/s; organizers' baseline (m/s)
COL, WIDE = 3.45, 7.1       # IEEE column and page width (inches)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    if PREVIEW: fig.savefig(PREVIEW / f"{name}.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------------------------------- robot constants
L1, L2, R_W = 0.250, 0.22088, 0.086                    # thigh, calf, wheel radius (m), robot MJCF
KP, KD, B_LEG = 40.0, 1.0, 0.1                         # leg PD gains (deploy contract), joint damping
J_LEG = {"hip": 0.1836, "thigh": 0.1747, "knee": 0.0577}  # reflected swing-leg inertia (kg m^2), stability study
TS, TP = 0.005, 0.02                                   # physics and policy steps (s)
TAU_W, W0_W, BW, FW = 14.0, 45.0, 0.033889, 0.2        # wheel stall torque, no-load speed, damping, friction loss


def bench_leg(w):
    """Measured hip/thigh curve (bench, 21 Nov): torque in N m at joint speed w in rad/s."""
    return np.clip(np.minimum(38.71, 53.34 - 0.9759 * w - 0.04997 * w ** 2), 0, None)


def wheel_free_speed(rho):
    return (TAU_W * rho - FW) / (TAU_W / W0_W + BW)


def pd_poles(J, kp, kd=KD, delay=0):
    """Closed-loop poles of the 200 Hz zero-order-hold joint PD loop with `delay` steps inside the loop."""
    A = np.array([[0, 1], [0, -B_LEG / J]]); B = np.array([[0], [1 / J]])
    M = expm(np.block([[A, B], [np.zeros((1, 3))]]) * TS)
    Ad, Bd = M[:2, :2], M[:2, 2:]
    K = np.array([[kp, kd]])
    if delay == 0: return np.linalg.eigvals(Ad - Bd @ K)
    n = 2 * (delay + 1); F = np.zeros((n, n)); F[:2, :2] = Ad; F[:2, -2:] = -Bd @ K
    F[2:, :-2] = np.eye(n - 2)
    return np.linalg.eigvals(F)


def kp_max(J, delay=0):
    lo, hi = 1.0, 2000.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if np.abs(pd_poles(J, mid, delay=delay)).max() < 1 else (lo, mid)
    return lo


def outer_loop(f, gain, tau, J=J_LEG["thigh"]):
    """Policy loop: zero-order hold at 50 Hz, latency tau, thigh servo, integrator."""
    s = 2j * np.pi * f
    servo = KP / (J * s ** 2 + (B_LEG + KD) * s + KP)
    return gain * (1 - np.exp(-s * TP)) / (s * TP) * np.exp(-s * tau) * servo / s


def gain_for_margin(tau, gm_db=6.0):
    f = np.logspace(-1.5, 1.2, 20000); L = outer_loop(f, 1.0, tau)
    ph = np.unwrap(np.angle(L)); i = np.argmin(np.abs(ph + np.pi))   # first -180 deg crossing
    return 10 ** (-gm_db / 20) / np.abs(L[i]), f[i]


def self_check():
    """The recomputed loops must reproduce the numbers quoted in the report."""
    z = pd_poles(J_LEG["thigh"], KP)
    assert abs(abs(z[0]) - 0.9856) < 2e-3, z
    assert 420 < kp_max(J_LEG["thigh"]) < 460 and 130 < kp_max(J_LEG["thigh"], 1) < 155
    assert abs(wheel_free_speed(1.0) - 40.0) < 0.05 and abs(wheel_free_speed(0.82) - 32.70) < 0.05
    assert abs(2 * bench_leg(17.2) - 43.5) < 0.2 and abs(80 * (1 - 8.6 / 9.52) - 7.7) < 0.1
    k, f180 = gain_for_margin(0.005)
    assert 2.0 < f180 < 2.5, f180
    fc = np.logspace(-1.5, 1, 20000); fc = fc[np.argmin(np.abs(np.abs(outer_loop(fc, k, 0.005)) - 1))]
    assert 0.35 < fc < 0.6, fc
    return fc, f180


# --------------------------------------------------------------- 1. speed against falls: what each change did
def fig_tradeoff():
    # (top speed with 10 kg, falls in 105 realistic trials, label offset in points). Official wheel; the realistic
    # trials of the RK policy ran on the 34 rad/s wheel. Sources: project log items 22-78, ranking of 20 Nov.
    P = {"sprint": (5.64, 11, (6, 2), "left"), "stride": (6.05, 31, (0, 7), "center"), "plain fine-tune": (5.76, 42, (-6, 0), "right"),
         "real motors": (5.00, 8, (-5, 5), "right"), "+ noise cap": (4.95, 0, (0, -8), "center"), "torque off": (5.24, 5, (5, -5), "left"),
         "robust": (5.16, 0, (0, -8), "center"), "agile": (4.79, 0, (-6, 0), "right"), "slope recipe": (4.94, 7, (-5, -5), "right"),
         "+ speed pay": (5.24, 12, (0, 7), "center"), "+ noise ceiling": (4.84, 1, (-6, 4), "right"), "1 teacher": (5.36, 3, (-6, 0), "right"),
         "request gate": (5.39, 8, (6, -5), "left"), "speed gate": (5.42, 2, (7, 4), "left"), "RK policy": (5.43, 1, (9, -3), "left")}
    A = [("sprint", "stride", "dropped"), ("sprint", "plain fine-tune", "dropped"), ("plain fine-tune", "real motors", "kept"),
         ("real motors", "+ noise cap", "kept"), ("+ noise cap", "torque off", "part"), ("robust", "agile", "kept"),
         ("slope recipe", "+ speed pay", "part"), ("+ speed pay", "+ noise ceiling", "kept"),
         ("request gate", "speed gate", "kept"), ("speed gate", "RK policy", "kept")]
    col = {"kept": AQUA, "dropped": ORANGE, "part": GOLD}
    fig, ax = plt.subplots(figsize=(3.95, 2.3))
    ax.axhspan(-1.6, 2.5, color=AQUA + "18", lw=0); ax.text(6.22, 1.0, "2 falls or fewer", fontsize=5.8, color="#0e7a55", ha="right", va="center")
    for a, b, v in A:
        ax.annotate("", xy=P[b][:2], xytext=P[a][:2], arrowprops=dict(arrowstyle="-|>", color=col[v], lw=1.3, shrinkA=2.5, shrinkB=2.5))
    for name, (x, y, off, ha) in P.items():
        rk = name == "RK policy"
        ax.plot(x, y, "*" if rk else "o", color=PINK if rk else INK, mec=INK, mew=0.5, ms=9 if rk else 3.2, zorder=4)
        ax.annotate(name, (x, y), xytext=off, textcoords="offset points", fontsize=5.8, fontweight="bold" if rk else "normal", va="center", ha=ha)
    for k, lab in [("kept", "kept"), ("part", "kept in part"), ("dropped", "not adopted")]:
        ax.plot([], [], "-", color=col[k], lw=1.3, label=lab)
    ax.set_yscale("symlog", linthresh=4, linscale=0.9); ax.set_ylim(-1.6, 62); ax.set_yticks([0, 2, 4, 10, 20, 40]); ax.set_yticklabels(["0", "2", "4", "10", "20", "40"])
    ax.set_xlim(4.55, 6.25); ax.set_xlabel("top speed with 10 kg (m/s)"); ax.set_ylabel("falls in 105 realistic trials")
    ax.legend(loc="upper left", fontsize=5.8, handlelength=1.3, labelspacing=0.2); ax.set_title("what each change did to speed and falls", loc="left")
    save(fig, "fig_tradeoff")


# ------------------------------------------------------------------------------------ 2. the RK policy
def fig_final():
    # ft_32 model_499. Sources: scorecards at 33 to 40 rad/s (model card, 3-D study), slope probe on the 34 rad/s
    # wheel, and project log items 70-77 for the five checkpoints of panel (c).
    fig, (b, a, c) = plt.subplots(1, 3, figsize=(WIDE, 2.0), gridspec_kw=dict(width_ratios=[0.85, 1.15, 1.3], wspace=0.36))
    W = np.array([33, 34, 35, 36, 37, 40]); v10 = [5.01, 5.08, 5.15, 5.25, 5.29, 5.43]; v0 = [6.02, 6.11, 6.18, 6.26, 6.33, 6.52]
    b.axvspan(33, 35, color=BAND, lw=0); b.text(34, 6.62, "hardware", ha="center", fontsize=5.8, color=MUTED); b.text(40, 6.62, "official", ha="center", fontsize=5.8, color=MUTED)
    b.plot(W, v0, "s-", color=ORANGE, ms=3, label="unloaded"); b.plot(W, v10, "o-", color=BLUE, ms=3, label="10 kg")
    b.plot(W, W * R_W, "--", color=INK, lw=0.9, label="wheel rim")
    for x, p, q in [(34, 5.08, 6.11), (40, 5.43, 6.52)]:
        b.text(x, p - 0.36, f"{p:.2f}", ha="center", fontsize=6.0); b.text(x, q - 0.36, f"{q:.2f}", ha="center", fontsize=6.0)
    b.set_xlim(32.3, 40.7); b.set_ylim(1.7, 6.9); b.set_xticks([33, 34, 35, 36, 37, 40]); b.set_xlabel("wheel top speed (rad/s)")
    b.set_ylabel("top speed, 8 m/s asked (m/s)"); b.legend(loc="lower center", ncol=3, handlelength=1.1, columnspacing=0.7, fontsize=5.6)
    b.set_title("(a) top speed against the wheel", loc="left")
    # uphill speed in the last 4 s of the slope probe: (10 kg, unloaded) for a stand, a 3 m/s and an 8 m/s request
    S = [(0.20, 0.29), (2.11, 2.08), (0.00, 1.52), (0.32, 0.50), (0.00, 1.58), (-0.88, 0.00)]
    x = np.arange(6) + np.array([0, 0, 0, 0.5, 0.5, 0.5])
    a.bar(x - 0.19, [s[0] for s in S], 0.36, color=BLUE, label="10 kg"); a.bar(x + 0.19, [s[1] for s in S], 0.36, color=ORANGE, label="unloaded")
    for xx, (p, q) in zip(x, S):
        a.text(xx - 0.19, max(p, 0) + 0.07, f"{p:.2f}", ha="center", va="bottom", rotation=90, fontsize=5.4); a.text(xx + 0.19, q + 0.07, f"{q:.2f}", ha="center", va="bottom", rotation=90, fontsize=5.4)
    for i, x0 in enumerate((0, 3.5)): a.plot([x0 - 0.45, x0 + 0.45], [0.3, 0.3], color=INK, ls="--", lw=0.8, label="0.3 allowed" if i == 0 else None)
    a.axhline(0, color=MUTED, lw=0.6)
    a.text(1.0, 2.95, "15 deg slope", ha="center", fontsize=6.0, color=MUTED); a.text(4.5, 2.95, "25 deg, grip 0.6", ha="center", fontsize=6.0, color=MUTED)
    a.set_xticks(x); a.set_xticklabels(["stand", "3", "8"] * 2, fontsize=6.0); a.set_xlabel("request (m/s)"); a.set_ylim(-1.35, 3.25); a.set_ylabel("uphill speed (m/s)")
    a.grid(axis="x", visible=False); a.legend(loc="lower left", fontsize=5.4, handlelength=1.0, ncol=3, columnspacing=0.6, handletextpad=0.3); a.set_title("(b) slopes, by request", loc="left")
    runs = ["ts_16", "ft_27", "ft_29", "ft_31", "ft_32\n(RK policy)"]
    v3 = [3.51, 3.04, 3.36, 3.18, 3.27]; climb = [1.98, 0.00, 2.14, 2.10, 2.11]; steep = ["0/18", "falls", "0/18", "1/18", "0/18"]
    x = np.arange(len(runs))
    c.bar(x - 0.2, v3, 0.38, color=BLUE, label="flat, 3 m/s asked"); c.bar(x + 0.2, climb, 0.38, color=AQUA, label="15 deg slope, 3 m/s asked")
    c.axhline(3.0, color=INK, ls="--", lw=0.8)
    for xx, p, q, s in zip(x, v3, climb, steep):
        c.text(xx - 0.2, p + 0.06, f"{p:.2f}", ha="center", fontsize=5.8); c.text(xx + 0.2, q + 0.06, f"{q:.2f}", ha="center", fontsize=5.8)
        c.text(xx, 4.05, s, ha="center", fontsize=6.2, color=ORANGE if s in ("falls", "1/18") else INK, fontweight="bold")
    c.text(-0.62, 4.45, "falls on the 25 deg slope, 9-11 kg:", fontsize=6.0, color=MUTED)
    c.set_xticks(x); c.set_xticklabels(runs, fontsize=6.0); c.set_ylim(0, 5.9); c.set_ylabel("speed with 10 kg (m/s)")
    c.grid(axis="x", visible=False); c.legend(loc="upper center", ncol=2, fontsize=5.8, handlelength=1.0, columnspacing=0.8)
    c.set_title("(c) last five candidates", loc="left")
    save(fig, "fig_final")


# ------------------------------------------------------------------------------------------ 3. all models
def fig_models():
    # In the order in which the models were built: (name, top speed with 10 kg, unloaded, mean action std at the end of
    # training, realistic falls as a share, line of work). Official 40 rad/s wheel. Sources: model cards, scorecards,
    # and the stored noise of the checkpoints.
    M = [("Organizers' example", 1.00, 1.00, 0.496, None, "base"), ("First policy m5099", 3.06, None, 0.819, 30 / 35, "stage"),
         ("Field m1300", 3.96, 3.70, None, None, "stage"), ("Sprint m1998", 5.64, 6.53, 1.367, 11 / 105, "stage"),
         ("Robust m75", 5.16, 5.56, 1.295, 0.0, "stage"), ("Stride m150", 6.05, 6.92, 1.389, 31 / 105, "stage"),
         ("N-P3O", 4.13, 4.84, 1.247, 17 / 35, "con"), ("Agile m150", 4.79, 5.46, 1.194, 0.0, "stage"),
         ("FastTD3", 4.66, None, "n/c", None, "off"), ("FastSAC", 4.87, None, "n/c", None, "off"),
         ("CaT v11", 5.44, 6.20, 0.73, None, "con"), ("CaT v12", 5.00, 5.77, 0.66, None, "con"), ("CaT v13", 5.11, 5.86, 0.695, None, "con"),
         ("Richer critic m1300", 5.53, 5.78, 1.194, None, "critic"), ("Wide actor s3 *", 5.79, 6.53, 1.152, 12 / 35, "cap"),
         ("Wide, 50% pruned *", 5.54, 6.68, 1.169, 13 / 35, "cap"), ("Wide, 70% pruned *", 5.51, 6.36, 1.207, 19 / 35, "cap"),
         ("CaT v14", 5.22, 6.07, 0.283, None, "con"), ("Student, 1 teacher", 5.36, 5.54, 0.300, 3 / 105, "ts"),
         ("Student, 2 teachers", 5.42, 6.52, 0.25, 2 / 105, "ts"), ("RK policy, 3 teachers", 5.43, 6.52, 0.25, 1 / 105, "ts")]
    colr = dict({k: v[1] for k, v in TRACK.items()}, base=MUTED)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(WIDE, 3.15), sharey=True, gridspec_kw=dict(width_ratios=[2.3, 1, 1], wspace=0.08))
    y = np.arange(len(M))[::-1]
    for yy, (name, v10, v0, std, falls, k) in zip(y, M):
        last = yy == 0; col = colr[k]; alpha = "ff" if last else "99"
        a.barh(yy, v10, 0.66, color=col + alpha, ec=INK if last else "none", lw=0.9)
        a.text(v10 - 0.08, yy, f"{v10:.2f}", ha="right", va="center", fontsize=5.8, color="white")
        if v0: a.plot([v0, v0], [yy - 0.33, yy + 0.33], color=INK, lw=1.3)
        if std == "n/c": b.text(0.03, yy, "not comparable", va="center", fontsize=5.6, color=MUTED)
        elif std is not None:
            b.barh(yy, std, 0.66, color=col + alpha, ec=INK if last else "none", lw=0.9); b.text(std + 0.03, yy, f"{std:.2f}", va="center", fontsize=5.8)
        else: b.text(0.03, yy, "not logged", va="center", fontsize=5.6, color=MUTED)
        if falls is not None:
            c.barh(yy, 100 * falls, 0.66, color=col + alpha, ec=INK if last else "none", lw=0.9); c.text(100 * falls + 2, yy, f"{100 * falls:.0f}%", va="center", fontsize=5.8)
        else: c.text(2, yy, "not run", va="center", fontsize=5.6, color=MUTED)
    a.axvline(RIM, color=INK, ls="--", lw=0.8); a.text(RIM - 0.06, len(M) - 0.2, "wheel rim 3.44", fontsize=6.0, ha="right", va="bottom")
    a.axvline(BASELINE, color=MUTED, ls=":", lw=0.9); a.text(BASELINE + 0.06, len(M) - 0.2, "baseline 5.54", fontsize=6.0, color=MUTED, va="bottom", ha="left")
    a.set_yticks(y); a.set_yticklabels([m[0] for m in M], fontsize=6.2); a.set_xlim(0, 7.3); a.set_ylim(-0.6, len(M) + 0.3)
    a.set_xlabel("top speed with 10 kg (bar) and unloaded (tick), m/s"); a.grid(axis="y", visible=False)
    b.axvline(0.3, color=INK, ls="--", lw=0.8); b.text(0.33, len(M) - 0.2, "rule: under 0.3", fontsize=6.0, va="bottom")
    b.set_xlim(0, 1.75); b.set_xlabel("training noise (std)"); b.grid(axis="y", visible=False)
    c.set_xlim(0, 105); c.set_xlabel("realistic falls (%)"); c.grid(axis="y", visible=False)
    save(fig, "fig_models")


# ----------------------------------------------------------------------------------- 5. closed-loop study
def fig_stability():
    # Linearised policy-in-the-loop results of the stability studies (24 Nov - 2 Dec), 10 kg, nominal latency.
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(WIDE, 2.0), gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.15], wspace=0.42))
    S = {"first policy": (BLUE, "o", [(0, .944), (1, .920), (2, .927), (2.5, .972), (3, .989), (3.2, .995), (3.44, 1.008), (3.8, 1.014), (4, 1.010)]),
         "sprint m1600": (MUTED, "s", [(2, .978), (3, .964), (3.44, .983), (4, .987), (5, .988), (6, .990), (8, .987)]),
         "CaT v11": (ORANGE, "^", [(2, .929), (3, .940), (4, .969), (4.5, .986), (5, .990), (6, .975), (8, .951)]),
         "CaT v13": (PINK, "D", [(1, .925), (2, .925), (4, .969), (4.5, .981), (5, .994), (6, .985), (8, .942)])}
    for name, (col, m, pts) in S.items():
        a.plot(*zip(*pts), marker=m, color=col, ms=3.2, lw=1.1, label=name)
    a.axhline(1.0, color=INK, lw=0.8, ls="--"); a.text(7.9, 1.003, "unstable above", fontsize=6.0, ha="right")
    a.set_xlabel("forward request (m/s)"); a.set_ylabel("spectral radius of the closed loop")
    a.set_ylim(0.90, 1.03); a.legend(loc="lower right", handlelength=1.4, labelspacing=0.25)
    a.set_title("(a) policy and robot, linearised", loc="left")
    # Policy alone (robot state frozen): spectral radius of the action-history recurrence at 4-8 m/s requests.
    R = [("first policy", .96, .99, BLUE), ("sprint m1600", .975, .987, MUTED), ("CaT v11", 1.14, 1.39, ORANGE),
         ("CaT v12", 1.02, 1.06, ORANGE), ("CaT v13", 1.05, 1.18, ORANGE), ("FastTD3", .85, .95, PURPLE),
         ("FastSAC", 1.00, 1.07, PURPLE), ("mid teacher", .97, 1.016, PINK)]
    for i, (name, lo, hi, col) in enumerate(R):
        y = len(R) - 1 - i
        b.plot([lo, hi], [y, y], color=col, lw=5, solid_capstyle="butt")
    b.axvline(1.0, color=INK, lw=0.8, ls="--"); b.set_yticks(range(len(R))); b.set_yticklabels([r[0] for r in R][::-1])
    b.set_xlim(0.8, 1.45); b.set_xlabel("spectral radius, policy alone"); b.grid(axis="y", visible=False)
    b.set_title("(b) action-history loop", loc="left")
    # Forward-request limits of the stability studies: robust rolling in simulation (about 6 dB of gain margin,
    # 15-20 ms of delay margin) and the request advised for first hardware tests.
    Lm = [("first policy", 1.5, 1.5), ("CaT v11", 2.5, 2.25), ("CaT v12", 2.6, 2.0), ("CaT v13", 1.5, 2.0),
          ("FastTD3", 3.0, 2.25), ("FastSAC", 2.0, 2.0), ("wide s3", 2.25, 2.0), ("mid teacher", 3.25, 3.0)]
    y = np.arange(len(Lm))[::-1]
    c.barh(y + 0.19, [l[1] for l in Lm], 0.36, color=BLUE, label="simulation, robust")
    c.barh(y - 0.19, [l[2] for l in Lm], 0.36, color=ORANGE, label="hardware, first tests")
    c.axvline(RIM, color=INK, ls="--", lw=0.8); c.text(RIM + 0.06, 0.0, "rim\nspeed", fontsize=6.0, ha="left", va="center")
    c.set_yticks(y); c.set_yticklabels([l[0] for l in Lm]); c.set_xlim(0, 4.6); c.set_ylim(-0.6, len(Lm) + 1.1)
    c.set_xlabel("certified forward request (m/s)"); c.grid(axis="y", visible=False)
    c.legend(loc="upper left", ncol=1, handlelength=1.0, borderaxespad=0.0, labelspacing=0.15, fontsize=6.0)
    c.set_title("(c) certified rolling range", loc="left")
    save(fig, "fig_stability")


# ----------------------------------------------------------------------------- 6. distillation and noise
def fig_distill():
    # Speed held at a 6 m/s request (flat rows, 2 Dec) and the logged action noise of three runs.
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL - 0.6, 2.75), gridspec_kw=dict(height_ratios=[1.3, 1], hspace=0.62))
    runs = ["no teacher (ft_21)", "slope teacher (ts_8)", "slope teacher + two terms (ts_9)", "fast teacher (ts_12)",
            "fast teacher, wheel line 43 (ts_13)"]
    v10 = [4.69, 5.09, 5.11, 5.06, 5.18]; v0 = [4.93, 5.29, 5.29, 5.60, 5.52]
    y = np.arange(len(runs))[::-1]; h = 0.36
    a.barh(y + h / 2, v10, h, color=PINK, label="10 kg"); a.barh(y - h / 2, v0, h, color=PINK + "55", ec=PINK, lw=0.5, label="unloaded")
    for yy, p, q in zip(y, v10, v0):
        a.text(p + 0.05, yy + h / 2, f"{p:.2f}", va="center", fontsize=5.8); a.text(q + 0.05, yy - h / 2, f"{q:.2f}", va="center", fontsize=5.8)
    a.axvline(6.0, color=INK, ls="--", lw=0.8); a.text(6.05, 4.2, "target", fontsize=6.0, va="center")
    a.set_yticks(y); a.set_yticklabels(runs, fontsize=6.0); a.set_xlim(0, 6.9); a.set_xlabel("speed held at a 6 m/s request (m/s)")
    a.grid(axis="y", visible=False)
    a.text(0.12, y[0] + h / 2, "with 10 kg", va="center", fontsize=5.8, color="white")
    a.text(0.12, y[0] - h / 2, "unloaded", va="center", fontsize=5.8)
    a.set_title("(a) students under the noise rule", loc="left")
    b.plot([1, 150], [1.19, 1.22], color=MUTED, label="no ceiling")
    b.plot([1, 150], [0.30, 0.30], color=BLUE, label="cut to 0.3 at the start")
    b.plot([1, 26, 51, 76, 101, 150], [1.18, 0.91, 0.73, 0.43, 0.25, 0.25], color=PINK, marker="o", ms=2.6, label="ceiling falling to 0.25")
    b.set_xlabel("training iteration"); b.set_ylabel("mean action std"); b.set_ylim(0, 1.4); b.set_xlim(0, 152)
    b.legend(loc="center right", handlelength=1.4, fontsize=6.0); b.set_title("(b) training noise", loc="left")
    save(fig, "fig_distill")


# ---------------------------------------------------------------------------------------------- 9. CaT
def fig_cat():
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.05), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.5))
    # Share of training transitions that violate each constraint at the last iteration (run summaries).
    names = ["thigh torque, continuous", "hip torque, continuous", "calf torque, continuous", "wheel load",
             "calf target rate", "CoM support", "wheel torque, continuous", "body tilt", "calf speed", "wheel speed",
             "lateral acceleration", "calf position"]
    v1 = [61.4, 57.6, 48.2, 18.9, 13.4, 6.6, 3.4, 1.5, 1.2, 1.0, 0.3, 0.2]
    v3 = [50.4, 41.4, 36.5, 30.6, 12.0, 5.9, 4.3, 0.6, 1.5, 1.7, 0.6, 0.1]
    enforced = {"calf speed", "wheel speed", "calf position"}
    y = np.arange(len(names))[::-1]
    a.barh(y + 0.19, v1, 0.36, color=[ORANGE if n in enforced else MUTED + "88" for n in names])
    a.barh(y - 0.19, v3, 0.36, color=[ORANGE + "88" if n in enforced else MUTED + "44" for n in names], ec=MUTED, lw=0.3)
    a.set_yticks(y); a.set_yticklabels(names, fontsize=6.2); a.set_xlabel("share of training transitions in violation (%)")
    a.grid(axis="y", visible=False); a.set_xlim(0, 70)
    a.text(40, 4.2, "upper bar: CaT v11, lower: CaT v13\norange: enforced (terminates)\ngrey: monitored only", fontsize=6.2, va="center")
    a.set_title("(a) constraint violations", loc="left")
    kpi = HERE.parents[1] / "other_methods/cat/training_run/kpi.csv"
    if kpi.exists():
        rows = [r for r in csv.DictReader(open(kpi)) if r["surf_loaded_vx"]]
        it = [int(r["it"]) for r in rows]
        b.plot(it, [float(r["surf_empty_vx"]) for r in rows], color=ORANGE, lw=0.9, label="speed, unloaded robots")
        b.plot(it, [float(r["surf_loaded_vx"]) for r in rows], color=BLUE, lw=0.9, label="speed, robots with 10 kg or more")
        b.set_ylabel("mean forward speed (m/s)"); b.set_ylim(4.5, 6.0); b.set_xlabel("training iteration")
        b2 = b.twinx(); b2.plot(it, [100 * float(r["survival"]) for r in rows], color=MUTED, lw=0.8, ls=":")
        b2.set_ylim(80, 100); b2.set_ylabel("episodes survived (%), dotted"); b2.spines["right"].set_visible(True); b2.grid(False)
        b.axvline(2100, color=INK, lw=0.7, ls="--"); b.text(2104, 4.56, "shipped\ncheckpoint", fontsize=6.0)
        b.legend(loc="upper left", handlelength=1.2, fontsize=6.0)
    b.set_title("(b) CaT v13 training run", loc="left")
    save(fig, "fig_cat")


if __name__ == "__main__":
    fc, f180 = self_check()
    print(f"self-check passed: thigh loop Kp max {kp_max(J_LEG['thigh']):.0f} (one step of delay {kp_max(J_LEG['thigh'], 1):.0f}), "
          f"policy-loop crossover {fc:.2f} Hz, -180 deg at {f180:.2f} Hz")
    for f in (fig_tradeoff, fig_final, fig_models, fig_stability, fig_distill, fig_cat):
        f()
    print("wrote", sorted(p.name for p in OUT.glob("fig_*.pdf")))
