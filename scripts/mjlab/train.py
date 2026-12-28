#!/usr/bin/env python3
"""Train an xTerra locomotion policy (mjlab backend).

Two CLI modes:

**IsaacLab-parity mode** — activated by ``--task``; underscore flag names, so
the same command shape drives either backend::

    python scripts/mjlab/train.py \
        --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1 \
        --sim_dt 0.01 --decimation 2 --device cuda:3 --headless \
        --max_iterations 50000 --num_steps_per_env 24 --num_mini_batches 4 \
        --base_contact_termination true

**tyro mode** — positional task id, full mjlab config surface (underscore
style)::

    python scripts/mjlab/train.py xTerra-Mjlab-Velocity-Flat-Dhav1 \
        --agent.max_iterations 5000 --env.scene.num_envs 4096

Parity notes: mjlab training is always headless (``--headless`` is a no-op).
The estimator flags the HIM era carried (``--use_film``, ``--encoder_type``,
``--enc_hidden_dims``, ``--bootstrap_estimator``, ``--freeze_estimator``) are
gone with the HIM stack; training is stock PPO on a plain MLP actor-critic.
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2])) #so that the env resolves to the current pwd
                
import argparse
import dataclasses
import glob
import json
import math
import os
import re
import sys

# Log-root directory under ``logs/``. A legacy name (the HIM stack it was
# chosen for is gone; training is stock PPO) kept so banked run dirs, the
# launcher scripts and the README paths all keep resolving. See _launch.
_LOG_BACKEND_DIR = "him_rsl_rl"


def _str2bool(value: str) -> bool:
    s = str(value).strip().lower()
    if s in ("true", "1", "yes", "y", "t"):
        return True
    if s in ("false", "0", "no", "n", "f"):
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got {value!r}")


def _build_parity_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train an xTerra mjlab locomotion policy (IsaacLab-parity CLI)."
    )
    parser.add_argument("--num_envs", type=int, default=None,
                        help="Number of parallel envs (default 4096, matching the "
                             "IsaacLab scene default; the raw mjlab cfg default is 1).")
    parser.add_argument("--task", type=str, required=True,
                        help="mjlab task ID (e.g. "
                             "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1).")
    parser.add_argument("--agent", type=str, default="him_rsl_rl_cfg",
                        choices={"him_rsl_rl_cfg", "rsl_rl_cfg"},
                        help="Accepted for CLI parity; ignored — the mjlab registry "
                             "binds the agent cfg to the task id.")
    parser.add_argument("--seed", type=int, default=None, help="Environment seed.")
    parser.add_argument("--training_stage", choices=("rolling", "robust", "field", "sprint", "stride", "sprint_dr", "polish", "polish_dr", "agile"),
                        default="robust", help="Staged learning preset; preserves checkpoint widths.")
    parser.add_argument("--constraints", choices=("np3o",), default=None,
                        help="np3o: leg joint position, speed and torque limits as N-P3O constraints "
                             "(xterra_loco/mjlab/rl/np3o.py) on top of the stage's rewards. Training only.")
    parser.add_argument("--max_iterations", type=int, default=None,
                        help="Override agent max_iterations.")
    parser.add_argument("--save_interval", type=int, default=None,
                        help="Save a checkpoint every N iterations (default 100).")
    parser.add_argument("--sim_dt", type=float, default=None,
                        help="Override physics step-size (s). Benchmarking knob; "
                             "keep --sim_dt * --decimation = control period (0.02s).")
    parser.add_argument("--decimation", type=int, default=None,
                        help="Override control decimation (physics substeps per "
                             "control step). Benchmarking knob; see --sim_dt.")
    parser.add_argument("--num_learning_epochs", type=int, default=None,
                        help="Override PPO num_learning_epochs (benchmarking knob).")
    parser.add_argument("--num_mini_batches", type=int, default=None,
                        help="Override PPO num_mini_batches (benchmarking knob).")
    parser.add_argument("--num_steps_per_env", type=int, default=None,
                        help="Override rollout length per env.")
    parser.add_argument("--learning_rate", type=float, default=None,
                        help="Override PPO learning_rate (benchmarking/sweep knob).")
    parser.add_argument("--clip_param", type=float, default=None,
                        help="Override PPO clip_param (benchmarking/sweep knob).")
    parser.add_argument("--entropy_coef", type=float, default=None,
                        help="Override PPO entropy_coef (benchmarking/sweep knob).")
    parser.add_argument("--max_std", type=float, default=None,
                        help="Cap on the action noise std (default 4.0). A warm start whose std is "
                             "above it is clamped at load; the 2026-11-19 probe found leg std near 1.0.")
    parser.add_argument("--max_std_fall", type=int, default=None, metavar="N",
                        help="With --max_std: do not cut the noise at the load. The ceiling falls from the "
                             "model's largest noise value to --max_std over the first N iterations (the same "
                             "ratio each iteration), then holds. Plain PPO only.")
    parser.add_argument("--gamma", type=float, default=None,
                        help="Override PPO discount factor gamma (benchmarking/sweep knob).")
    parser.add_argument("--lam", type=float, default=None,
                        help="Override PPO GAE lambda (benchmarking/sweep knob).")
    parser.add_argument("--desired_kl", type=float, default=None,
                        help="Override PPO desired_kl (benchmarking/sweep knob).")
    parser.add_argument("--max_grad_norm", type=float, default=None,
                        help="Override PPO max_grad_norm (benchmarking/sweep knob).")
    parser.add_argument("--value_loss_coef", type=float, default=None,
                        help="Override PPO value_loss_coef (benchmarking/sweep knob).")
    parser.add_argument("--terrain_seed", type=int, help="Terrain layout seed (defaults to --seed).")
    parser.add_argument("--episode_actuator_lag", action="store_true",
                        help="Draw each delayed group's lag on reset and hold it for that episode.")
    parser.add_argument("--omni_lane_fraction", type=float, default=None,
                        help="Share of episodes given sideways, turning and mixed low-speed commands "
                             "(the agile stage sets 0.30; 0 switches the lane off).")
    parser.add_argument("--omni_vy", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                        help="Sideways requests of the omni lane, m/s (the agile stage sets 0.2 0.5). Side-steps "
                             "faster than HI are never asked alone in training; HI may not pass the declared range.")
    parser.add_argument("--wheel_top_speed", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                        help="Real top speed of the wheels, rad/s, drawn per robot and episode (hardware change "
                             "of 2026-12-03: 33 35). The band is lowered from the official 40 over "
                             "--wheel_top_speed_fall iterations and then held.")
    parser.add_argument("--wheel_top_speed_fall", type=int, default=300,
                        help="Iterations over which --wheel_top_speed is lowered from 40 rad/s (0: at once).")
    parser.add_argument("--ramp_fraction", type=float, default=None,
                        help="With --warm_start or a resume: put this share of the robots on smooth "
                             "15-25 deg slopes (organizers' slope tests; 0.15 is the first value to try).")
    parser.add_argument("--linear_tracking_tail", action="store_true",
                        help="Retain negative forward tracking above the kernel's error scale.")
    parser.add_argument("--max_delay", type=int, default=None,
                        help="Override the delayed-PD actuator max action delay (in "
                             "physics steps) for every delayed actuator group. "
                             "min lag is forced to 0. Omit to use the asset default.")
    parser.add_argument("--base_contact_termination", type=_str2bool, default=None,
                        metavar="true|false",
                        help="Override base/trunk-contact termination. true = a trunk "
                             "contact ends the episode and fires termination_penalty; "
                             "false = disable it. Omit to use the task default "
                             "(minimal envs: enabled).")
    parser.add_argument("--fall_penalty", type=float, default=None,
                        help="Override the fall penalty weight (negative). "
                             "Multiplied by the 0.02 s step per fall.")
    parser.add_argument("--reward_weight", action="append", default=[], metavar="NAME=W",
                        help="Override one reward's weight after the stage is applied; repeatable. "
                             "W=0 switches it off, e.g. --reward_weight torque_headroom=0.")
    parser.add_argument("--reward_param", action="append", default=[], metavar="NAME.KEY=VALUE",
                        help="Override one number in a reward's settings after the stage is applied; "
                             "repeatable, e.g. --reward_param sprint_lift.good_air_s=0.12.")
    parser.add_argument("--stride_wheels", action="store_true",
                        help="Charge wheel speed from 43 rad/s instead of 39, as the stride stage does, in any stage.")
    parser.add_argument("--fast_from", type=float, default=None, metavar="V",
                        help="Forward request [m/s] from which --fast_teacher and --fast_off apply.")
    parser.add_argument("--fast_teacher", type=str, default=None, metavar="POLICY.pt",
                        help="With --anchor_coef and --fast_from V: samples whose forward request is V m/s or more "
                             "are pulled toward this frozen deploy-actor checkpoint (a sprint policy); all other "
                             "samples keep the donor or the --distill_from teacher as their target.")
    parser.add_argument("--fast_off", action="append", default=[], metavar="NAME",
                        help="With --fast_from V: this reward term is unchanged up to V - 0.2 m/s of forward "
                             "command and off from V on; repeatable, e.g. --fast_off torque_headroom.")
    parser.add_argument("--fast_speed", type=float, default=None, metavar="S",
                        help="With --fast_from V: --fast_teacher and --fast_off apply only once the robot itself "
                             "runs at S m/s or more, so a launch toward a fast request is trained like slow driving "
                             "(a --fast_off term is whole below S - 1 m/s and off from S).")
    parser.add_argument("--mid_teacher", type=str, default=None, metavar="POLICY.pt",
                        help="With --anchor_coef, --mid_from V and --mid_speed S: a third frozen deploy-actor "
                             "checkpoint. It labels forward requests of V m/s or more while the robot runs at S m/s "
                             "or more, wherever --fast_teacher does not; e.g. a policy trained on the slower wheel.")
    parser.add_argument("--mid_from", type=float, default=None, metavar="V", help="See --mid_teacher.")
    parser.add_argument("--mid_speed", type=float, default=None, metavar="S", help="See --mid_teacher.")
    parser.add_argument("--bench_motor_fraction", type=float, default=None,
                        help="Share of the robots (0-1) whose leg motors follow the bench-measured torque-speed "
                             "curve each episode, braking mirrored; the rest keep the official curve.")
    parser.add_argument("--anchor_coef", type=float, default=None,
                        help="With --warm_start: add this weight x KL(policy || frozen donor policy) to the PPO "
                             "loss, so a fine-tune stays near its start (0.02 in the 2026-11-25 guide).")
    parser.add_argument("--anchor_fade", action="store_true",
                        help="With --anchor_coef: let the weight fall linearly to zero over the run.")
    parser.add_argument("--teacher", action="store_true",
                        help="Train a teacher instead of the deploy actor: the usual actor network plus a larger "
                             "residual network that also reads the critic's observations (xterra_loco/mjlab/rl/teacher.py). "
                             "A warm start from a deploy checkpoint starts it as exactly that policy. Its checkpoints "
                             "are for --distill_from; the scoring tools cannot run them.")
    parser.add_argument("--teacher_size", type=str, default=None, metavar="WIDTHxBLOCKS",
                        help="With --teacher: width and number of residual blocks of the teacher's new network. "
                             "Default 512x2 (2.5 M weights, fits an 8 GB GPU); 1024x4 has 17.6 M and wants a larger GPU.")
    parser.add_argument("--actor_hidden_dims", type=int, nargs="+", default=None,
                        help="Hidden layer sizes of the deploy actor (default 512 256 128), e.g. 1024 512 256. Still a "
                             "plain MLP: scoring, viewers and export read the sizes from the checkpoint. A warm start "
                             "from a narrower checkpoint with as many layers starts as exactly that policy.")
    parser.add_argument("--distill_from", type=str, default=None, metavar="TEACHER.pt",
                        help="With --anchor_coef: pull the policy toward this frozen teacher checkpoint instead of "
                             "toward the warm-start policy (on-policy distillation: the student drives, the teacher "
                             "is asked on the student's states). A path or a quoted glob; the newest match is used. "
                             "A deploy-actor checkpoint of this run's network works too: a fine-tune of a pulled "
                             "run then keeps that run's frozen policy as its target.")
    parser.add_argument("--critic_warmup", type=int, default=None,
                        help="With --warm_start: train only the critic for the first N iterations.")
    parser.add_argument("--experiment_name", type=str, default=None,
                        help="Override agent experiment_name (log folder).")
    parser.add_argument("--run_name", type=str, default=None,
                        help="Suffix for the run directory name.")
    parser.add_argument("--warm_start_keep_cap", action="store_true",
                        help="With --warm_start: start the speed curriculum at the "
                             "donor checkpoint's cap instead of its floor, and the "
                             "terrain levels at the donor's (or spread over all rows "
                             "if the donor saved none).")
    parser.add_argument("--warm_start", type=str, default=None,
                        metavar="checkpoint.pt",
                        help="Start from another run's actor+critic weights, with "
                             "a fresh optimizer, iteration counter and curriculum. "
                             "Use this to train in stages: converge something easy, "
                             "then raise one difficulty at a time. Differs from "
                             "--resume, which continues the SAME run and restores "
                             "the optimizer and iteration count too. Requires "
                             "identical obs and action widths.")
    parser.add_argument("--resume", type=_str2bool, default=None,
                        metavar="true|false", help="Resume from a checkpoint.")
    parser.add_argument("--load_run", type=str, default=None,
                        help="Run directory to resume from (with --resume true).")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Checkpoint file to resume from (with --resume true).")
    parser.add_argument("--logger", type=str, default=None,
                        choices=["wandb", "tensorboard"],
                        help="Override the agent logger backend.")
    parser.add_argument("--log_project_name", type=str, default=None,
                        help="Override the wandb project name.")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Compute device: cuda:N, cuda, or cpu.")
    parser.add_argument("--headless", action="store_true", default=False,
                        help="Accepted for CLI parity; mjlab training is always headless.")
    parser.add_argument("--viz_env", type=int, default=0,
                        help="Env the --viz window opens on.")
    parser.add_argument("--viz", action="store_true", default=False,
                        help="Open a live MuJoCo window onto the training envs. "
                             "Read-only; closing it does not stop training.")
    parser.add_argument("--distributed", action="store_true", default=False,
                        help="Multi-GPU training (torchrunx).")
    parser.add_argument("--distributed_gpu_ids", "--distributed-gpu-ids", type=str,
                        default=None,
                        help="Comma-separated physical GPU IDs for --distributed "
                             "(e.g. 2,3). Omit to use all visible GPUs.")
    return parser


def _parse_device(args: argparse.Namespace):
    """Map IsaacLab --device / --distributed flags to mjlab gpu_ids."""
    if args.distributed:
        if args.distributed_gpu_ids:
            return [int(x) for x in args.distributed_gpu_ids.split(",") if x.strip()]
        return "all"
    dev = (args.device or "cuda:0").strip().lower()
    if dev == "cpu":
        return None
    if dev == "cuda":
        return [0]
    if dev.startswith("cuda:"):
        return [int(dev.split(":", 1)[1])]
    raise SystemExit(f"[ERROR] unrecognized --device {args.device!r} (cuda:N | cuda | cpu)")


def _apply_max_delay(env_cfg, max_delay: int | None) -> None:
    """Force every delayed actuator group's lag range to [0, --max_delay]."""
    if max_delay is None:
        return
    n_set = 0
    for entity in (env_cfg.scene.entities or {}).values():
        articulation = getattr(entity, "articulation", None)
        actuators = getattr(articulation, "actuators", None)
        if not actuators:
            continue
        new_actuators = []
        for act in actuators:
            if hasattr(act, "delay_min_lag") and hasattr(act, "delay_max_lag"):
                try:
                    act.delay_min_lag = 0
                    act.delay_max_lag = max_delay
                except dataclasses.FrozenInstanceError:
                    act = dataclasses.replace(
                        act, delay_min_lag=0, delay_max_lag=max_delay
                    )
                n_set += 1
            new_actuators.append(act)
        try:
            articulation.actuators = tuple(new_actuators)
        except dataclasses.FrozenInstanceError:
            pass  # actuators were mutated in place above
    print(f"[INFO][benchmark] actuator delay override: min_lag=0, "
          f"max_lag={max_delay} steps ({n_set} delayed actuator group(s))")


def _set_reward_weight(term, weight: float) -> None:
    """--reward_weight: keep the stage's weighted limit (cap x |weight|) on capped terms.
    A term registered at weight 0 keeps its raw cap, which was chosen for its shape."""
    if term.weight and weight and "capped_func" in term.params:
        term.params["cap"] *= abs(term.weight) / abs(weight)
    term.weight = weight


def _switch_off_above(rewards, name: str, speed: float | None, robot_speed: float | None = None) -> None:
    """--fast_off NAME with --fast_from V: the term keeps its value while the forward command is
    V - 0.2 m/s or less and is off from V on. It uses the stage's own fade for leg penalties
    (rewards.faded_above_speed), which reads the smoothed command and keeps a term on while the
    robot itself is slower than 1.5 m/s, so a launch from rest is charged as before. With
    --fast_speed S the term stays whole up to S - 1 m/s of the robot's own speed and is off from S."""
    from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

    if speed is None or name not in rewards or "term_func" in rewards[name].params:
        raise SystemExit(f"[ERROR] --fast_off {name}: needs --fast_from V and NAME one of "
                         f"{sorted(k for k, t in rewards.items() if 'term_func' not in t.params)} "
                         "(a term the stage already fades with speed cannot take a second fade).")
    term = rewards[name]
    rewards[name] = dataclasses.replace(term, func=xr.faded_above_speed, params={
        **term.params, "term_func": term.func, "fade_command": "twist",
        "fade_start": speed - 0.2, "fade_end": speed, "fade_floor": 0.0,
        **({} if robot_speed is None else {"fade_speed": robot_speed - 1.0})})


def _set_reward_param(rewards, item: str) -> None:
    """--reward_param NAME.KEY=VALUE: KEY must be a setting the term already has, or an
    argument of its function (of the wrapped one for capped or speed-faded terms), so a
    typo stops the launch instead of training the unchanged reward."""
    import inspect

    target, _, value = item.partition("=")
    name, _, key = target.partition(".")
    if name not in rewards or not key or not value:
        raise SystemExit(f"[ERROR] --reward_param {item}: expected NAME.KEY=VALUE with NAME one of {sorted(rewards)}.")
    params = rewards[name].params
    funcs = [rewards[name].func, params.get("capped_func"), params.get("term_func")]
    known = set(params) | {k for f in funcs if f is not None for k in inspect.signature(f).parameters}
    number = float(value)
    if key not in known or not math.isfinite(number):
        raise SystemExit(f"[ERROR] --reward_param {item}: {name} has no setting {key!r} (it has "
                         f"{sorted(known - {'env', 'term_params'})}), or the value is not a finite number.")
    params[key] = number


def _assert_runtime_invariants(env_cfg, agent_cfg) -> None:
    """Fail fast on configurations our custom runners cannot honor.

    * ``auto_reset`` must stay True: the rsl-rl learn loop assumes
      ``env.step`` returns post-reset observations for done envs and has no
      manual-reset path.
    * ``clip_actions`` deviates from the parity contract (deploy applies
      per-joint clips from the descriptor, not a global box) — warn loudly.

    Also logs the resolved dependency line so run logs pin the physics
    substrate a checkpoint was trained on.
    """
    if getattr(env_cfg, "auto_reset", True) is not True:
        raise SystemExit(
            "[ERROR] auto_reset=False is unsupported: the rsl-rl runner "
            "assumes in-step resets (no manual reset path)."
        )
    clip = getattr(agent_cfg, "clip_actions", None)
    if clip is not None:
        print(f"[WARN] clip_actions={clip}: deploy applies per-joint clips "
              "from deploy.yaml, NOT this global box — sim and robot will "
              "differ unless the controller mirrors it.")
    import importlib.metadata as _md

    vers = {}
    for p in ("mjlab", "mujoco-warp", "warp-lang", "rsl-rl-lib"):
        try:
            vers[p] = _md.version(p)
        except _md.PackageNotFoundError:
            vers[p] = "unknown"  # source/PYTHONPATH installs have no dist
    print("[INFO] substrate: " + ", ".join(f"{k}={v}" for k, v in vers.items()))


def _sync_contact_sensor_history(env_cfg) -> None:
    """Contact-sensor history must cover the decimation window.

    Sensor ``history_length`` counts PHYSICS SUBSTEPS; with decimation > 1 a
    brief contact can appear and vanish inside the substep loop, so a shorter
    history silently misses transients for soft_landing / feet_slide / contact
    terminations. Task cfgs size theirs from the default decimation, so a CLI
    ``--sim_dt``/``--decimation`` override needs them re-raised. Only sensors
    with history ALREADY ENABLED are raised (one configured without history,
    e.g. ``front_limb_touch``, is an instantaneous current-contact gate), and
    longer-than-window histories are never shrunk.
    """
    from mjlab.sensor import ContactSensorCfg

    dec = int(env_cfg.decimation)
    for sensor in env_cfg.scene.sensors or ():
        if isinstance(sensor, ContactSensorCfg):
            hist = getattr(sensor, "history_length", None) or 0
            if 0 < hist < dec:
                print(f"[INFO] sensor {sensor.name!r}: history_length "
                      f"{hist} -> {dec} (decimation window)")
                sensor.history_length = dec


def _apply_base_contact_termination(env_cfg, val: bool | None) -> None:
    """Enable/disable the base (trunk) contact termination.

    ``true`` ensures the ``base_contact`` term is active (adding it from the
    trunk contact sensor if the task disabled it); ``false`` removes it. No-op
    when the flag is omitted or the task has no trunk sensor to build it from.
    """
    if val is None:
        return
    terms = env_cfg.terminations
    if val:
        if "base_contact" not in terms:
            has_trunk = any(
                s.name == "trunk_ground_touch" for s in env_cfg.scene.sensors or ()
            )
            if not has_trunk:
                print("[INFO] --base_contact_termination ignored: task has no "
                      "base_contact termination or trunk_ground_touch sensor")
                return
            from mjlab.managers import TerminationTermCfg
            from mjlab.tasks.velocity import mdp

            terms["base_contact"] = TerminationTermCfg(
                func=mdp.illegal_contact,
                params={"sensor_name": "trunk_ground_touch", "force_threshold": 1.0},
            )
    else:
        terms.pop("base_contact", None)
    print(f"[INFO] base_contact termination = {'ENABLED' if val else 'DISABLED'} "
          "(--base_contact_termination)")


def _launch(task_id: str, cfg) -> None:
    """mjlab's ``launch_training`` with the xTerra log-root convention.

    mjlab hardcodes ``logs/rsl_rl`` as the log root; xTerra runs go under
    ``logs/him_rsl_rl`` instead::

        logs/him_rsl_rl/mjlab/<robot>/<env>/<run>/

    The ``him_`` prefix is now only a legacy directory name — the HIM stack is
    gone and training is stock PPO. It is kept so banked runs, the launcher
    scripts (``scripts/train_hs_dhav1w.sh``) and the README paths all keep
    resolving; renaming it would orphan every existing run dir.

    Body otherwise verbatim from ``mjlab.scripts.train.launch_training``;
    ``run_train`` derives its resume search root from ``log_dir.parent``, so
    ``--resume``/``--load_run`` follow the new root automatically.
    """
    # Checked here, after all mutations and for both CLI paths (parity argparse
    # and tyro) — the single choke point before workers.
    _assert_runtime_invariants(cfg.env, cfg.agent)

    import logging
    from datetime import datetime
    from pathlib import Path

    from mjlab.scripts.train import run_train
    from mjlab.tasks.registry import load_runner_cls
    from mjlab.utils.gpu import select_gpus

    load_runner_cls(task_id)  # fail fast on an unregistered task
    # Log layout: <backend>/<robot>/<env>/<run>. experiment_name is robot-only,
    # so the env is split out of the task_id
    # (xTerra-Mjlab-Velocity-<ENV>-...-<ROBOT>[-Minimal]). ``--resume``/
    # ``--load_run`` search log_dir.parent (run_train), so this also scopes
    # resume to the same robot+env.
    #
    # Exception — a ``PhaseN`` variant names its own bucket:
    # ``...-HighSpeed-Dhav1w-Phase1`` logs to ``dhav1w/phase1``, not
    # ``dhav1w/flat``, because a phase's identity is the curriculum stage, not
    # the terrain it sits on. Every other variant (``Minimal``, …) keeps the
    # terrain bucket.
    backend = _LOG_BACKEND_DIR
    exp_parts = str(cfg.agent.experiment_name).split("/")
    backend_seg = exp_parts[0] if len(exp_parts) > 1 else "mjlab"
    robot_seg = exp_parts[-1].split("_")[0]
    toks = task_id.split("-")
    env_seg = None
    if len(toks) > 3 and toks[2].lower() == "velocity":
        variant = toks[-1].lower()
        env_seg = variant if re.fullmatch(r"phase\d+", variant) else toks[3].lower()
    # Agent-launched runs get their own bucket (XTERRA_LOG_BUCKET, e.g.
    # "agent/phase3") so autonomous runs never mix with hand-launched ones.
    bucket = os.environ.get("XTERRA_LOG_BUCKET", "").strip().strip("/")
    if bucket:
        env_seg = bucket
    if env_seg:
        log_root_path = Path("logs") / backend / backend_seg / robot_seg / env_seg
    else:
        # Unrecognized task_id shape — fall back to the old flat layout.
        log_root_path = Path("logs") / backend / cfg.agent.experiment_name
    log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if cfg.agent.run_name:
        log_dir_name += f"_{cfg.agent.run_name}"
    log_dir = log_root_path / log_dir_name

    selected_gpus, num_gpus = select_gpus(cfg.gpu_ids)
    if selected_gpus is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected_gpus))
    os.environ["MUJOCO_GL"] = "egl"

    if num_gpus <= 1:
        run_train(task_id, cfg, log_dir)
    else:
        import torchrunx

        logging.basicConfig(level=logging.INFO)
        if "TORCHRUNX_LOG_DIR" not in os.environ:
            if cfg.torchrunx_log_dir is not None:
                os.environ["TORCHRUNX_LOG_DIR"] = cfg.torchrunx_log_dir
            else:
                os.environ["TORCHRUNX_LOG_DIR"] = str(log_dir / "torchrunx")
        print(f"[INFO] Launching training with {num_gpus} GPUs", flush=True)
        torchrunx.Launcher(
            hostnames=["localhost"],
            workers_per_host=num_gpus,
            backend=None,  # Let rsl_rl handle process group initialization.
            copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY + ("MUJOCO*",),
        ).run(run_train, task_id, cfg, log_dir)


def _parity_main(argv: list[str]) -> None:
    args = _build_parity_parser().parse_args(argv)

    if args.viz:
        if args.distributed:
            raise SystemExit("[ERROR] --viz supports a single GPU, not --distributed.")
        # Read by the runner. The rest must be set before mujoco is imported:
        # the passive viewer can close itself after a few seconds under Wayland.
        os.environ["XTERRA_VIZ"] = "1"
        os.environ["XTERRA_VIZ_ENV"] = str(args.viz_env)
        os.environ["PYGLFW_LIBRARY_VARIANT"] = "x11"
        os.environ.pop("WAYLAND_DISPLAY", None)

    import mjlab.tasks  # noqa: F401 — register built-in MJLab tasks
    import xterra_loco.mjlab.tasks  # noqa: F401 — register xTerra tasks

    from mjlab.scripts.train import TrainConfig
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

    if args.task not in list_tasks():
        matches = [t for t in list_tasks() if args.task.lower() in t.lower()]
        hint = f" Did you mean: {matches}?" if matches else ""
        raise SystemExit(f"[ERROR] unknown task {args.task!r}.{hint}")

    env_cfg = load_env_cfg(args.task)
    agent_cfg = load_rl_cfg(args.task)
    if args.training_stage != "robust":
        # Stage presets reshape the high-speed task only.
        if "HighSpeed" not in args.task:
            raise SystemExit(f"[ERROR] --training_stage {args.training_stage} needs a HighSpeed task.")
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import configure_training_stage
        configure_training_stage(env_cfg, args.training_stage)
    if args.constraints == "np3o":
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import add_constraint_costs
        add_constraint_costs(env_cfg)
        agent_cfg.algorithm.class_name = "xterra_loco.mjlab.rl.np3o:NP3O"

    # ---- env overrides ----
    env_cfg.scene.num_envs = args.num_envs if args.num_envs is not None else 4096
    if args.seed is not None:
        agent_cfg.seed = args.seed
    terrain_seed = args.terrain_seed if args.terrain_seed is not None else args.seed
    terrain = getattr(env_cfg.scene, "terrain", None)
    if terrain_seed is not None and getattr(terrain, "terrain_generator", None) is not None:
        terrain.terrain_generator.seed = terrain_seed
    if args.sim_dt is not None or args.decimation is not None:
        new_dt = args.sim_dt if args.sim_dt is not None else env_cfg.sim.mujoco.timestep
        new_dec = args.decimation if args.decimation is not None else env_cfg.decimation
        env_cfg.sim.mujoco.timestep = new_dt
        env_cfg.decimation = new_dec
        period = new_dt * new_dec
        print(f"[INFO][benchmark] sim.dt={new_dt}, decimation={new_dec}, "
              f"control period={period:.4f}s")
        if abs(period - 0.02) > 1e-9:
            print(f"[WARN] control period {period:.4f}s != 0.02s — the policy rate "
                  "differs from the deployment assumption.")
    if args.fall_penalty is not None:
        if "fall_penalty" not in env_cfg.rewards:
            raise SystemExit(f"[ERROR] --fall_penalty: {args.task} has no fall penalty.")
        env_cfg.rewards["fall_penalty"].weight = args.fall_penalty
    for item in args.reward_weight:
        name, _, w = item.partition("=")
        if name not in env_cfg.rewards or not w:
            raise SystemExit(f"[ERROR] --reward_weight {item}: expected NAME=W with NAME one of "
                             f"{sorted(env_cfg.rewards)}.")
        weight = float(w)
        if not math.isfinite(weight):
            raise SystemExit(f"--reward_weight {name} needs a finite weight")
        _set_reward_weight(env_cfg.rewards[name], weight)
    for item in args.reward_param:
        _set_reward_param(env_cfg.rewards, item)
    for name in args.fast_off:
        _switch_off_above(env_cfg.rewards, name, args.fast_from, args.fast_speed)
    if args.stride_wheels:
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import _configure_stride
        _configure_stride(env_cfg)
    if args.linear_tracking_tail:
        linear = env_cfg.rewards["track_lin_vel_x_lin"]
        if not linear.weight or "cap" not in linear.params:
            raise SystemExit("--linear_tracking_tail requires the capped forward-tracking reward")
        linear.params.update(allow_negative=True, cap=10.0 / abs(linear.weight))
    if args.omni_lane_fraction is not None:
        twist = env_cfg.commands["twist"]
        remaining = 1.0 - (twist.rel_sprint_envs + twist.rel_dash_envs)
        if not 0.0 <= args.omni_lane_fraction <= remaining:
            raise SystemExit(f"--omni_lane_fraction must be between 0 and {remaining:g} for this stage")
        twist.rel_omni_envs = args.omni_lane_fraction
    if args.omni_vy is not None:
        twist = env_cfg.commands["twist"]
        low, high = args.omni_vy
        if not twist.rel_omni_envs or not 0.0 < low <= high <= twist.ranges.lin_vel_y[1]:
            raise SystemExit(f"[ERROR] --omni_vy needs a stage with an omni lane and 0 < LO <= HI <= "
                             f"{twist.ranges.lin_vel_y[1]:g} (the declared sideways range).")
        twist.omni_vy = (low, high)
        print(f"[INFO] omni lane: sideways requests of {low:g} to {high:g} m/s")
    if args.ramp_fraction is not None:
        # From scratch the new column's spread over all rows would apply to every column.
        if not 0.0 < args.ramp_fraction < 1.0 or not (args.warm_start or args.resume):
            raise SystemExit("[ERROR] --ramp_fraction must be between 0 and 1 and needs --warm_start or a resume.")
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import add_ramps
        add_ramps(env_cfg, args.ramp_fraction)
    if args.bench_motor_fraction is not None:
        if args.constraints or not 0.0 <= args.bench_motor_fraction <= 1.0:
            raise SystemExit("--bench_motor_fraction must be between 0 and 1 and cannot be used with --constraints")
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import add_bench_leg_motors
        add_bench_leg_motors(env_cfg, args.bench_motor_fraction)
    _apply_max_delay(env_cfg, args.max_delay)
    if args.episode_actuator_lag:
        period = 1 + math.ceil(env_cfg.episode_length_s / env_cfg.sim.mujoco.timestep)
        robot = env_cfg.scene.entities["robot"]
        actuators = tuple(dataclasses.replace(a, delay_update_period=period, delay_per_env_phase=False)
                          if a.delay_max_lag > 0 else a for a in robot.articulation.actuators)
        robot.articulation = dataclasses.replace(robot.articulation, actuators=actuators)
    _apply_base_contact_termination(env_cfg, args.base_contact_termination)
    _sync_contact_sensor_history(env_cfg)

    # ---- agent overrides ----
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations
    if args.save_interval is not None:
        agent_cfg.save_interval = args.save_interval
    if args.num_steps_per_env is not None:
        agent_cfg.num_steps_per_env = args.num_steps_per_env
    if args.wheel_top_speed is not None:   # here, because the fall is counted in steps of the final iteration length
        from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import WHEEL_MAX_SPEED
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import add_wheel_top_speed
        low, high = args.wheel_top_speed
        if not 0.0 < low <= high <= WHEEL_MAX_SPEED or args.wheel_top_speed_fall < 0:
            raise SystemExit(f"[ERROR] --wheel_top_speed needs 0 < LO <= HI <= {WHEEL_MAX_SPEED:g} rad/s "
                             "and --wheel_top_speed_fall of 0 or more.")
        add_wheel_top_speed(env_cfg, low, high, args.wheel_top_speed_fall * agent_cfg.num_steps_per_env)
        print(f"[INFO] wheels: real top speed lowered from {WHEEL_MAX_SPEED:g} to {low:g}-{high:g} rad/s "
              f"over {args.wheel_top_speed_fall} iterations")
    if args.num_learning_epochs is not None:
        agent_cfg.algorithm.num_learning_epochs = args.num_learning_epochs
    if args.num_mini_batches is not None:
        agent_cfg.algorithm.num_mini_batches = args.num_mini_batches
    if args.learning_rate is not None:
        agent_cfg.algorithm.learning_rate = args.learning_rate
    elif args.warm_start or args.resume:
        # A warm start gets a fresh Adam, whose first steps move EVERY weight by
        # about the learning rate whatever the gradient. At 1e-3 that damaged the
        # donor in one update (sprint_v2_check model_0 fell at standstill;
        # capcheck_tol012 model_0 no longer tracked 3 m/s). Start at the adaptive
        # schedule's floor; it raises the rate itself while KL stays small.
        # A resume restores Adam, but PPO's adaptive schedule overwrites its rate
        # with the config value (1e-3) on the first mini-batch: sprint_v2's resume
        # at 1200 jumped weights by 0.007 and self_contact 0.02 -> 0.65.
        agent_cfg.algorithm.learning_rate = 1e-5
        print(f"[INFO] {'warm start' if args.warm_start else 'resume'}: "
              "initial learning rate 1e-5 (adaptive schedule raises it)")
    if args.clip_param is not None:
        agent_cfg.algorithm.clip_param = args.clip_param
    if args.entropy_coef is not None:
        agent_cfg.algorithm.entropy_coef = args.entropy_coef
    if args.max_std_fall is not None:
        if args.max_std is None or args.max_std_fall < 1 or args.constraints:
            raise SystemExit("[ERROR] --max_std_fall N needs --max_std, N of 1 or more, and plain PPO (no --constraints).")
        os.environ["XTERRA_STD_FALL"] = f"{args.max_std},{args.max_std_fall}"   # the runner lowers the ceiling itself
    elif args.max_std is not None:
        agent_cfg.actor.distribution_cfg["std_range"] = (1e-6, args.max_std)
    if args.teacher:
        from xterra_loco.mjlab.rl.teacher import TEACHER_OBS
        agent_cfg.actor.class_name = "xterra_loco.mjlab.rl.teacher:TeacherModel"
        agent_cfg.obs_groups = {**agent_cfg.obs_groups, "actor": TEACHER_OBS}
    if args.teacher_size:
        from xterra_loco.mjlab.rl.teacher import parse_size
        try:
            parse_size(args.teacher_size)
        except ValueError:
            raise SystemExit(f"[ERROR] --teacher_size wants WIDTHxBLOCKS, e.g. 1024x4, not {args.teacher_size!r}.") from None
        if not args.teacher:
            raise SystemExit("[ERROR] --teacher_size needs --teacher (a student reads the size from the teacher's checkpoint).")
        os.environ["XTERRA_TEACHER_SIZE"] = args.teacher_size
    if args.actor_hidden_dims:
        if args.teacher:
            raise SystemExit("[ERROR] --actor_hidden_dims sizes the deploy actor; a teacher keeps its donor's sizes.")
        agent_cfg.actor.hidden_dims = tuple(args.actor_hidden_dims)
        agent_cfg.actor.class_name = "xterra_loco.mjlab.rl.teacher:WideActor"
    if args.gamma is not None:
        agent_cfg.algorithm.gamma = args.gamma
    if args.lam is not None:
        agent_cfg.algorithm.lam = args.lam
    if args.desired_kl is not None:
        agent_cfg.algorithm.desired_kl = args.desired_kl
    if args.max_grad_norm is not None:
        agent_cfg.algorithm.max_grad_norm = args.max_grad_norm
    if args.value_loss_coef is not None:
        agent_cfg.algorithm.value_loss_coef = args.value_loss_coef
    if args.experiment_name is not None:
        agent_cfg.experiment_name = args.experiment_name
    if args.run_name is not None:
        agent_cfg.run_name = args.run_name
    if args.resume is not None:
        agent_cfg.resume = args.resume
    if args.load_run is not None:
        agent_cfg.load_run = args.load_run
    if args.checkpoint is not None:
        agent_cfg.load_checkpoint = args.checkpoint
    if args.logger is not None:
        agent_cfg.logger = args.logger
    if args.log_project_name is not None:
        agent_cfg.wandb_project = args.log_project_name

    # ---- flags whose implementation went with the HIM stack ----
    # Warm start: hand the donor checkpoint to the runner. Resolved to an
    # absolute path because run_train may chdir, and checked here so a typo
    # fails before the sim spins up rather than after.
    if args.warm_start_keep_cap and not args.warm_start:
        raise SystemExit("[ERROR] --warm_start_keep_cap needs --warm_start.")
    if (args.anchor_coef or args.anchor_fade or args.critic_warmup) and (not args.warm_start or args.constraints):
        raise SystemExit("[ERROR] --anchor_coef, --anchor_fade and --critic_warmup need --warm_start "
                         "and plain PPO (no --constraints).")
    if args.anchor_fade and not args.anchor_coef:
        raise SystemExit("[ERROR] --anchor_fade needs --anchor_coef.")
    if args.distill_from:
        if not args.anchor_coef or args.teacher:
            raise SystemExit("[ERROR] --distill_from needs --anchor_coef (the weight of the pull) and trains the "
                             "deploy actor, so it cannot be combined with --teacher.")
        found = sorted(glob.glob(os.path.expanduser(args.distill_from)), key=os.path.getmtime)
        if not found:
            raise SystemExit(f"[ERROR] --distill_from: no checkpoint matches {args.distill_from}")
        os.environ["XTERRA_TEACHER_CKPT"] = os.path.abspath(found[-1])
        print(f"[INFO] teacher for distillation: {found[-1]}")
    if args.fast_teacher:
        if not args.anchor_coef or args.teacher or args.fast_from is None:
            raise SystemExit("[ERROR] --fast_teacher needs --anchor_coef (the weight of the pull) and --fast_from V, "
                             "and trains the deploy actor, so it cannot be combined with --teacher.")
        found = sorted(glob.glob(os.path.expanduser(args.fast_teacher)), key=os.path.getmtime)
        if not found:
            raise SystemExit(f"[ERROR] --fast_teacher: no checkpoint matches {args.fast_teacher}")
        os.environ["XTERRA_FAST_TEACHER"] = f"{os.path.abspath(found[-1])},{args.fast_from}"
        print(f"[INFO] sprint policy for forward requests of {args.fast_from:g} m/s or more: {found[-1]}")
    if args.mid_teacher or args.mid_from is not None or args.mid_speed is not None:
        if not (args.mid_teacher and args.anchor_coef and args.mid_from is not None and (args.mid_speed or 0) >= 1.0) or args.teacher:
            raise SystemExit("[ERROR] --mid_teacher needs --anchor_coef, --mid_from V and --mid_speed S of 1 m/s or more, "
                             "and trains the deploy actor, so it cannot be combined with --teacher.")
        found = sorted(glob.glob(os.path.expanduser(args.mid_teacher)), key=os.path.getmtime)
        if not found:
            raise SystemExit(f"[ERROR] --mid_teacher: no checkpoint matches {args.mid_teacher}")
        os.environ["XTERRA_MID_TEACHER"] = f"{os.path.abspath(found[-1])},{args.mid_from},{args.mid_speed}"
        print(f"[INFO] policy for forward requests of {args.mid_from:g} m/s or more at {args.mid_speed:g} m/s or more: {found[-1]}")
    if args.fast_speed is not None:
        if args.fast_speed < 1.0 or not (args.fast_teacher or args.fast_off):
            raise SystemExit("[ERROR] --fast_speed S needs S of 1 m/s or more and --fast_teacher or --fast_off to act on.")
        if args.fast_teacher:
            os.environ["XTERRA_FAST_SPEED"] = str(args.fast_speed)
    if args.warm_start:
        ws =os.path.abspath(os.path.expanduser(args.warm_start))
        if not os.path.isfile(ws):
            raise SystemExit(f"[ERROR] --warm_start: no such checkpoint: {ws}")
        if args.resume:
            raise SystemExit(
                "[ERROR] --warm_start and --resume are mutually exclusive: "
                "one starts a NEW run from donated weights, the other "
                "continues an existing run."
            )
        os.environ["XTERRA_WARM_START"] = ws
        if args.anchor_coef:
            fade = agent_cfg.max_iterations if args.anchor_fade else 0
            os.environ["XTERRA_ANCHOR"] = f"{args.anchor_coef},{fade}"
        if args.critic_warmup:
            os.environ["XTERRA_CRITIC_WARMUP"] = str(args.critic_warmup)
        if args.warm_start_keep_cap:
            os.environ["XTERRA_WARM_START_KEEP_CAP"] = "1"
        print(f"[INFO] warm start requested: {ws}")

    cfg = TrainConfig(env=env_cfg, agent=agent_cfg, gpu_ids=_parse_device(args))
    _launch(args.task, cfg)


def _tyro_main() -> None:
    """mjlab's stock tyro CLI, with underscore-style option names."""
    import tyro

    import mjlab
    import mjlab.tasks  # noqa: F401
    import xterra_loco.mjlab.tasks  # noqa: F401

    from mjlab.scripts.train import TrainConfig
    from mjlab.tasks.registry import list_tasks

    all_tasks = list_tasks()
    chosen_task, remaining_args = tyro.cli(
        tyro.extras.literal_type_from_choices(all_tasks),
        add_help=False,
        return_unknown_args=True,
        config=mjlab.TYRO_FLAGS,
        use_underscores=True,
    )
    args = tyro.cli(
        TrainConfig,
        args=remaining_args,
        default=TrainConfig.from_task(chosen_task),
        prog=sys.argv[0] + f" {chosen_task}",
        config=mjlab.TYRO_FLAGS,
        use_underscores=True,
    )
    _launch(chosen_task, args)


if __name__ == "__main__":
    argv = sys.argv[1:]
    if any(a == "--task" or a.startswith("--task=") for a in argv):
        _parity_main(argv)
    else:
        _tyro_main()
