"""Stock PPO actor-critic runner for the xTerra mjlab velocity tasks.

Replaces the former HIM / H-Infinity runners. PPO, the actor, the critic and
the rollout loop are all inherited unchanged from
``mjlab.rl.MjlabOnPolicyRunner`` -> ``rsl_rl.runners.OnPolicyRunner``. The
actor is rsl-rl's ``MLPModel`` and it consumes the env's ``actor`` obs group
verbatim: mjlab flattens each obs term's history buffer oldest->newest and
concatenates per term, so the 360-d input is TERM-MAJOR (6 frames of a 60-d
one-step obs, each term holding its own 6 frames contiguously). There is no
history permutation and no estimator.

Only three things are added on top of the stock runner:

1. ``params/deploy.yaml`` at construction, so the sim2sim driver and the eval
   suite read this run's true action, obs and gain contract instead of
   guessing it.
2. The speed curriculum state (the env's ``_xt_speed*`` attributes) and the
   terrain levels are carried through save/load, or a ``--resume`` silently
   restarts the speed ramp at its floor and every robot on the easiest terrain
   row while keeping a large ``common_step_counter``.
3. The organized console log block (``logging.OrganizedLogger``), a
   presentation-only class swap that leaves every TB/W&B tag untouched.
"""

from __future__ import annotations

import copy
import os
import math

import torch
from rsl_rl.env import VecEnv

from mjlab.rl import MjlabOnPolicyRunner

from xterra_loco.deploy.mjlab_writer import dump_deploy_descriptor

# ``scripts/mjlab/train.py --warm_start <ckpt.pt>`` passes the path through this
# env var. mjlab builds runners as ``runner_cls(env, train_cfg, log_dir,
# device)`` with no route for extra arguments, so an env var is the only
# channel available.
_WARM_START_ENV = "XTERRA_WARM_START"
# Set by ``train.py --warm_start_keep_cap``: start the speed cap at the donor's
# value instead of the cfg floor. Only the cap crosses over; the counters start
# at zero, so the curriculum still lowers it if the fleet starts falling.
_WARM_START_KEEP_CAP_ENV = "XTERRA_WARM_START_KEEP_CAP"
# ``train.py --anchor_coef C [--anchor_fade]`` as "C,fade_updates", and ``--critic_warmup N``.
# Both act on a warm start only (rl/ppo.py: AnchorKL, XTerraPPO.critic_warmup).
_ANCHOR_ENV = "XTERRA_ANCHOR"
# ``train.py --distill_from TEACHER.pt``: the anchor pulls toward this frozen teacher (rl/teacher.py),
# or frozen deploy actor, instead of toward the donor.
_TEACHER_ENV = "XTERRA_TEACHER_CKPT"
# ``train.py --fast_teacher POLICY.pt --fast_from V`` as "path,V": a second frozen policy (a deploy actor)
# that labels the samples whose forward request is V m/s or more (rl/ppo.py: AnchorKL).
_FAST_TEACHER_ENV = "XTERRA_FAST_TEACHER"
# ``train.py --fast_speed S``: that second policy labels a sample only while the robot itself runs at S m/s or more.
_FAST_SPEED_ENV = "XTERRA_FAST_SPEED"
# ``train.py --mid_teacher POLICY.pt --mid_from V --mid_speed S`` as "path,V,S": a third frozen deploy actor for
# requests of V m/s or more while the robot runs at S m/s or more, below the fast band (rl/ppo.py: AnchorKL).
_MID_TEACHER_ENV = "XTERRA_MID_TEACHER"
_CRITIC_WARMUP_ENV = "XTERRA_CRITIC_WARMUP"
# ``train.py --max_std X --max_std_fall N`` as "X,N": the noise ceiling falls to X over the first N
# iterations (rl/ppo.py: XTerraPPO._lower_std_ceiling).
_STD_FALL_ENV = "XTERRA_STD_FALL"

# Weights only: a fresh optimizer, iteration 0, and no curriculum state. This
# is what separates a warm start from a resume.
_WARM_START_LOAD_CFG = {
    "actor": True,
    "critic": True,
    "optimizer": False,
    "iteration": False,
    "rnd": False,
}

# Env attributes that hold curriculum state. ``curriculums.py`` names
# everything it persists with this prefix precisely so a checkpoint can
# round-trip it without enumeration.
_CURRICULUM_PREFIXES = ("_xt_speed",)


def terrain_state(terrain) -> dict[str, torch.Tensor]:
    """Terrain level of every robot, grouped by sub-terrain name (CPU tensors).

    Grouped by name, not kept per robot, so a run with another robot count or
    another terrain mix can still take the levels over.
    """
    if terrain is None or getattr(terrain, "terrain_origins", None) is None:
        return {}
    names = list(terrain.cfg.terrain_generator.sub_terrains)
    return {name: terrain.terrain_levels[terrain.terrain_types == i].detach().cpu()
            for i, name in enumerate(names) if bool((terrain.terrain_types == i).any())}


def restore_terrain(terrain, saved: dict[str, torch.Tensor] | None) -> str:
    """Put every robot on a level drawn from the saved levels of its own sub-terrain.

    ``saved`` None (a checkpoint from before levels were saved) spreads robots
    evenly over all rows instead, and the terrain curriculum sorts them from
    there. A sub-terrain the checkpoint does not have keeps its starting levels.
    Robots move to their new tile at their next reset. Returns a summary line.
    """
    if terrain is None or getattr(terrain, "terrain_origins", None) is None:
        return "no terrain curriculum"
    names = list(terrain.cfg.terrain_generator.sub_terrains)
    rows = int(terrain.max_terrain_level)
    levels = terrain.terrain_levels
    shown = {}
    for i, name in enumerate(names):
        mask = terrain.terrain_types == i
        n = int(mask.sum())
        if n == 0:
            continue
        if saved is None:
            levels[mask] = torch.randint(0, rows, (n,), device=levels.device)
        elif name in saved and len(saved[name]):
            donor = saved[name].to(levels.device)
            levels[mask] = donor[torch.randint(0, len(donor), (n,), device=levels.device)].clamp(0, rows - 1)
        else:
            continue
        shown[name] = round(float(levels[mask].float().mean()), 1)
    terrain.env_origins[:] = terrain.terrain_origins[levels, terrain.terrain_types]
    how = "spread over all rows (checkpoint has no saved levels)" if saved is None else "from checkpoint"
    return f"terrain levels {how}, mean per sub-terrain: {shown}"


class XTerraOnPolicyRunner(MjlabOnPolicyRunner):
    """Stock actor-critic runner + deploy descriptor + curriculum persistence."""

    def __init__(
        self,
        env: VecEnv,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
        **kwargs,
    ) -> None:
        # Model construction strips these settings from train_cfg; a teacher's base network needs them again.
        self._actor_net_cfg = {k: copy.deepcopy(train_cfg["actor"][k])
                               for k in ("hidden_dims", "activation", "distribution_cfg")}
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        # Keep the stored noise parameter inside the same bounds as sampling.
        # Otherwise a parameter beyond a hard clamp has zero gradient and can
        # remain stuck at maximal effective noise indefinitely.
        self._std_projection_hook = self.alg.optimizer.register_step_post_hook(
            lambda *_: self._project_action_std())
        self._project_action_std()
        if os.environ.get(_STD_FALL_ENV):
            end, n = os.environ[_STD_FALL_ENV].split(",")
            self.alg.std_fall = (float(end), int(n))
            print(f"[INFO] action noise: the ceiling falls to {float(end):g} over the first {n} iterations, then holds")

        # State-preserving class swap: construction stays upstream's and every
        # TensorBoard / W&B tag is unchanged (see logging.py).
        from xterra_loco.mjlab.rl.logging import OrganizedLogger

        self.logger.__class__ = OrganizedLogger

        # Required deployment contract: losing command preprocessing metadata
        # would silently change the controller represented by these weights.
        if log_dir is not None:
            try:
                _tc = train_cfg if isinstance(train_cfg, dict) else vars(train_cfg)
                dump_deploy_descriptor(
                    self.env.unwrapped,
                    log_dir,
                    num_one_step_obs=self._num_one_step_obs(),
                    raw_action_clip=_tc.get("clip_actions"),
                )
            except Exception as e:  # noqa: BLE001
                raise RuntimeError("cannot train a deployable policy without its descriptor") from e

        # Warm start AFTER deploy.yaml: the descriptor must describe THIS run's
        # env, not the one the donor checkpoint came from.
        warm = os.environ.get(_WARM_START_ENV)
        if warm:
            self.warm_start(warm)

        # ``train.py --viz``: env var for the same reason as the warm start.
        from xterra_loco.mjlab.rl.live_viz import VIZ_ENV_VAR, attach_live_viewer

        if os.environ.get(VIZ_ENV_VAR):
            attach_live_viewer(self.env)

    # ----------------------------------------------------------- warm start
    def warm_start(self, path: str) -> None:
        """Transfer actor + critic weights from another run, then train fresh.

        A warm start is NOT a resume. Only the two networks cross over; the
        optimizer, the iteration counter, ``common_step_counter`` and the
        curriculum all begin at zero, so every schedule in the new task runs
        its full length against the donated policy.

        The point is staged training: converge something easy, then raise one
        difficulty at a time, each stage starting from a policy that already
        knows how to stand and roll. Each stage spends its gradient on the new
        difficulty instead of rediscovering locomotion.

        The donor must have the SAME observation and action widths. Loading is
        strict, so a mismatch raises here rather than silently half-loading a
        network -- a partially transferred policy is worse than a fresh one.
        """
        if not os.path.isfile(path):
            raise SystemExit(f"[ERROR] --warm_start: no such checkpoint: {path}")

        print(f"[INFO] warm start from {path}")
        try:
            self.load(path, load_cfg=dict(_WARM_START_LOAD_CFG), strict=True)
        except (RuntimeError, KeyError) as e:
            raise SystemExit(
                f"[ERROR] --warm_start: {path} does not fit this task's "
                f"networks.\n        {e}\n"
                "        Warm start requires identical observation and action "
                "widths. Check that the donor run used the same obs terms, "
                "history length and action space."
            ) from e

        # `MjlabOnPolicyRunner.load` restores `common_step_counter` from the
        # checkpoint's infos regardless of load_cfg, which is right for a
        # resume and wrong here: it would start every iteration-keyed schedule
        # mid-way through. Reset both counters so this run starts at zero.
        self.current_learning_iteration = 0
        uenv = getattr(self.env, "unwrapped", self.env)
        if hasattr(uenv, "common_step_counter"):
            uenv.common_step_counter = 0

        print(
            "[INFO] warm start: actor + critic transferred; optimizer, "
            "iteration counter and curriculum start fresh"
        )
        if os.environ.get(_ANCHOR_ENV):
            coef, fade = os.environ[_ANCHOR_ENV].split(",")
            teacher = os.environ.get(_TEACHER_ENV)
            self.alg.set_anchor(float(coef), int(fade), self._load_teacher(teacher) if teacher else None,
                                *self._load_fast_teacher(os.environ.get(_FAST_TEACHER_ENV)),
                                mid=self._load_mid_teacher(os.environ.get(_MID_TEACHER_ENV)))
            print(f"[INFO] warm start: policy {f'pulled toward the teacher {os.path.relpath(teacher)}' if teacher else 'anchored to the donor'}, KL weight {coef}"
                  + (f", fading to 0 over {fade} iterations" if int(fade) else ""))
        if os.environ.get(_CRITIC_WARMUP_ENV):
            self.alg.critic_warmup = int(os.environ[_CRITIC_WARMUP_ENV])
            print(f"[INFO] warm start: the first {self.alg.critic_warmup} iterations train the critic only")
        if os.environ.get(_WARM_START_KEEP_CAP_ENV):
            self._seed_speed_cap(path)
            # stride_v1 lost its first 400 iterations to a terrain restart at row 0.
            saved = torch.load(path, map_location="cpu", weights_only=False).get("xt_terrain_levels")
            print(f"[INFO] warm start: {restore_terrain(self._terrain(), saved)}")

            self._reset_restored_world()

    def _load_teacher(self, path: str):
        """The frozen teacher of a student run, built on this env's observations."""
        from xterra_loco.mjlab.rl.teacher import TEACHER_OBS, TeacherModel, checkpoint_shape

        state = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
        if "mlp.embed.weight" not in state:
            # A deploy actor, not a teacher: a fine-tune of a pulled run keeps that run's frozen policy as its target.
            frozen = copy.deepcopy(self.alg._raw_actor)
            frozen.load_state_dict(state)
            return frozen
        # The teacher's own sizes, not this run's: a student may be wider than the teacher's base network.
        hidden, trunk = checkpoint_shape(state)
        teacher = TeacherModel(self.env.get_observations(), {"actor": list(TEACHER_OBS)}, "actor", self.env.num_actions,
                               trunk=trunk, **{**self._actor_net_cfg, "hidden_dims": hidden}).to(self.device)
        teacher.load_state_dict(state)
        return teacher

    def _load_fast_teacher(self, spec: str | None):
        """The frozen deploy actor for fast requests of a split run, and the request it starts at [m/s]."""
        if not spec:
            return None, 0.0, None
        path, fast_from = spec.rsplit(",", 1)
        fast = self._frozen_actor(path, "--fast_teacher")
        speed = os.environ.get(_FAST_SPEED_ENV)
        print(f"[INFO] warm start: forward requests of {float(fast_from):g} m/s or more are pulled toward {os.path.relpath(path)}"
              + (f", once the robot runs at {float(speed):g} m/s or more" if speed else ""))
        return fast, float(fast_from), self._speed_entry(float(speed)) if speed else None

    def _load_mid_teacher(self, spec: str | None):
        """The frozen deploy actor for the band below the fast one: (policy, request it starts at [m/s], speed gate)."""
        if not spec:
            return None
        path, mid_from, speed = spec.rsplit(",", 2)
        print(f"[INFO] warm start: forward requests of {float(mid_from):g} m/s or more are pulled toward {os.path.relpath(path)}"
              f" once the robot runs at {float(speed):g} m/s or more, below the fast band")
        return self._frozen_actor(path, "--mid_teacher"), float(mid_from), self._speed_entry(float(speed))

    def _frozen_actor(self, path: str, flag: str):
        """A deploy actor of this run's shape filled from a checkpoint (weights and noise), for a split of the pull."""
        from xterra_loco.mjlab.rl.ppo import ASKED_VX

        # The split reads the request from the observations; a changed layout would split on another value.
        asked = self.env.unwrapped.command_manager.get_term("twist").vel_command_b[:, 0]
        if not torch.allclose(self.env.get_observations()["actor"][:, ASKED_VX], asked):
            raise SystemExit(f"[ERROR] {flag}: entry {ASKED_VX} of the actor's observations is not the forward request.")
        actor = copy.deepcopy(self.alg._raw_actor)
        actor.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"])
        return actor

    def _speed_entry(self, speed: float):
        """Where the robot's own forward speed sits in the critic's observations, and ``speed`` [m/s]
        in that entry's units. The split of a pull reads it per sample (rl/ppo.py: AnchorKL)."""
        env = self.env.unwrapped
        names = env.observation_manager.active_terms["critic"]
        sizes = [math.prod(d) for d in env.observation_manager.group_obs_term_dim["critic"]]
        if "base_lin_vel" not in names or sizes[names.index("base_lin_vel")] != 3:
            raise SystemExit("[ERROR] --fast_speed: the critic has no plain 3-value base_lin_vel term to read the speed from.")
        entry = sum(sizes[:names.index("base_lin_vel")])
        scale = float(env.cfg.observations["critic"].terms["base_lin_vel"].scale or 1.0)
        # The term is the body's velocity sensor; it may differ a little from the root link's speed, so a loose check.
        real = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
        if not torch.allclose(self.env.get_observations()["critic"][:, entry], scale * real, atol=0.3 * scale):
            raise SystemExit(f"[ERROR] --fast_speed: entry {entry} of the critic's observations is not the forward speed.")
        return entry, scale * speed

    def _reset_restored_world(self):
        # The vecenv was already spawned at construction. Place the robot and
        # payload at the restored origins and draw the first command at the restored cap.
        env = self.env.unwrapped
        counter = env.common_step_counter
        try:
            env.common_step_counter = 0
            self.env.reset()
        finally:
            env.common_step_counter = counter

    def _seed_speed_cap(self, path: str) -> None:
        """Start the speed curriculum at the donor checkpoint's cap."""
        xt = torch.load(path, map_location="cpu", weights_only=False).get(
            "xt_curriculum"
        ) or {}
        cap = xt.get("_xt_speed_cap")
        if cap is None:
            print("[WARN] --warm_start_keep_cap: donor has no speed cap; using the floor")
            return
        uenv = getattr(self.env, "unwrapped", self.env)
        uenv._xt_speed_cap = float(cap)
        # Version 0 makes speed_from_performance reset every counter on its
        # next call, keeping only the cap.
        uenv._xt_speed_state_version = 0
        self._sync_speed_ranges()
        print(f"[INFO] warm start: speed cap starts at the donor's {float(cap):.2f} m/s")

    # ------------------------------------------------------------------ obs
    def _num_one_step_obs(self) -> int:
        """Width of ONE frame of the actor group (360 / 6 = 60 for dhav1w).

        Derived from the env rather than pinned, so an obs-term edit cannot
        leave deploy.yaml describing a stale frame width.
        """
        uenv = getattr(self.env, "unwrapped", self.env)
        group_cfg = uenv.cfg.observations["actor"]
        history = int(getattr(group_cfg, "history_length", None) or 1)
        total = 0
        for dims in uenv.observation_manager.group_obs_term_dim["actor"]:
            n = 1
            for d in dims if isinstance(dims, (tuple, list)) else (dims,):
                n *= int(d)
            total += n
        if total % history:
            raise RuntimeError(
                f"actor obs group dim {total} is not divisible by "
                f"history_length={history} — non-uniform history is unsupported."
            )
        return total // history

    # ----------------------------------------------------------- curriculum
    def _curriculum_state(self) -> dict:
        """The env's curriculum attributes, CPU-side and JSON/torch-saveable.

        The speed curriculum keeps only scalars; any tensor with this prefix is
        someone else's per-env buffer and is skipped.
        """
        uenv = getattr(self.env, "unwrapped", self.env)
        return {
            k: (v.detach().cpu() if torch.is_tensor(v) else v)
            for k, v in vars(uenv).items()
            if k.startswith(_CURRICULUM_PREFIXES)
            and (not torch.is_tensor(v) or v.ndim == 0)
        }

    def _terrain(self):
        uenv = getattr(self.env, "unwrapped", self.env)
        return getattr(uenv.scene, "terrain", None)

    def _restore_curriculum(self, xt: dict) -> None:
        uenv = getattr(self.env, "unwrapped", self.env)
        if xt.get("_xt_speed_state_version") != 2:
            uenv._xt_speed_state_version = 0
        for k, v in xt.items():
            setattr(uenv, k, v.to(self.device) if torch.is_tensor(v) else v)
        self._sync_speed_ranges()
        shown = {k: float(v) if torch.is_tensor(v) else v for k, v in xt.items()}
        print(f"[INFO] restored speed-curriculum state: {shown}")

    def _sync_speed_ranges(self) -> None:
        """A resumed/warm cap takes effect immediately, bounded by this stage."""
        env = getattr(self.env, "unwrapped", self.env)
        curriculum = env.cfg.curriculum.get("speed_levels")
        if curriculum is None or not hasattr(env, "_xt_speed_cap"):
            return
        params = curriculum.params
        if "x_start" not in params:
            return
        cap = float(env._xt_speed_cap)
        if not math.isfinite(cap):
            raise ValueError("checkpoint has a nonfinite speed cap")
        cap = min(max(cap, params["x_start"]), params["x_max"])
        env._xt_speed_cap = cap
        env.command_manager.get_term("twist").cfg.ranges.lin_vel_x = (
            -min(cap, params["x_reverse"]), cap)

    # ----------------------------------------------------------- checkpoint
    @torch.no_grad()
    def _project_action_std(self) -> None:
        actor = getattr(self.alg, "_raw_actor", None)
        if actor is None:
            actor = self.alg.actor
        distribution = getattr(actor, "distribution", None)
        if distribution is None:
            return
        for name, bounds_name in (("std_param", "std_range"),
                                  ("log_std_param", "log_std_range")):
            parameter = getattr(distribution, name, None)
            bounds = getattr(distribution, bounds_name, None)
            if parameter is not None and bounds is not None:
                parameter.clamp_(float(bounds[0]), float(bounds[1]))

    def save(self, path: str, infos=None) -> None:
        # Same content as MjlabOnPolicyRunner.save plus the curriculum state,
        # written once to a temp file and renamed, so a crash mid-write never
        # leaves a truncated checkpoint where a good one was.
        env_state = {"common_step_counter": self.env.unwrapped.common_step_counter}
        ckpt = self.alg.save()
        ckpt["iter"] = self.current_learning_iteration
        ckpt["infos"] = {**(infos or {}), "env_state": env_state}
        xt = self._curriculum_state()
        if xt:
            ckpt["xt_curriculum"] = xt
        levels = terrain_state(self._terrain())
        if levels:
            ckpt["xt_terrain_levels"] = levels
        tmp = f"{path}.tmp"
        torch.save(ckpt, tmp)
        os.replace(tmp, path)
        if self.cfg["upload_model"]:
            self.logger.save_model(path, self.current_learning_iteration)

    def load(
        self,
        path: str,
        load_cfg: dict | None = None,
        strict: bool = True,
        map_location: str | None = None,
    ) -> dict:
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        # An N-P3O optimizer holds a second parameter group (the cost critic), so plain
        # PPO and N-P3O cannot restore each other's optimizer.
        if (load_cfg is None or load_cfg.get("optimizer")) and (
                ("cost_critic_state_dict" in loaded) != hasattr(self.alg, "cost_critic")):
            used = "used" if "cost_critic_state_dict" in loaded else "did not use"
            raise SystemExit(f"[ERROR] {path} {used} --constraints np3o; resume it with the same setting.")
        infos = super().load(path, load_cfg, strict, map_location)
        self._project_action_std()
        # Only a true resume restores the curriculum; a policy-only warm start
        # (``iteration`` off) must start the ramp from the cfg floor.
        if load_cfg is not None and not load_cfg.get("iteration", True):
            return infos
        xt = loaded.get("xt_curriculum") or {}
        if xt:
            self._restore_curriculum(xt)
        else:
            print("[WARN] checkpoint has no speed-curriculum state; the cap restarts at the floor")
        levels = loaded.get("xt_terrain_levels")
        if levels is not None:
            print(f"[INFO] resume: {restore_terrain(self._terrain(), levels)}")
        else:
            print("[WARN] checkpoint has no terrain levels; terrain restarts at the cfg's first rows")
        if xt or levels is not None:
            self._reset_restored_world()
        return infos
