"""Timeout targets, rollout diagnostics, and two fine-tuning aids (a pull toward the
warm-start policy, and critic-only first updates) for the phase-one feed-forward PPO."""

import copy

import torch
from tensordict import TensorDict
from mjlab.managers.recorder_manager import RecorderTerm
from rsl_rl.algorithms import PPO


class EpisodeEndRecorder(RecorderTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.terminal = None
        self.counts = {}

    def record_pre_reset(self, env_ids):
        env = self._env
        term = env.termination_manager
        causes = {key: term.get_term(key)[env_ids] for key in term.active_terms}
        timeout = env.reset_time_outs[env_ids]
        failure = env.reset_terminated[env_ids]
        sprint = env.command_manager.get_term("twist").is_sprint_env[env_ids]
        ones = torch.ones_like(timeout)
        flags = torch.stack([ones, failure, timeout & failure, *causes.values()], dim=1)
        for name, mask in (("all", ones), ("sprint", sprint), ("other", ~sprint)):
            totals = (flags & mask[:, None]).sum(0)
            for key, value in zip(("ended", "failed", "timeout_and_failure", *causes), totals):
                self.counts[f"ResetCount/{name}/{key}"] = value
        if env.cfg.is_finite_horizon:
            return
        ids = env_ids[timeout & ~failure]
        if ids.numel():
            # mj_step integrates after its last forward pass. The state reached by the
            # action still has the old episode's command, terrain and action history.
            env.sim.forward()
            env.sim.sense()
            env._xt_preview_critic = True
            try:
                critic = env.observation_manager.compute_group("critic", update_history=False)
            finally:
                env._xt_preview_critic = False
            self.terminal = (ids, TensorDict({"critic": critic[ids]}, batch_size=[len(ids)]))

    def record_post_step(self):
        self._env.extras["terminal_critic"] = self.terminal
        self._env.extras["log"].update(self.counts)
        self.terminal = None
        self.counts = {}


# Where the newest forward request sits in the deploy actor's observations: the velocity command is the
# first term, and each term holds its 6 frames oldest first (deploy.yaml: term_major_oldest_first).
# The runner compares it with the command itself before a split run starts.
ASKED_VX = 15


class AnchorKL:
    """KL(policy now || frozen policy), as an extra PPO loss term.

    A fine-tune of ours is best near iteration 150 and loses robustness after that. This
    term keeps the policy close to where it started (the stability anchor of
    docs/research/2026-11-25-speed-stability-guide.md, step 3b).

    With a teacher as the frozen policy (train.py --distill_from) the same term is on-policy
    distillation: the student collects the rollouts, the teacher is evaluated on those states
    with its privileged observations, and the student is pulled toward the teacher's action
    distribution while PPO keeps optimizing the rewards.

    rsl-rl's update has one slot for an extra actor loss, the mirror loss. We use the
    mirror augmentation but not that loss, so this object sits in the slot and passes
    the augmentation on to the real symmetry object (None when augmentation is off).

    With a second frozen policy (train.py --fast_teacher with --fast_from V) the target is split by
    the request: a sample whose forward request is V m/s or more is pulled toward that policy, every
    other sample toward the first one. So a sprint policy can label the fast requests without
    touching what the student is asked to do below them.

    With ``fast_speed`` (train.py --fast_speed S) a fast request counts only while the robot itself
    runs at S m/s or more: a launch toward a fast request follows the first policy until then.

    With a third frozen policy (train.py --mid_teacher with --mid_from V --mid_speed S) the band below the
    fast one has its own target: a request of V m/s or more while the robot runs at S m/s or more, wherever
    the fast rule does not apply. It is for a policy trained on the hardware's slower wheel, which labels
    the speeds the wheels alone no longer reach; slow driving, side-steps, turns and slopes keep the first policy.
    Only its action is used: the pull in that band keeps the first policy's noise as its stiffness.
    """

    use_mirror_loss = True
    mirror_loss_coeff = 0.0   # set before every update by XTerraPPO.update

    def __init__(self, symmetry, actor, fast=None, fast_from: float = 0.0, fast_speed=None, mid=None):
        self._symmetry = symmetry
        self.frozen = self._freeze(actor)
        self.fast = None if fast is None else self._freeze(fast)
        self.fast_from = fast_from
        # (entry of the critic's observations that holds the robot's forward speed, the speed in that entry's units)
        self.fast_speed = fast_speed
        # (policy, forward request it labels from [m/s], gate on the robot's speed as in fast_speed), or None
        self.mid = None if mid is None else (self._freeze(mid[0]), mid[1], mid[2])

    @staticmethod
    def _freeze(policy):
        """A frozen copy that acts with its own stored noise. ``train.py --max_std`` without a fall builds the
        student's ceiling into every copy of the actor, which made a frozen policy with a noise of 0.7 to 2.4
        pull as if it had 0.25: about 10 times harder on the legs and 90 times on the wheels (ft_22, 2026-12-03)."""
        policy = copy.deepcopy(policy).requires_grad_(False)
        for bounds in ("std_range", "log_std_range"):
            if getattr(getattr(policy, "distribution", None), bounds, None) is not None:
                getattr(policy.distribution, bounds)[1] = float("inf")
        return policy

    def augment_batch(self, batch, original_batch_size):
        if self._symmetry is not None:
            self._symmetry.augment_batch(batch, original_batch_size)

    @staticmethod
    def _target(policy, observations):
        policy.distribution.update(policy.mlp(policy.get_latent(observations)))
        return policy.output_distribution_params

    def compute_loss(self, actor, batch, original_batch_size):
        # update() has just evaluated the actor on this batch, so its distribution is current.
        with torch.no_grad():
            target = self._target(self.frozen, batch.observations)
            asked = batch.observations["actor"][:, ASKED_VX:ASKED_VX + 1]
            # The fast band is applied last, so it wins where both rules hold.
            for policy, asked_from, gate in (self.mid or (None, 0.0, None), (self.fast, self.fast_from, self.fast_speed)):
                if policy is None:
                    continue
                use = asked >= asked_from
                if gate is not None:
                    entry, speed = gate
                    use &= batch.observations["critic"][:, entry:entry + 1] >= speed
                labels = self._target(policy, batch.observations)
                if self.mid is not None and policy is self.mid[0]:
                    # Its action, at the first policy's noise: a third policy that is itself a student (noise 0.25)
                    # would otherwise pull 10 to 90 times harder than the other two (see _freeze).
                    labels = (labels[0], *target[1:])
                target = tuple(torch.where(use, f, t) for f, t in zip(labels, target))
        return actor.get_kl_divergence(actor.output_distribution_params, target).mean()


class XTerraPPO(PPO):
    nonfinite_terminal = 0   # rows dropped since the last update; logged as diag/nonfinite_terminal_values
    updates = 0              # update() calls so far in this run
    anchor_coef = 0.0        # weight of AnchorKL; 0 = off (train.py --anchor_coef)
    anchor_fade = 0          # updates over which that weight falls to zero; 0 = keep it
    critic_warmup = 0        # first updates that train the critic only (train.py --critic_warmup)
    critic_warmup_lr = 1e-3  # the config's normal rate; a warm start's 1e-5 exists to protect the actor
    std_fall = None          # (final ceiling, updates) of the falling noise ceiling (train.py --max_std_fall)
    _std_fall_start = None   # the ceiling it falls from: the largest noise value at the first update

    def set_anchor(self, coef: float, fade_updates: int = 0, target=None, fast=None, fast_from: float = 0.0,
                   fast_speed=None, mid=None) -> None:
        """Pull the policy toward a frozen policy: a copy of what it is now, or ``target`` (a teacher,
        which may read more observation groups). ``fast`` is a second frozen policy for forward
        requests of ``fast_from`` m/s or more, ``fast_speed`` its gate on the robot's own speed,
        ``mid`` a third one for the band below it (see AnchorKL). Call after the warm start is loaded."""
        self.symmetry = AnchorKL(self.symmetry, self._raw_actor if target is None else target, fast, fast_from, fast_speed, mid)
        self.anchor_coef, self.anchor_fade = coef, fade_updates

    @torch.no_grad()
    def timeout_values(self, extras, value_fn):
        if "time_outs" not in extras:
            return None
        if "terminal_critic" not in extras:
            raise RuntimeError("Phase-one timeout targets require EpisodeEndRecorder")
        terminal = extras["terminal_critic"]
        if terminal is None:
            return None
        ids, observations = terminal
        values = value_fn(observations.to(self.device))
        # A bad final reading gets target r, as on a failure, instead of ending a long run.
        ok = torch.isfinite(values).all(dim=1)
        self.nonfinite_terminal += (~ok).sum()
        return ids.to(self.device)[ok], values[ok]

    def process_env_step(self, obs, rewards, dones, extras):
        terminal = self.timeout_values(extras, self.critic)
        if terminal is not None:
            ids, values = terminal
            rewards = rewards.clone()
            rewards[ids] += self.gamma * values.squeeze(-1)
        # Upstream would otherwise add a second bootstrap from the pre-action value.
        super().process_env_step(obs, rewards, dones, {k: v for k, v in extras.items() if k != "time_outs"})

    @torch.no_grad()
    def rollout_diagnostics(self):
        st = self.storage
        returns = st.returns[..., 0]
        variance = returns.var(unbiased=False)
        error = (returns - st.values[..., 0]).var(unbiased=False)
        metrics = {"diag/explained_variance": float(torch.where(variance > 1e-8,
                                                               1 - error / variance.clamp_min(1e-8), 0.0))}
        # Evaluate the final Gaussian on original observations, without sampling or
        # evaluating the symmetry-augmented inputs. Chunk to bound temporary memory.
        actor = self._raw_actor
        obs = st.observations.flatten(0, 1)
        actions = st.actions.flatten(0, 1)
        old_log = st.actions_log_prob.reshape(-1)
        params = [v.flatten(0, 1) for v in st.distribution_params]
        kl = torch.zeros((), device=self.device)
        outside = torch.zeros_like(kl)
        for start in range(0, len(actions), 4096):
            sl = slice(start, start + 4096)
            actor.distribution.update(actor.mlp(actor.get_latent(obs[sl])))
            kl += actor.get_kl_divergence(tuple(p[sl] for p in params), actor.output_distribution_params).sum()
            ratio = (actor.get_output_log_prob(actions[sl]) - old_log[sl]).exp()
            outside += ((ratio - 1).abs() > self.clip_param).sum()
        # Measured once with the final policy, not per minibatch, so textbook clip-fraction limits don't apply.
        metrics.update({"diag/kl": float(kl / len(actions)),
                        "diag/post_update_clip_fraction": float(outside / len(actions)),
                        "diag/nonfinite_terminal_values": float(self.nonfinite_terminal)})
        self.nonfinite_terminal = 0
        return metrics

    def _lower_std_ceiling(self) -> None:
        """train.py --max_std_fall: the ceiling on the action noise goes from the largest value the
        policy has at the first update to the final one by the same ratio each update, then holds.

        ``--max_std`` alone cuts the noise at the load: a model trained at 1.2 is at 0.3 from its
        first step and the logged noise is a flat line. Here the policy keeps what it explored with
        and loses it step by step. The distribution clamps to the ceiling when it samples; the
        runner's hook clamps the stored values after each optimizer step.
        """
        end, n = self.std_fall
        dist = self._raw_actor.distribution
        if self._std_fall_start is None:
            # shortcut: a resumed run falls again from where it is, over n more updates; save the start if that matters
            self._std_fall_start = min(max(float(dist.std_param.detach().max()), end), dist.std_range[1])
        left = max(0.0, 1.0 - (self.updates + 1) / n)
        dist.std_range[1] = end * (self._std_fall_start / end) ** left

    def update(self):
        if self.std_fall:
            self._lower_std_ceiling()
        anchored = isinstance(self.symmetry, AnchorKL)
        if anchored:
            left = max(0.0, 1.0 - self.updates / self.anchor_fade) if self.anchor_fade else 1.0
            self.symmetry.mirror_loss_coeff = self.anchor_coef * left
        critic_only = self.updates < self.critic_warmup
        for p in self._raw_actor.parameters():
            p.requires_grad_(not critic_only)
        if critic_only:
            # A frozen actor has KL 0, which the adaptive schedule would answer by raising the rate to its ceiling.
            schedule, self.schedule = self.schedule, "fixed"
            for group in self.optimizer.param_groups:
                group["lr"] = self.critic_warmup_lr
        losses = super().update()
        if critic_only:
            self.schedule = schedule
            for group in self.optimizer.param_groups:
                group["lr"] = self.learning_rate
        self.updates += 1
        if anchored:
            losses["anchor_kl"] = losses.pop("symmetry")
            losses["anchor_coef"] = self.symmetry.mirror_loss_coeff
        # RolloutStorage.clear resets the cursor. The rollout tensors still hold this update.
        losses.update(self.rollout_diagnostics())
        return losses
