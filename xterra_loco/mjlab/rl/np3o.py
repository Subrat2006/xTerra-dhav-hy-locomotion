"""N-P3O: PPO with constraints (Lee et al., arXiv 2309.15430, Eq. 16) for rsl-rl 5.4.

Each constraint is a per-step cost c_i >= 0 that the env computes as a metrics term
named ``cost_<name>`` (``mdp/costs.py``, added by ``train.py --constraints np3o``).
A separate cost critic with a Softplus output (the paper's Table V) learns their
values from the critic observations, the same GAE gives cost advantages, and the
policy loss adds kappa * max(0, L_viol_i) per constraint to PPO's clipped surrogate.

Only training changes. The actor, the 414-input reward critic and every checkpoint
key PPO reads stay the same, so play, eval and deploy load these checkpoints as
usual. The cost critic is saved under its own key, and a warm start from a plain PPO
checkpoint starts it fresh. The value, return and advantage buffers of the rollout
storage are widened to 1 + K columns (column 0 is the reward), so the stock
mini-batch generator and mirror augmentation carry the cost columns along.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.utils import resolve_callable

from .ppo import XTerraPPO

COST_PREFIX = "cost_"


class NP3O(XTerraPPO):
    # The paper ramps kappa = min(0.2, 0.1 * 1.0004**i) from scratch. Our runs are warm
    # starts of a few hundred iterations, so it ramps faster, up to the kappa = 1 of
    # the paper's comparison (Table III): 0.2 -> 1.0 in about 160 updates.
    kappa_start = 0.2
    kappa_growth = 1.01
    kappa_max = 1.0
    # Budget per constraint: the allowed mean cost per step, i.e. (1 - gamma) * epsilon, as a
    # share of leg-joint steps. np3o_check used 0 (the paper's "no violations") and the policy
    # gave up its fast leg sweep; a budget lets a constraint switch off once it is met.
    cost_limits: dict[str, float] = {"joint_pos": 0.01, "joint_vel": 0.01, "torque": 0.01}

    @staticmethod
    def construct_algorithm(obs: TensorDict, env, cfg: dict, device: str) -> "NP3O":
        critic_cfg = dict(cfg["critic"])  # PPO pops its class_name
        alg = PPO.construct_algorithm(obs, env, cfg, device)  # builds an NP3O via class_name
        alg._attach_costs(obs, env, cfg["obs_groups"], critic_cfg)
        return alg

    def _attach_costs(self, obs, env, obs_groups, critic_cfg: dict) -> None:
        if self.rnd or self.is_multi_gpu or self.actor.is_recurrent or self.normalize_advantage_per_mini_batch:
            raise ValueError("NP3O supports single-GPU feed-forward PPO with whole-batch advantage normalization")
        self._metrics = env.unwrapped.metrics_manager
        terms = [n for n in self._metrics.active_terms if n.startswith(COST_PREFIX)]
        if not terms:
            raise ValueError("NP3O needs cost_* metrics terms; train.py --constraints np3o adds them")
        self.cost_names = [n[len(COST_PREFIX):] for n in terms]
        self._cost_cols = [self._metrics.active_terms.index(n) for n in terms]
        k = len(terms)
        critic_class = resolve_callable(critic_cfg.pop("class_name"))
        self.cost_critic = critic_class(obs, obs_groups, "critic", k, **critic_cfg).to(self.device)
        print(f"Cost critic ({', '.join(self.cost_names)}): {self.cost_critic}")
        self.optimizer.add_param_group({"params": self.cost_critic.parameters()})
        st = self.storage
        shape = (st.num_transitions_per_env, st.num_envs, 1 + k)
        st.values, st.returns, st.advantages = (torch.zeros(shape, device=self.device) for _ in range(3))
        self.costs = torch.zeros(st.num_transitions_per_env, st.num_envs, k, device=self.device)
        self._cost_sum = torch.zeros(k, device=self.device)
        self.cost_limit = torch.tensor([self.cost_limits.get(n, 0.0) for n in self.cost_names], device=self.device)
        self.updates = 0

    @property
    def kappa(self) -> float:
        return min(self.kappa_max, self.kappa_start * self.kappa_growth**self.updates)

    def _cost_values(self, obs: TensorDict) -> torch.Tensor:
        return F.softplus(self.cost_critic(obs))

    # ----------------------------------------------------------------- rollout
    def act(self, obs: TensorDict) -> torch.Tensor:
        actions = super().act(obs)
        self.transition.values = torch.cat([self.transition.values, self._cost_values(obs).detach()], dim=-1)
        return actions

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        self.actor.update_normalization(obs)
        self.critic.update_normalization(obs)
        self.cost_critic.update_normalization(obs)
        # shortcut: reads the metrics manager's private per-step buffer (set after the
        # rewards, before the reset); switch if mjlab exposes step values publicly.
        cost = self._metrics._step_values[:, self._cost_cols].to(self.device)
        self._cost_sum += cost.mean(dim=0)
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        terminal = self.timeout_values(extras, lambda x: torch.cat([self.critic(x), self._cost_values(x)], dim=1))
        if terminal is not None:
            ids, values = terminal
            self.transition.rewards[ids] += self.gamma * values[:, 0]
            cost[ids] += self.gamma * values[:, 1:]
        self.costs[self.storage.step].copy_(cost)
        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.actor.reset(dones)
        self.critic.reset(dones)

    def compute_returns(self, obs: TensorDict) -> None:
        st = self.storage
        last_values = torch.cat([self.critic(obs), self._cost_values(obs)], dim=-1).detach()
        rewards = torch.cat([st.rewards, self.costs], dim=-1)
        advantage = 0
        for step in reversed(range(st.num_transitions_per_env)):
            next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            next_is_not_terminal = 1.0 - st.dones[step].float()
            delta = rewards[step] + next_is_not_terminal * self.gamma * next_values - st.values[step]
            advantage = delta + next_is_not_terminal * self.gamma * self.lam * advantage
            st.returns[step] = advantage + st.values[step]
        advantages = st.returns - st.values
        mu, sigma = advantages.mean(dim=(0, 1)), advantages.std(dim=(0, 1)) + 1e-8
        st.advantages = (advantages - mu) / sigma
        # Eq. 16's constant ((1 - gamma)(J_C - eps) + mu_C) / sigma_C, with (1 - gamma) J_C
        # taken as the rollout's mean cost per step and (1 - gamma) eps as the budget.
        self.cost_rate = self._cost_sum / st.num_transitions_per_env
        self._cost_sum.zero_()
        self.cost_offset = (self.cost_rate - self.cost_limit + mu[1:]) / sigma[1:]

    # ------------------------------------------------------------------ update
    def update(self) -> dict[str, float]:
        kappa = self.kappa
        offset = self.cost_offset.clone()
        # A constraint within its budget contributes nothing; below it, its normalized
        # advantages would push on critic noise.
        active = (self.cost_rate > self.cost_limit).float()
        sums = dict.fromkeys(("value", "surrogate", "entropy", "cost_value", "cost_violation"), 0.0)
        if self.symmetry:
            sums["symmetry"] = 0.0

        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            n = batch.observations.batch_size[0]
            if self.symmetry:
                self.symmetry.augment_batch(batch, n)

            self.actor(batch.observations, stochastic_output=True)
            log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(batch.observations)
            cost_values = self._cost_values(batch.observations)
            distribution_params = tuple(p[:n] for p in self.actor.output_distribution_params)
            entropy = self.actor.output_entropy[:n]

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params).mean()
                    if kl > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif 0.0 < kl < self.desired_kl / 2.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    for group in self.optimizer.param_groups:
                        group["lr"] = self.learning_rate

            ratio = torch.exp(log_prob - batch.old_actions_log_prob.squeeze(-1)).unsqueeze(-1)
            clipped = ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)
            adv = batch.advantages
            surrogate_loss = torch.max(-adv[:, :1] * ratio, -adv[:, :1] * clipped).mean()
            # Costs are minimised, so the pessimistic clipped surrogate is the larger one.
            cost_surrogate = torch.max(adv[:, 1:] * ratio, adv[:, 1:] * clipped).mean(dim=0)
            violation = (F.relu(cost_surrogate + offset) * active).sum()

            value_loss = self._value_loss(values, batch.values[:, :1], batch.returns[:, :1])
            cost_value_loss = self._value_loss(cost_values, batch.values[:, 1:], batch.returns[:, 1:])

            loss = (surrogate_loss + kappa * violation
                    + self.value_loss_coef * (value_loss + cost_value_loss)
                    - self.entropy_coef * entropy.mean())
            if self.symmetry:
                symmetry_loss = self.symmetry.compute_loss(self.actor, batch, n)
                if self.symmetry.use_mirror_loss:
                    loss = loss + self.symmetry.mirror_loss_coeff * symmetry_loss
                sums["symmetry"] += symmetry_loss.item()

            self.optimizer.zero_grad()
            loss.backward()
            for model in (self.actor, self.critic, self.cost_critic):
                nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
            self.optimizer.step()

            sums["value"] += value_loss.item()
            sums["surrogate"] += surrogate_loss.item()
            sums["entropy"] += entropy.mean().item()
            sums["cost_value"] += cost_value_loss.item()
            sums["cost_violation"] += violation.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        loss_dict = {k: v / num_updates for k, v in sums.items()}
        loss_dict["constraint/kappa"] = kappa
        for i, name in enumerate(self.cost_names):
            loss_dict[f"constraint/{name}_rate"] = float(self.cost_rate[i])
        loss_dict.update(self.rollout_diagnostics())
        self.updates += 1
        self.storage.clear()
        return loss_dict

    def _value_loss(self, values, old_values, returns) -> torch.Tensor:
        if self.use_clipped_value_loss:
            clipped = old_values + (values - old_values).clamp(-self.clip_param, self.clip_param)
            return torch.max((values - returns).pow(2), (clipped - returns).pow(2)).mean()
        return (returns - values).pow(2).mean()

    # --------------------------------------------------------- modes and saving
    def train_mode(self) -> None:
        super().train_mode()
        self.cost_critic.train()

    def eval_mode(self) -> None:
        super().eval_mode()
        self.cost_critic.eval()

    def save(self) -> dict:
        saved = super().save()
        saved["cost_critic_state_dict"] = self.cost_critic.state_dict()
        saved["np3o_updates"] = self.updates
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        if (load_cfg is None or load_cfg.get("critic")) and "cost_critic_state_dict" in loaded_dict:
            self.cost_critic.load_state_dict(loaded_dict["cost_critic_state_dict"], strict=strict)
        if load_cfg is None or load_cfg.get("iteration"):
            self.updates = int(loaded_dict.get("np3o_updates", 0))
        return load_iteration
