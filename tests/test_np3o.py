# Checks that NP3O (xterra_loco/mjlab/rl/np3o.py) runs on rsl-rl's storage and pushes the policy off a costly action.
from __future__ import annotations

from types import SimpleNamespace as NS
import tempfile
import unittest

import torch
from tensordict import TensorDict

from xterra_loco.mjlab.rl.np3o import NP3O


def _cfg():
    model = {"class_name": "MLPModel", "hidden_dims": (32, 32), "activation": "elu", "obs_normalization": False}
    return {
        "algorithm": {"class_name": "xterra_loco.mjlab.rl.np3o:NP3O", "learning_rate": 3e-3, "num_mini_batches": 2,
                      "num_learning_epochs": 4, "rnd_cfg": None, "symmetry_cfg": None, "entropy_coef": 0.0},
        "actor": {**model, "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.5,
                                                "std_type": "scalar"}},
        "critic": dict(model),
        "obs_groups": {"actor": ["actor"], "critic": ["critic"]},
        "num_steps_per_env": 8,
        "multi_gpu": None,
    }


class NP3OTests(unittest.TestCase):
    def test_constraint_moves_policy_off_costly_action_and_round_trips(self):
        torch.manual_seed(0)
        n, steps = 128, 8
        metrics = NS(active_terms=["other", "cost_a0_positive"], _step_values=torch.zeros(n, 2))
        env = NS(num_envs=n, num_actions=2, unwrapped=NS(metrics_manager=metrics))
        obs = TensorDict({"actor": torch.randn(n, 3), "critic": torch.randn(n, 4)}, batch_size=[n])
        alg = NP3O.construct_algorithm(obs, env, _cfg(), "cpu")
        self.assertEqual(alg.storage.values.shape[-1], 2)

        def mean_a0():
            return float(alg.actor(obs)[:, 0].mean().detach())

        start = mean_a0()
        for _ in range(40):
            with torch.inference_mode():
                for _ in range(steps):
                    actions = alg.act(obs)
                    # Reward is flat, so only the constraint (cost 1 when action 0 > 0) shapes the policy.
                    metrics._step_values[:, 1] = (actions[:, 0] > 0).float()
                    alg.process_env_step(obs, torch.ones(n), torch.zeros(n, dtype=torch.long), {})
                alg.compute_returns(obs)
            losses = alg.update()
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in losses.values()))
        self.assertLess(mean_a0(), start - 0.3)
        self.assertLess(losses["constraint/a0_positive_rate"], 0.3)

        with tempfile.TemporaryDirectory() as d:
            torch.save(alg.save(), f"{d}/m.pt")
            other = NP3O.construct_algorithm(obs, env, _cfg(), "cpu")
            other.load(torch.load(f"{d}/m.pt", weights_only=False), None, True)
        self.assertEqual(other.updates, alg.updates)
        for a, b in zip(alg.cost_critic.parameters(), other.cost_critic.parameters()):
            self.assertTrue(torch.equal(a, b))

    def test_timeout_uses_post_action_value_and_excludes_overlapping_failure(self):
        from xterra_loco.mjlab.rl.ppo import EpisodeEndRecorder, XTerraPPO

        trunc = torch.tensor([True, True, False])
        failed = torch.tensor([False, True, True])
        causes = {"time_out": trunc, "fell_over": failed}
        final = torch.tensor([[3.], [4.], [5.]])
        env = NS(cfg=NS(is_finite_horizon=False), extras={"log": {}},
                 sim=NS(forward=lambda: None, sense=lambda: None),
                 observation_manager=NS(compute_group=lambda *a, **kw: final),
                 termination_manager=NS(active_terms=list(causes), get_term=causes.__getitem__),
                 command_manager=NS(get_term=lambda _: NS(is_sprint_env=failed)),
                 reset_time_outs=trunc, reset_terminated=failed)
        recorder = EpisodeEndRecorder(None, env)
        recorder.record_pre_reset(torch.arange(3))
        final.zero_()  # the simulator has auto-reset by the time PPO receives extras
        recorder.record_post_step()
        self.assertEqual(int(env.extras["log"]["ResetCount/all/timeout_and_failure"]), 1)
        self.assertEqual(int(env.extras["log"]["ResetCount/sprint/failed"]), 2)
        metrics = NS(active_terms=["cost_torque"], _step_values=torch.full((3, 1), 0.25))
        wrapped = NS(num_envs=3, num_actions=2, unwrapped=NS(metrics_manager=metrics))
        obs = TensorDict({"actor": torch.zeros(3, 2), "critic": torch.zeros(3, 1)}, batch_size=[3])
        for cls in (XTerraPPO, NP3O):
            cfg = _cfg()
            cfg["algorithm"]["class_name"] = f"{cls.__module__}:{cls.__name__}"
            alg = cls.construct_algorithm(obs, wrapped, cfg, "cpu")
            env.extras["time_outs"] = trunc
            with torch.no_grad():
                alg.act(obs)
                alg.critic.forward = lambda x: x["critic"]
                if cls is NP3O:
                    alg._cost_values = lambda x: 2 * x["critic"]
                alg.process_env_step(obs, torch.ones(3), torch.ones(3, dtype=torch.long), env.extras)
            torch.testing.assert_close(alg.storage.rewards[0, :, 0], torch.tensor([1 + 3 * alg.gamma, 1., 1.]))
            if cls is NP3O:
                torch.testing.assert_close(alg.costs[0, :, 0], torch.tensor([.25 + 6 * alg.gamma, .25, .25]))
        recorder.record_post_step()
        self.assertIsNone(env.extras["terminal_critic"])

    def test_anchor_holds_the_policy_and_critic_warmup_freezes_the_actor(self):
        from xterra_loco.mjlab.rl.ppo import XTerraPPO

        def train(updates, coef=0.0, fade=0, warmup=0):
            torch.manual_seed(0)
            n, steps = 128, 8
            obs = TensorDict({"actor": torch.randn(n, 3), "critic": torch.randn(n, 4)}, batch_size=[n])
            cfg = _cfg()
            cfg["algorithm"]["class_name"] = "xterra_loco.mjlab.rl.ppo:XTerraPPO"
            alg = XTerraPPO.construct_algorithm(obs, NS(num_envs=n, num_actions=2), cfg, "cpu")
            start = alg.actor(obs).detach().clone()
            critic_start = [p.detach().clone() for p in alg.critic.parameters()]
            if coef:
                alg.set_anchor(coef, fade)
            alg.critic_warmup = warmup
            for _ in range(updates):
                with torch.inference_mode():
                    for _ in range(steps):
                        actions = alg.act(obs)
                        # The reward is action 0, so plain PPO keeps pushing it up.
                        alg.process_env_step(obs, actions[:, 0].clone(), torch.zeros(n, dtype=torch.long), {})
                    alg.compute_returns(obs)
                losses = alg.update()
            critic_moved = any(not torch.equal(a, b) for a, b in zip(critic_start, alg.critic.parameters()))
            return float((alg.actor(obs) - start).abs().mean()), losses, critic_moved, alg

        free, losses, _, _ = train(20)
        self.assertNotIn("anchor_kl", losses)
        held, losses, _, alg = train(20, coef=5.0)
        self.assertLess(held, 0.5 * free)                      # the pull keeps the policy near its start
        self.assertGreater(losses["anchor_kl"], 0.0)
        self.assertEqual(losses["anchor_coef"], 5.0)
        self.assertFalse(any(p.requires_grad for p in alg.symmetry.frozen.parameters()))
        _, losses, _, _ = train(6, coef=5.0, fade=4)
        self.assertEqual(losses["anchor_coef"], 0.0)           # faded out after 4 updates
        frozen, _, critic_moved, alg = train(3, warmup=3)
        self.assertEqual(frozen, 0.0)                          # the actor did not move at all
        self.assertTrue(critic_moved)
        self.assertEqual(alg.schedule, "adaptive")
        self.assertEqual(alg.optimizer.param_groups[0]["lr"], alg.learning_rate)
        released, _, _, _ = train(4, warmup=3)
        self.assertGreater(released, 0.0)                      # the fourth update trains the actor again

    def test_nonfinite_terminal_value_drops_only_that_bootstrap(self):
        from xterra_loco.mjlab.rl.ppo import XTerraPPO

        obs = TensorDict({"actor": torch.zeros(2, 2), "critic": torch.tensor([[3.], [float("nan")]])}, batch_size=[2])
        cfg = _cfg()
        cfg["algorithm"]["class_name"] = "xterra_loco.mjlab.rl.ppo:XTerraPPO"
        alg = XTerraPPO.construct_algorithm(obs, NS(num_envs=2, num_actions=2), cfg, "cpu")
        ids, values = alg.timeout_values({"time_outs": None, "terminal_critic": (torch.arange(2), obs)},
                                         lambda x: x["critic"])
        self.assertEqual(ids.tolist(), [0])
        self.assertEqual(values.tolist(), [[3.]])
        self.assertEqual(int(alg.nonfinite_terminal), 1)

    def test_costs_count_the_violating_share_of_joints(self):
        from xterra_loco.mjlab.tasks.velocity.mdp import costs

        four = lambda v: torch.full((1, 4), v)
        motor = NS(target_ids=[0, 1, 2, 3], saturation_effort=four(10.0), velocity_limit_motor=four(20.0),
                   force_limit=four(10.0), stiffness=four(10.0), damping=four(0.0))
        data = NS(
            # position limits +-1: joints 1 and 2 are outside
            joint_pos=torch.tensor([[0.0, 1.1, -1.2, 0.5]]),
            soft_joint_pos_limits=torch.tensor([[[-1.0, 1.0]] * 4]),
            # 0.95 * 20 = 19 rad/s: joints 1 and 2 are over, in either direction
            joint_vel=torch.tensor([[0.0, 19.5, -20.0, 10.0]]),
            # PD demand 10 * (target - pos) = 9.6, 1, -1, 5 N.m. Curve bound at each speed: 10 at rest
            # (inside), 0.25 at +19.5 rad/s (past), 0 backward at -20 (past), 5 at +10 (exactly on it).
            joint_pos_target=torch.tensor([[0.96, 1.2, -1.3, 1.0]]),
            joint_vel_target=torch.zeros(1, 4),
            joint_effort_target=torch.zeros(1, 4),
            qfrc_actuator=torch.zeros(1, 4),
        )
        cmd = NS(position_target=data.joint_pos_target.clone(), velocity_target=data.joint_vel_target,
                 effort_target=data.joint_effort_target, pos=data.joint_pos, vel=data.joint_vel)
        motor.demand_excess = torch.zeros_like(data.joint_pos, dtype=torch.bool)
        motor.near_limit = torch.zeros_like(motor.demand_excess)
        applied = costs.MeasuredDcMotor.control_law(vars(motor), cmd)
        self.assertTrue(torch.allclose(applied, torch.tensor([[9.6, 0.25, 0., 5.]]), atol=1e-5))
        # The active motor decision survives a fresh target arriving before the cost is read.
        data.joint_pos_target.copy_(data.joint_pos)
        env = NS(scene={"robot": NS(actuators=[motor], data=data)})
        joints = NS(name="robot", joint_ids=slice(None))
        self.assertAlmostEqual(float(costs.joint_pos_violation(env, joints)), 0.5)
        self.assertAlmostEqual(float(costs.joint_vel_violation(env, joints, ratio=0.95)), 0.5)
        self.assertAlmostEqual(float(costs.torque_demand_excess(env, joints)), 0.5)
        self.assertAlmostEqual(float(costs.torque_near_limit(env, joints)), 0.75)


if __name__ == "__main__":
    unittest.main()
