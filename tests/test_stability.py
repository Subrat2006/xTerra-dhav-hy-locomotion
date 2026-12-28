# Regression tests for command references, curriculum safety and contact semantics.
from __future__ import annotations

import importlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from xterra_loco.velocity_reference import (
    VelocityReference, VelocityReferenceCfg, reference_from_descriptor,
    command_segment_changed, averaged_velocity_pair,
)
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import speed_from_performance
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommand, XTerraVelocityCommandCfg
from xterra_loco.mjlab.tasks.velocity.mdp import rewards, go2_parity_rewards as gpr


class Scene(dict):
    terrain = None


def command_env(n=4):
    data = NS(root_link_lin_vel_b=torch.zeros(n, 3), root_link_ang_vel_b=torch.zeros(n, 3),
              root_link_pos_w=torch.zeros(n, 3), heading_w=torch.zeros(n))
    scene = Scene(robot=NS(data=data), wheels_ground_contact=NS(data=NS(force=torch.zeros(n, 4, 3))))
    return NS(num_envs=n, device="cpu", step_dt=0.02, scene=scene,
              common_step_counter=2, episode_length_buf=torch.full((n,), 3))


class ReferenceTests(unittest.TestCase):
    def test_bounds_across_abrupt_mid_ramp_reversals(self):
        torch.manual_seed(7)
        cfg = VelocityReferenceCfg()
        ref = VelocityReference(cfg, 16)
        previous = ref.acceleration.clone()
        for i in range(400):
            if i % 19 == 0:
                goal = torch.randn(16, 3) * 3
            ref.update(goal, 0.02)
            jerk = (ref.acceleration - previous).abs() / 0.02
            self.assertTrue(bool((jerk <= torch.tensor(cfg.jerk) + 1e-3).all()))
            self.assertTrue(bool((ref.acceleration.abs() <= torch.tensor(cfg.braking) + 1e-3).all()))
            self.assertTrue(bool(torch.isfinite(ref.value).all()))
            previous = ref.acceleration.clone()

    def test_reaches_and_holds_exact_goal(self):
        ref = VelocityReference(VelocityReferenceCfg())
        goal = torch.tensor([[3., 0., 0.]])
        for _ in range(260):
            ref.update(goal, .02)
        self.assertTrue(torch.equal(ref.value, goal))
        self.assertEqual(float(ref.acceleration.abs().sum()), 0)
        ref.update(goal, .02)
        self.assertTrue(torch.equal(ref.value, goal))

    def test_subset_reset_cannot_move_other_environments(self):
        ref = VelocityReference(VelocityReferenceCfg(), 2)
        for _ in range(50):
            ref.update(torch.ones(2, 3), .02)
        keep = ref.value[1].clone()
        ref.reset(torch.tensor([0]))
        self.assertEqual(float(ref.value[0].abs().sum()), 0)
        self.assertTrue(torch.equal(ref.value[1], keep))

    def test_old_descriptor_keeps_raw_commands(self):
        self.assertIsNone(reference_from_descriptor({"schema_version": 2}))
        with self.assertRaises(ValueError):
            reference_from_descriptor({"schema_version": 3})
        with self.assertRaises(ValueError):
            VelocityReferenceCfg(jerk=(0, 1, 1))

    def test_descriptor_roundtrip_identical_trajectory(self):
        cfg = VelocityReferenceCfg()
        train = VelocityReference(cfg, 1)
        deployed = reference_from_descriptor({"schema_version": 3, "command_reference": cfg.descriptor()})
        for i in range(120):
            goal = torch.tensor([[3. if i < 51 else -1., 0., .5]])
            self.assertTrue(torch.equal(train.update(goal, .02), deployed.update(goal, .02)))

    def test_descriptor_is_plain_yaml_and_rejects_nan(self):
        import yaml
        descriptor = {"schema_version":3, "command_reference":VelocityReferenceCfg().descriptor()}
        serialized = yaml.safe_dump(descriptor)
        self.assertNotIn("!!python", serialized)
        ref = reference_from_descriptor(yaml.safe_load(serialized))
        with self.assertRaises(ValueError):
            ref.update(torch.tensor([[float('nan'),0,0]]),.02)

    def test_reference_does_not_become_raw_command(self):
        env = command_env(2)
        cfg = XTerraVelocityCommandCfg(resampling_time_range=(8., 12.), entity_name="robot",
              ranges=XTerraVelocityCommandCfg.Ranges((-0.5,0.5),(-1.,1.),(-1.,1.)))
        cfg.heading_command = False; cfg.ranges.heading = None
        cfg.reference = VelocityReferenceCfg(); cfg.rel_standing_envs = 0
        term = XTerraVelocityCommand(cfg, env)
        env.command_manager = NS(get_term=lambda _: term)
        term.time_left[:] = 100
        term.vel_command_b[:, 0] = 3
        term.compute(.02)
        self.assertTrue(bool((term.command[:, 0] < .01).all()))
        self.assertTrue(bool((term.vel_command_b[:, 0] == 3).all()))
        before = term.command.clone()
        term.compute(.02)
        self.assertTrue(bool((term.command[:, 0] > before[:, 0]).all()))
        # The actor's observation is the raw request, as at deployment.
        from xterra_loco.mjlab.tasks.velocity.mdp.observations import generated_commands
        self.assertTrue(bool((generated_commands(env, "twist")[:, 0] == 3).all()))

    def test_turn_limit_covers_braking_and_releases_after_stop(self):
        ref = VelocityReference(VelocityReferenceCfg(), 1)
        for _ in range(200):
            ref.update(torch.tensor([[3., 0., 0.]]), .02)
        peak_demand, yaws = 0.0, []
        for _ in range(300):
            ref.update(torch.tensor([[0., 0., 1.5]]), .02)
            peak_demand = max(peak_demand, float((ref.value[0, 0] * ref.value[0, 2]).abs()))
            yaws.append(float(ref.value[0, 2]))
        self.assertLessEqual(peak_demand, 2.0 + 1e-4)
        self.assertAlmostEqual(yaws[-1], 1.5, places=5)
        # Continuous, no per-step restarts: yaw never jumps.
        self.assertLess(max(abs(a - b) for a, b in zip(yaws, yaws[1:])), 0.1)

    def test_step_ramp_is_gradual_but_quick(self):
        ref = VelocityReference(VelocityReferenceCfg(), 1)
        t, speeds = 0, []
        while t < 400:
            ref.update(torch.tensor([[3., 0., 0.]]), .02)
            speeds.append(float(ref.value[0, 0])); t += 1
        accel = np.diff(speeds) / .02
        self.assertLessEqual(accel.max(), 2.5 + 1e-3)
        reach = next(i for i, v in enumerate(speeds) if v >= 2.97) * .02
        self.assertLess(reach, 2.2)

    def test_dash_and_sprint_shares_match_config(self):
        env = command_env(20000)
        cfg = XTerraVelocityCommandCfg(resampling_time_range=(8., 12.), entity_name="robot",
              ranges=XTerraVelocityCommandCfg.Ranges((-2.,5.),(-1.,1.),(-1.,1.)))
        cfg.heading_command = False; cfg.ranges.heading = None
        cfg.rel_sprint_envs = .5; cfg.rel_dash_envs = .15
        term = XTerraVelocityCommand(cfg, env)
        term.reset(None)
        self.assertAlmostEqual(float(term.is_sprint_env.float().mean()), .5, delta=.02)
        self.assertAlmostEqual(float(term.is_dash_env.float().mean()), .15, delta=.02)
        self.assertFalse(bool((term.is_sprint_env & term.is_dash_env).any()))

    def test_probe_never_exceeds_reverse_limit(self):
        env = command_env(512)
        cfg = XTerraVelocityCommandCfg(resampling_time_range=(8., 12.), entity_name="robot",
              ranges=XTerraVelocityCommandCfg.Ranges((-2.,5.),(-1.,1.),(-1.,1.)))
        cfg.heading_command = False; cfg.ranges.heading = None
        cfg.ranges.lin_vel_x = (-2., 5.)
        cfg.rel_probe_envs = 1.; cfg.rel_standing_envs = 0
        term = XTerraVelocityCommand(cfg, env)
        for _ in range(5):
            term._resample_command(torch.arange(512))
            self.assertGreaterEqual(float(term.vel_command_b[:, 0].min()), -2.)


class CurriculumTests(unittest.TestCase):
    def make(self, survived, rmse=0., samples=100, sprint=False, grace=False):
        env = command_env()
        env.max_episode_length = 1000
        if not grace:  # the start-up grace is tested on its own below
            env._xt_cap_grace_start, env._xt_cap_grace_open = 0, False
        term = NS(is_sprint_env=torch.full((4,), sprint, dtype=torch.bool),
                  cfg=NS(ranges=NS(lin_vel_x=(-2., 3.))),
                  metrics={"settled_x_cnt":torch.full((4,), float(samples)),
                           "settled_x_err2":torch.full((4,), float(samples)*rmse**2)})
        env.command_manager = NS(get_term=lambda _:term)
        env.reset_time_outs = torch.full((4,), survived, dtype=torch.bool)
        env.reset_terminated = ~env.reset_time_outs
        env._xt_speed_cap = 3.
        return env

    def advance(self, env):
        return speed_from_performance(env, torch.arange(4), "twist", .5, 5., 2.)

    def test_demotes_with_zero_tracking_exposure(self):
        env = self.make(False, samples=0)
        self.advance(env)
        self.assertAlmostEqual(env._xt_speed_cap, 2.9)
        self.assertEqual(env._xt_speed_ended, 0)

    def test_good_survival_without_exposure_cannot_promote(self):
        env = self.make(True, samples=0)
        self.advance(env); self.advance(env)
        self.assertEqual(env._xt_speed_cap, 3.)

    def test_overspeed_and_oscillation_do_not_pass(self):
        for error in (.4, 1.):
            env = self.make(True, rmse=error)
            self.advance(env); self.advance(env)
            self.assertEqual(env._xt_speed_cap, 3.)

    def test_promotion_requires_two_passing_windows(self):
        env = self.make(True, rmse=.05)
        self.advance(env); self.assertEqual(env._xt_speed_cap, 3.)
        self.advance(env); self.assertAlmostEqual(env._xt_speed_cap, 3.1)

    def test_sprint_falls_do_not_lower_survival(self):
        env = self.make(False, sprint=True)
        self.advance(env)
        self.assertEqual(env._xt_speed_cap, 3.)
        self.assertEqual(env._xt_speed_ended, 0)  # sprint episodes are not counted

    def test_start_grace_blocks_demotion_until_survival_recovers(self):
        env = self.make(False, grace=True)
        self.advance(env); self.advance(env)
        self.assertEqual(env._xt_speed_cap, 3.)  # warm-start transient: keep the cap
        env.reset_time_outs[:] = True; env.reset_terminated[:] = False
        self.advance(env)  # survival recovers: grace ends
        self.assertFalse(env._xt_cap_grace_open)
        env.reset_time_outs[:] = False; env.reset_terminated[:] = True
        self.advance(env)
        self.assertAlmostEqual(env._xt_speed_cap, 2.9)  # now a bad window demotes

    def test_start_grace_expires_after_its_episodes(self):
        env = self.make(False, grace=True)
        self.advance(env)
        env.common_step_counter += 5 * env.max_episode_length
        self.advance(env)
        self.assertAlmostEqual(env._xt_speed_cap, 2.9)

    def test_manual_reset_does_not_certify_tracking(self):
        env = self.make(True)
        env.reset_time_outs[:] = False
        env.reset_terminated[:] = False
        self.advance(env)
        self.assertEqual(env._xt_speed_atcap_n, 0)

    def test_migrates_old_endpoint_counters_and_clamps_cap(self):
        env = self.make(True, samples=0)
        env._xt_speed_atcap_n = 999999
        env._xt_speed_atcap_sum = 999999.
        env._xt_speed_cap = 7.
        self.advance(env)
        self.assertEqual(env._xt_speed_cap, 5.)
        self.assertEqual(env._xt_speed_state_version, 2)
        self.assertEqual(env._xt_speed_atcap_n, 0)


class RewardStateTests(unittest.TestCase):
    def test_ramp_is_not_a_new_command_segment(self):
        env = command_env(1)
        counter = torch.ones(1, dtype=torch.long)
        env.command_manager = NS(get_term=lambda _:NS(command_counter=counter))
        cmd = torch.ones(1, 2)
        self.assertTrue(bool(command_segment_changed(env, "twist", "_test_segment", cmd).all()))
        self.assertFalse(bool(command_segment_changed(env, "twist", "_test_segment", cmd*2).any()))
        counter += 1
        self.assertTrue(bool(command_segment_changed(env, "twist", "_test_segment", cmd*2).all()))

    def test_ema_filters_the_reference_and_velocity_together(self):
        env = command_env(1)
        env.command_manager = NS(get_term=lambda _:NS(command_counter=torch.ones(1,dtype=torch.long)))
        for i in range(30):
            env.common_step_counter = i
            x = torch.full((1, 2), i*.02)
            v, c = averaged_velocity_pair(env, "twist", x, x, 1.)
            self.assertTrue(torch.equal(v, c))
        self.assertLess(float(v[0, 0]), float(x[0, 0]))

    def test_progress_survives_continuous_reference(self):
        env = command_env(1)
        cmd = torch.tensor([[1.,0.,0.]])
        counter = torch.ones(1,dtype=torch.long)
        env.command_manager = NS(get_command=lambda _:cmd, get_term=lambda _:NS(command_counter=counter))
        score = 0.
        for i in range(20):
            cmd[:, 0] = 1+i*.01
            env.scene["robot"].data.root_link_pos_w[:, 0] = i*.02
            score += float(gpr.directional_progress(env, "twist"))
        self.assertGreater(score, 10.)

    def test_progress_recovers_after_one_nonfinite_environment(self):
        env = command_env(2)
        cmd = torch.tensor([[1., 0., 0.], [1., 0., 0.]])
        env.command_manager = NS(get_command=lambda _: cmd, get_term=lambda _: NS(command_counter=torch.ones(2)))
        pos = env.scene["robot"].data.root_link_pos_w
        for i in range(5):
            pos[:, 0] = i * env.step_dt
            if i == 1:
                pos[0, 0] = float("nan")
            score = gpr.directional_progress(env, "twist")
            self.assertTrue(torch.isfinite(score).all())
            if i in (1, 2):
                self.assertEqual(float(score[0]), 0.)
                self.assertGreater(float(score[1]), 0.)
        self.assertGreater(float(score[0]), 0.)

    def test_linear_tracking_tail_and_omni_requests(self):
        env = command_env(4000)
        cfg = XTerraVelocityCommandCfg(resampling_time_range=(8., 12.), entity_name="robot",
              ranges=XTerraVelocityCommandCfg.Ranges((-2., 5.), (-1., 1.), (-1., 1.)))
        cfg.heading_command = False
        cfg.ranges.heading = None
        cfg.rel_omni_envs = 1.
        cfg.rel_forward_envs = 1.
        cfg.rel_atcap_envs = cfg.rel_lowspeed_envs = cfg.rel_probe_envs = .5   # other lanes must stay off
        term = XTerraVelocityCommand(cfg, env)
        term.reset(None)
        vx, vy, wz = term.vel_command_b.T
        on = term.vel_command_b != 0
        # Every axis is either off or inside its band, and slow enough forward to side-step.
        self.assertTrue(((vx.abs() >= .3) & (vx.abs() <= 2.))[on[:, 0]].all())
        self.assertTrue(((vy.abs() >= .2) & (vy.abs() <= .5))[on[:, 1]].all())
        self.assertTrue(((wz.abs() >= .3) & (wz.abs() <= 1.5))[on[:, 2]].all())
        share = lambda m: float(m.float().mean())  # noqa: E731
        self.assertAlmostEqual(share(on[:, 1] & ~on[:, 0] & ~on[:, 2]), .15, delta=.03)   # pure side-step
        self.assertAlmostEqual(share(on[:, 2] & ~on[:, 0] & ~on[:, 1]), .15, delta=.03)   # turn on the spot
        self.assertAlmostEqual(share(on.all(1)), .10, delta=.03)                          # all three
        self.assertAlmostEqual(share(~on.any(1)), .15, delta=.03)                         # stop
        self.assertAlmostEqual(share(vy > 0), share(vy < 0), delta=.04)
        self.assertTrue(bool(((term.time_left >= 3.) & (term.time_left <= 6.)).all()))
        self.assertFalse(bool((term.is_standing_env | term.is_lowspeed_env | term.is_probe_env).any()))
        term.vel_command_b[:, 0] = 6.
        env.command_manager = NS(get_command=lambda _: term.vel_command_b)
        self.assertEqual(float(rewards.track_lin_vel_x_lin(env, 4., "twist").mean()), 0.)
        self.assertEqual(float(rewards.track_lin_vel_x_lin(env, 4., "twist", allow_negative=True).mean()), -.5)

    def test_stance_leg_sweep_is_not_wheel_slip(self):
        data = NS(site_quat_w=torch.tensor([[[1.,0.,0.,0.]]]),
                  site_lin_vel_w=torch.tensor([[[3.,0.,0.]]]),
                  site_ang_vel_w=torch.zeros(1,1,3), joint_vel=torch.tensor([[3./.086]]))
        asset = NS(data=data)
        slip = rewards._wheel_contact_slip(asset, NS(site_ids=[0]), NS(joint_ids=[0]), .086)
        self.assertLess(float(slip.max()), 1e-10)


class PhysicsAndEvaluationTests(unittest.TestCase):
    def test_clamped_noise_parameter_can_recover(self):
        from rsl_rl.modules.distribution import GaussianDistribution
        from xterra_loco.mjlab.rl.runner import XTerraOnPolicyRunner
        distribution=GaussianDistribution(output_dim=1, init_std=10., std_range=(1e-6,4.))
        runner=object.__new__(XTerraOnPolicyRunner)
        runner.alg=NS(_raw_actor=NS(distribution=distribution))
        runner._project_action_std()
        optimizer=torch.optim.SGD([distribution.std_param],lr=.1)
        optimizer.register_step_post_hook(lambda *_:runner._project_action_std())
        optimizer.zero_grad()
        distribution.std_param.clamp(*distribution.std_range).sum().backward()
        optimizer.step()
        self.assertLess(float(distribution.std_param.detach()),4.)

    def test_nan_in_payload_state_terminates_even_with_finite_robot(self):
        from xterra_loco.mjlab.tasks.velocity.mdp.terminations import bad_root_state
        env=command_env(2)
        raw=NS(qvel=torch.zeros(2,28),qpos=torch.zeros(2,37))
        raw.qpos[1,-1]=float('nan')
        data=env.scene['robot'].data
        data.indexing=NS(free_joint_v_adr=torch.arange(6))
        data.data=raw; data.joint_vel=torch.zeros(2,16);data.joint_pos=torch.zeros(2,16)
        env.sim=NS(data=raw)
        self.assertEqual(bad_root_state(env).tolist(),[False,True])

    def test_contact_probe_reports_upward_ground_force(self):
        from _contacts import ContactProbe
        model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <geom type="plane" size="2 2 .1"/><body pos="0 0 .09"><freejoint/>
          <geom name="wheel" type="sphere" size=".1" mass="1"/>
          </body></worldbody></mujoco>''')
        data=mujoco.MjData(model);mujoco.mj_forward(model,data)
        normal,_,force=ContactProbe(model,['wheel']).read(model,data)
        self.assertGreater(normal[0],0)
        self.assertGreater(force[0,2],0)

    def test_compiled_wheel_contacts_match_canonical_model(self):
        from mjlab.entity import Entity
        from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import get_dhav1w_robot_cfg, DHAV1W_XML
        training = Entity(get_dhav1w_robot_cfg()).spec.compile()
        canonical = mujoco.MjModel.from_xml_path(str(DHAV1W_XML))
        for leg in ("FL", "FR", "RL", "RR"):
            a = training.geom(f"{leg}_wheel_collision").id
            b = canonical.geom(f"{leg}_wheel_collision").id
            self.assertEqual(training.geom_condim[a], canonical.geom_condim[b])
            np.testing.assert_allclose(training.geom_friction[a], canonical.geom_friction[b])
            np.testing.assert_allclose(training.geom_solimp[a], canonical.geom_solimp[b])

    def test_contact_guard_is_idempotent(self):
        from mjlab.sensor.contact_sensor import ContactSensor
        from xterra_loco.mjlab.tasks.velocity.mdp import contact_nan_guard
        before = ContactSensor._extract_sensor_data
        importlib.reload(contact_nan_guard)
        self.assertIs(before, ContactSensor._extract_sensor_data)

    def test_transient_threshold_crossing_is_not_settling(self):
        from eval_policy_dhav1w import sustained_settling_time
        t = np.arange(0, 3, .02)
        v = np.zeros_like(t); v[60] = 3
        self.assertTrue(np.isnan(sustained_settling_time(t,v,3,1,3)))
        v[t>=1.5] = 3
        self.assertAlmostEqual(sustained_settling_time(t,v,3,1,3), .5)

    def test_csv_does_not_overwrite_other_loads(self):
        from scorecard_dhav1w import merge_csv
        import csv
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"scores.csv"
            row={"checkpoint":"same.pt", "top_cmd":4.5, "suite_version":"stability_v2"}
            merge_csv([{**row,"payload_kg":0}], p)
            merge_csv([{**row,"payload_kg":10}], p)
            with p.open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)

    def test_mirror_group_map_on_term_major_history(self):
        """Two frames, term-major: each term's frames are mirrored in place."""
        from xterra_loco.mjlab.rl.symmetry import _group_map
        rays = torch.tensor([[0., -1, 0], [0, 1, 0], [1, -.5, 0], [1, .5, 0]])
        scan = NS(cfg=NS(pattern=NS(generate_rays=lambda model, dev: (rays, None))))
        env = NS(scene={"scan": scan}, sim=NS(mj_model=None),
                 observation_manager=NS(active_terms={"actor": ["command", "height_scan"]},
                                        group_obs_term_dim={"actor": [(6,), (8,)]}),
                 cfg=NS(observations={"actor": NS(history_length=2, terms={
                     "command": NS(params={}), "height_scan": NS(params={"sensor_name": "scan"})})}))
        index, sign = _group_map(env, "actor")
        self.assertEqual(index.tolist(), [0, 1, 2, 3, 4, 5, 7, 6, 9, 8, 11, 10, 13, 12])
        self.assertEqual(sign.tolist(), [1, -1, -1, 1, -1, -1] + [1] * 8)
        x = torch.randn(14)
        self.assertTrue(torch.equal((x[index] * sign)[index] * sign, x))

    def test_mirror_maps_are_involutions(self):
        from xterra_loco.mjlab.rl.symmetry import mirror_actions, _FIXED
        a = torch.randn(5, 16)
        self.assertTrue(torch.equal(mirror_actions(mirror_actions(a)), a))
        m = mirror_actions(a)
        self.assertTrue(torch.equal(m[:, 4], -a[:, 0]))   # FR hip <- -FL hip
        self.assertTrue(torch.equal(m[:, 7], a[:, 3]))    # FR wheel <- FL wheel
        for name, (perm, sign) in _FIXED.items():
            x = torch.randn(len(perm))
            once = x[perm] * torch.tensor(sign, dtype=x.dtype)
            twice = once[perm] * torch.tensor(sign, dtype=x.dtype)
            self.assertTrue(torch.allclose(twice, x), name)

    def test_dash_lane_holds_cap_from_rest(self):
        env = command_env(4)
        cfg = XTerraVelocityCommandCfg(resampling_time_range=(8., 12.), entity_name="robot",
              ranges=XTerraVelocityCommandCfg.Ranges((-0.5, 2.5), (-1., 1.), (-1., 1.)))
        cfg.heading_command = False; cfg.ranges.heading = None
        cfg.rel_dash_envs = 1.0; cfg.rel_standing_envs = 1.0
        term = XTerraVelocityCommand(cfg, env)
        env.command_manager = NS(get_term=lambda _: term)
        term._resample(torch.arange(4))
        term.is_dash_env[:] = True
        term._resample_command(torch.arange(4))
        self.assertTrue(bool((term.vel_command_b[:, 0] == 2.5).all()))
        self.assertTrue(bool((term.vel_command_b[:, 1:] == 0).all()))
        self.assertFalse(bool(term.is_standing_env.any()))
        self.assertTrue(bool(term.is_atcap_env.all()))

    def test_sprint_lane_asks_above_wheel_speed_and_never_certifies(self):
        env = command_env(4)
        cfg = XTerraVelocityCommandCfg(resampling_time_range=(8., 12.), entity_name="robot",
              ranges=XTerraVelocityCommandCfg.Ranges((-0.5, 2.5), (-1., 1.), (-1., 1.)))
        cfg.heading_command = False; cfg.ranges.heading = None
        cfg.rel_sprint_envs = 1.0; cfg.rel_standing_envs = 1.0
        term = XTerraVelocityCommand(cfg, env)
        env.command_manager = NS(get_term=lambda _: term)
        term.is_sprint_env[:] = True
        term._resample_command(torch.arange(4))
        vx = term.vel_command_b[:, 0]
        # Launch segment: from rest straight into the sprint range.
        self.assertTrue(bool(((vx >= 3.5) & (vx <= 5.5)).all()))
        self.assertTrue(bool((term.vel_command_b[:, 1:] == 0).all()))
        self.assertFalse(bool(term.is_standing_env.any()))
        self.assertTrue(bool(((term.time_left >= 2.0) & (term.time_left <= 5.0)).all()))
        # Later segments vary: sprint, ease off, brake, small steering.
        term.command_counter[:] = 1
        seen = []
        for _ in range(200):
            term._resample_command(torch.arange(4))
            seen.append(term.vel_command_b.clone())
        seen = torch.cat(seen)
        self.assertTrue(bool((seen[:, 0] == 0).any()))
        self.assertTrue(bool(((seen[:, 0] > 0) & (seen[:, 0] < 3.5)).any()))
        self.assertTrue(bool((seen[:, 0] >= 3.5).any()))
        self.assertTrue(bool((seen[:, 2].abs() <= 0.25).all()) and bool((seen[:, 2] != 0).any()))
        self.assertTrue(bool((seen[:, 1] == 0).all()))

    def test_presets_preserve_contract_and_easy_population(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg, configure_training_stage
        for stage in ("rolling","robust"):
            cfg=dhav1w_phase1_highspeed_env_cfg();configure_training_stage(cfg,stage)
            self.assertEqual(cfg.observations["actor"].history_length, 6)
            self.assertIsNotNone(cfg.commands["twist"].reference)
            self.assertEqual(cfg.observations["actor"].terms["command"].func.__module__,
                             "xterra_loco.mjlab.tasks.velocity.mdp.observations")
            self.assertEqual(cfg.observations["critic"].terms["command"].func.__module__.split(".")[0], "mjlab")
            self.assertNotIn("accel_toward_command", cfg.rewards)
            terrains=cfg.scene.terrain.terrain_generator.sub_terrains
            self.assertAlmostEqual(sum(t.proportion for t in terrains.values()),1.)
            self.assertGreaterEqual(terrains["flat"].proportion,.25)

    def test_every_stage_has_ground_for_a_whole_episode_at_9_mps(self):
        # agile_v1 lost one episode end in four to robots leaving a grid with a 1 m border.
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg, configure_training_stage
        for stage in ("rolling","robust","field","sprint","stride","sprint_dr","polish","polish_dr","agile"):
            cfg=dhav1w_phase1_highspeed_env_cfg();configure_training_stage(cfg,stage)
            gen=cfg.scene.terrain.terrain_generator
            off_grid=cfg.terminations.get("out_of_terrain_bounds")
            margin=off_grid.params["margin"] if off_grid else 0.
            reach=min(gen.size)/2+gen.border_width-margin  # from the centre of an edge tile
            self.assertGreaterEqual(reach,9.*cfg.episode_length_s+.5,stage)

    def test_sprint_stage_asks_and_pays_above_wheel_speed(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg, configure_training_stage
        cfg=dhav1w_phase1_highspeed_env_cfg();configure_training_stage(cfg,"sprint")
        twist=cfg.commands["twist"]
        self.assertEqual(cfg.observations["actor"].history_length, 6)
        self.assertEqual(twist.sprint_range[1], cfg.curriculum["speed_levels"].params["x_max"])
        self.assertGreaterEqual(twist.sprint_range[1], 7.)
        self.assertGreaterEqual(twist.sprint_hold_s[0], 4.)
        lin=cfg.rewards["track_lin_vel_x_lin"]
        self.assertGreaterEqual(lin.weight/lin.params["scale"], .5)  # pay per m/s
        self.assertLessEqual(cfg.rewards["action_rate"].params["fade_floor"], .1)
        self.assertIn("self_contact", cfg.terminations)

    def test_polish_stage_keeps_speed_pay_on_field_world(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg, configure_training_stage
        sprint=dhav1w_phase1_highspeed_env_cfg();configure_training_stage(sprint,"sprint")
        field=dhav1w_phase1_highspeed_env_cfg();configure_training_stage(field,"field")
        cfg=dhav1w_phase1_highspeed_env_cfg();configure_training_stage(cfg,"polish")
        self.assertEqual(cfg.observations["actor"].history_length, 6)
        self.assertEqual(set(cfg.scene.terrain.terrain_generator.sub_terrains),
                         set(field.scene.terrain.terrain_generator.sub_terrains))   # obstacles back
        self.assertIn("dash_drift", cfg.rewards)
        self.assertEqual(cfg.commands["twist"].sprint_range, sprint.commands["twist"].sprint_range)
        self.assertEqual(cfg.rewards["track_lin_vel_x_lin"].weight, sprint.rewards["track_lin_vel_x_lin"].weight)
        self.assertIn("sprint_sweep", cfg.rewards)
        floor=lambda c: c.rewards["action_rate"].params["fade_floor"]
        self.assertLess(floor(sprint), floor(cfg)); self.assertLess(floor(cfg), floor(field))
        self.assertEqual(cfg.rewards["joint_pos_limits"].weight, 2*sprint.rewards["joint_pos_limits"].weight)
        self.assertLessEqual(cfg.commands["twist"].rel_sprint_envs+cfg.commands["twist"].rel_dash_envs, 1.)


    def test_stride_only_moves_the_wheel_overspeed_charge(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg, configure_training_stage
        sprint=dhav1w_phase1_highspeed_env_cfg();configure_training_stage(sprint,"sprint")
        cfg=dhav1w_phase1_highspeed_env_cfg();configure_training_stage(cfg,"stride")
        changed={n for n in cfg.rewards if (cfg.rewards[n].weight,cfg.rewards[n].params)!=(sprint.rewards[n].weight,sprint.rewards[n].params)}
        self.assertEqual(changed, {"wheel_speed_limit"})
        p=cfg.rewards["wheel_speed_limit"].params; start=p["soft_ratio"]*p["limits"][".*_wheel_joint"]
        self.assertAlmostEqual(start, 43.0); self.assertLess(start, 45.0)  # charged before the motor's no-load speed
        self.assertEqual(set(cfg.events), set(sprint.events)); self.assertEqual(set(cfg.terminations), set(sprint.terminations))

    def test_sprint_dr_is_sprint_plus_hardware_randomisation(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg, configure_training_stage
        sprint=dhav1w_phase1_highspeed_env_cfg();configure_training_stage(sprint,"sprint")
        cfg=dhav1w_phase1_highspeed_env_cfg();configure_training_stage(cfg,"sprint_dr")
        self.assertEqual(set(cfg.rewards)-set(sprint.rewards), {"torque_headroom"})
        self.assertEqual(set(cfg.events)-set(sprint.events), {"battery_voltage","pd_gain_error","leg_joint_friction"})
        self.assertEqual(cfg.events["battery_voltage"].params["strength_range"], (0.85, 1.05))
        self.assertEqual(set(cfg.scene.terrain.terrain_generator.sub_terrains), set(sprint.scene.terrain.terrain_generator.sub_terrains))
        same={n for n in sprint.rewards if (cfg.rewards[n].weight,cfg.rewards[n].params)==(sprint.rewards[n].weight,sprint.rewards[n].params)}
        self.assertEqual(same, set(sprint.rewards))

    def test_polish_dr_adds_only_hardware_randomisation(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg, configure_training_stage
        polish=dhav1w_phase1_highspeed_env_cfg();configure_training_stage(polish,"polish")
        cfg=dhav1w_phase1_highspeed_env_cfg();configure_training_stage(cfg,"polish_dr")
        self.assertEqual(set(cfg.rewards)-set(polish.rewards), {"torque_headroom"})
        self.assertEqual(set(cfg.events)-set(polish.events), {"pd_gain_error","leg_joint_friction"})
        self.assertNotIn("strength_range", polish.events["battery_voltage"].params)  # field/polish unchanged
        from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import WHEEL_DAMPING
        self.assertLessEqual(WHEEL_DAMPING*cfg.events["pd_gain_error"].params["kd_range"][1], 1.5)  # organizers' wheel kd cap
        lags={a.target_names_expr[0]:(a.delay_min_lag,a.delay_max_lag) for a in cfg.scene.entities["robot"].articulation.actuators}
        self.assertEqual(lags[".*_wheel_joint"], (0,4))
        self.assertEqual(cfg.observations["actor"].history_length, 6)

    def test_agile_adds_omni_lane_and_stance_charges(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg, configure_training_stage
        base=dhav1w_phase1_highspeed_env_cfg();configure_training_stage(base,"polish_dr")
        cfg=dhav1w_phase1_highspeed_env_cfg();configure_training_stage(cfg,"agile")
        self.assertEqual(set(cfg.rewards)-set(base.rewards), {"wheel_placement","hip_speed","side_step","sprint_pair","swing_height","mean_tracking","forward_wobble","fast_pay","unasked_motion","power_over_budget"})
        self.assertEqual((cfg.rewards["sprint_pair"].weight,cfg.rewards["swing_height"].weight), (0.,0.))   # off unless --reward_weight
        self.assertEqual(set(cfg.events), set(base.events))
        twist=cfg.commands["twist"]
        self.assertEqual((twist.rel_sprint_envs,twist.rel_dash_envs,twist.rel_omni_envs), (.30,.15,.30))
        self.assertEqual(base.commands["twist"].rel_omni_envs, 0.)
        changed={n for n in base.rewards if (cfg.rewards[n].weight,cfg.rewards[n].params)!=(base.rewards[n].weight,base.rewards[n].params)}
        self.assertEqual(changed, {"track_lin_vel_y_lin","track_ang_vel_z_lin","wheel_air_dwell","flat_orientation"})
        for name in ("wheel_placement","hip_speed","side_step","flat_orientation"):   # every term stays within 10 per second
            self.assertAlmostEqual(abs(cfg.rewards[name].weight)*cfg.rewards[name].params["cap"], 10.)
        self.assertEqual(cfg.events["payload"].params["empty_frac"], .25)   # one episode in four unloaded, every stage
        self.assertEqual(cfg.observations["actor"].history_length, 6)

    def test_ramps_take_their_share_of_robots(self):
        import dataclasses, math
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg, configure_training_stage, add_ramps
        cfg=dhav1w_phase1_highspeed_env_cfg();configure_training_stage(cfg,"agile")
        generator=cfg.scene.terrain.terrain_generator
        before=list(generator.sub_terrains)
        add_ramps(cfg,.15)
        tiles=generator.sub_terrains
        self.assertEqual(list(tiles), before+["ramp"])                       # old columns keep their place; levels are restored by name
        self.assertAlmostEqual(tiles["ramp"].proportion/sum(t.proportion for t in tiles.values()), .15)
        self.assertIn("ramp", cfg.events["surface"].params["football_columns"])
        self.assertEqual(cfg.scene.terrain.max_init_terrain_level, generator.num_rows-1)
        # Smooth planes of 15 deg (row 0) to 25 deg (top row): the platform sits 11 m of run above the tile edge.
        ramp=dataclasses.replace(tiles["ramp"], size=generator.size, inverted_prob=0.)
        for difficulty, deg in ((0.,15.),(1.,25.)):
            spec=mujoco.MjSpec(); spec.worldbody.add_body(name="terrain")
            out=ramp.function(difficulty, spec, np.random.default_rng(0))
            self.assertAlmostEqual(out.origin[2], 11.*math.tan(math.radians(deg)), places=2)

    def test_wheel_top_speed_is_lowered_step_by_step(self):
        # Organizers, 2026-12-03: the hardware wheel reaches 33-35 rad/s, not 40. Training lowers a band from 40 to
        # there and writes, for the robots being reset only, the joint damping at which a free wheel settles at the
        # drawn speed; XTERRA_WHEEL_TOP_SPEED gives the scoring tools the same wheel.
        import os
        from unittest import mock
        import _scene_load
        from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import DHAV1W_XML, WHEEL_JOINT_DAMPING
        from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg, configure_training_stage, add_wheel_top_speed
        self.assertAlmostEqual(xdr.wheel_damping_for_top_speed(40.), WHEEL_JOINT_DAMPING)
        for top in (33., 35.):   # the balance of the constants file: motor torque left = joint friction + damping x speed
            self.assertAlmostEqual(14.*(1-top/45.), .2+xdr.wheel_damping_for_top_speed(top)*top)
        self.assertEqual(xdr.wheel_top_speed_band(0., (33., 35.)), (40., 40.))
        self.assertEqual(xdr.wheel_top_speed_band(.5, (33., 35.)), (36.5, 37.5))
        self.assertEqual(xdr.wheel_top_speed_band(3., (33., 35.)), (33., 35.))
        self.assertEqual(xdr.wheel_top_speed.model_fields, ("dof_damping",))   # so mjlab gives each robot its own values
        lo, hi = xdr.wheel_damping_for_top_speed(35.), xdr.wheel_damping_for_top_speed(33.)
        wheel_joints = NS(name="robot", joint_ids=[3, 7, 11, 15])
        def reset(counter, fall_steps):
            damping = torch.zeros(4, 22)
            env = NS(num_envs=4, device="cpu", common_step_counter=counter, sim=NS(model=NS(dof_damping=damping)),
                     scene=Scene(robot=NS(indexing=NS(joint_v_adr=torch.arange(6, 22)))))
            xdr.wheel_top_speed(env, torch.tensor([1, 3]), (33., 35.), fall_steps, wheel_joints)
            self.assertEqual(float(damping[[0, 2]].abs().sum()+damping[:, :9].abs().sum()), 0.)   # only robots 1 and 3, only wheels
            return damping[[1, 3]][:, [9, 13, 17, 21]]
        start, end, at_once = reset(0, 14400), reset(14400, 14400), reset(0, 0)
        self.assertTrue(torch.allclose(start, torch.full((2, 4), WHEEL_JOINT_DAMPING)))        # the official wheel first
        for wheels in (end, at_once):
            self.assertTrue(bool(((wheels >= lo-1e-6) & (wheels <= hi+1e-6)).all()))
            self.assertTrue(bool((wheels == wheels[:, :1]).all()))                                # one draw per robot
        cfg=dhav1w_phase1_highspeed_env_cfg();configure_training_stage(cfg,"agile");add_wheel_top_speed(cfg,33.,35.,14400)
        self.assertEqual(cfg.events["wheel_top_speed"].params["top_speed_range"], (33., 35.))
        model = mujoco.MjModel.from_xml_path(str(DHAV1W_XML))
        wheel_dofs = [int(model.jnt_dofadr[model.joint(f"{leg}_wheel_joint").id]) for leg in ("FL", "FR", "RL", "RR")]
        before = model.dof_damping.copy()
        np.testing.assert_allclose(before[wheel_dofs], WHEEL_JOINT_DAMPING, atol=1e-7)
        with mock.patch.dict(os.environ, {"XTERRA_WHEEL_TOP_SPEED": ""}):
            np.testing.assert_array_equal(_scene_load.set_wheel_top_speed(model).dof_damping, before)
        with mock.patch.dict(os.environ, {"XTERRA_WHEEL_TOP_SPEED": "34"}):
            _scene_load.set_wheel_top_speed(model)
        np.testing.assert_allclose(model.dof_damping[wheel_dofs], xdr.wheel_damping_for_top_speed(34.))
        np.testing.assert_array_equal(np.delete(model.dof_damping, wheel_dofs), np.delete(before, wheel_dofs))

    def test_stance_charges(self):
        from xterra_loco.mjlab.tasks.velocity.mdp.rewards import wheel_placement, hip_speed, side_step
        nominal=torch.tensor([[.2,.2,-.35],[.2,-.2,-.35],[-.3,.2,-.35],[-.3,-.2,-.35]])
        cmd=torch.zeros(3,3); cmd[2,1]=.5                                    # env 2 is asked to side-step
        site=nominal.repeat(3,1,1)
        site[1:,0,1]-=.10                                                    # FL wheel 0.10 m inward in envs 1 and 2
        site[1,2,0]-=.10                                                     # RL wheel 0.10 m back: inside the stroke allowance
        data=NS(site_pos_w=site+torch.tensor([5.,3.,.4]),root_link_pos_w=torch.tensor([5.,3.,.4]).repeat(3,1),
                root_link_quat_w=torch.tensor([1.,0,0,0]).repeat(3,1),joint_vel=torch.tensor([[1.,-2.,0,0]]).repeat(3,1))
        contact=NS(compute_first_contact=lambda dt: torch.tensor([[1.,1,0,0]]).repeat(3,1),
                   data=NS(last_air_time=torch.tensor([[.25,.02,0,0]]).repeat(3,1)))
        env=NS(scene={"robot":NS(data=data),"wheels":contact},command_manager=NS(get_command=lambda _: cmd),
               step_dt=.02,_xt_wheel_nominal_b=nominal)
        axles=NS(name="robot",site_ids=[0,1,2,3]); hips=NS(name="robot",joint_ids=slice(None))
        got=wheel_placement(env,axles,"twist")
        self.assertEqual(float(got[0]), 0.)                                  # default stance is free
        self.assertAlmostEqual(float(got[1]), ((.10-.03)/.1)**2, places=5)   # only the narrow track is charged
        self.assertEqual(float(got[2]), 0.)                                  # a side-step request allows it
        data.site_pos_w[0,0,0]-=.20; cmd[0,0]=2.                             # FL wheel 0.20 m back at a 2 m/s request
        self.assertAlmostEqual(float(wheel_placement(env,axles,"twist")[0]), ((.20-.15)/.1)**2, places=4)
        cmd[0,0]=5.                                                          # a sprint request leaves room for the stroke
        self.assertEqual(float(wheel_placement(env,axles,"twist")[0]), 0.)
        cmd[0,0]=0.
        # A folded leg: RL and RR axles 0.18 m closer to the body. Only the wheel that carries load is charged.
        data.site_pos_w[0,0,0]+=.20; data.site_pos_w[0,2:,2]+=.18
        env.scene["wheels"].data.force=torch.tensor([[0.,0,50],[0,0,50],[0,0,50],[0,0,0]]).repeat(3,1,1)
        env.common_step_counter=1; env.episode_length_buf=torch.tensor([5,5,5])
        self.assertEqual(float(wheel_placement(env,axles,"twist")[0]), 0.)   # without the sensor: as before
        self.assertAlmostEqual(float(wheel_placement(env,axles,"twist",sensor_name="wheels")[0]), ((.18-.08)/.1)**2, places=4)
        data.site_pos_w[0,2:,2]-=.18
        torch.testing.assert_close(hip_speed(env,hips,"twist"), torch.tensor([5.,5.,0.]))
        # A 0.25 s step pays 1 per landing and a 0.02 s bounce costs; only under a sideways request.
        torch.testing.assert_close(side_step(env,"wheels","twist"), torch.tensor([0.,0.,(1+(.02-.08)/.17)/.02]))
        contact.data.last_air_time[:,1]=.25
        torch.testing.assert_close(side_step(env,"wheels","twist"), torch.tensor([0.,0.,2./.02]))
        cmd[0,2]=.5                                                          # half a turn request opens half the allowance
        torch.testing.assert_close(hip_speed(env,hips,"twist"), torch.tensor([2.5,5.,0.]))
        torch.testing.assert_close(side_step(env,"wheels","twist"), torch.tensor([1./.02,0.,2./.02]))

    def test_sprint_pair_and_swing_height_terms_and_reward_param(self):
        from xterra_loco.mjlab.tasks.velocity.mdp.rewards import pair_support, swing_height_excess
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg, configure_training_stage
        cfg=dhav1w_phase1_highspeed_env_cfg();configure_training_stage(cfg,"agile")
        force=torch.zeros(4,4,3)                                             # wheels FL, FR, RL, RR
        force[0,[0,3],2]=50.                                                 # env 0: FL+RR down, a diagonal pair
        force[1,[0,1],2]=50.                                                 # env 1: FL+FR down, the front pair
        force[2,[1,2],2]=50.                                                 # env 2: FR+RL down, but a slow request
        force[3,[1,2],2]=50.                                                 # env 3: FR+RL down at a sprint request
        cmd=torch.tensor([[6.,0,0],[6.,0,0],[2.,0,0],[6.,0,0]]); vel=torch.tensor([[5.,0,0],[5.,0,0],[2.,0,0],[5.,0,0]])
        heights=torch.tensor([[.086,.136,.166,.30]]).repeat(4,1)             # rolling, 5 cm lift (free), 8 cm, far too high (capped)
        env=NS(scene={"robot":NS(data=NS(root_link_lin_vel_b=vel)),"wheels_ground_contact":NS(data=NS(force=force)),
                      "foot_height_scan":NS(data=NS(heights=heights))},
               command_manager=NS(get_command=lambda _: cmd),common_step_counter=1,episode_length_buf=torch.full((4,),5))
        pair,lift=cfg.rewards["sprint_pair"],cfg.rewards["swing_height"]
        torch.testing.assert_close(pair.func(env,**pair.params), torch.tensor([1.,0.,0.,1.]))
        torch.testing.assert_close(lift.func(env,**lift.params), torch.tensor([5.,5.,0.,5.]))   # 0 + 0 + 1 + 4 per robot
        self.assertIs(pair.func, pair_support); self.assertIs(lift.func, swing_height_excess)
        # --reward_param: a function argument, a setting of the speed-fade wrapper, and a typo.
        spec = importlib.util.spec_from_file_location("xt_train", Path(__file__).resolve().parents[1] / "scripts/mjlab/train.py")
        train = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(train)
        train._set_reward_param(cfg.rewards, "sprint_lift.good_air_s=0.12")
        self.assertEqual(cfg.rewards["sprint_lift"].params["good_air_s"], .12)
        train._set_reward_param(cfg.rewards, "wheel_air_dwell.fade_floor=0.3")
        self.assertEqual(cfg.rewards["wheel_air_dwell"].params["fade_floor"], .3)
        train._set_reward_param(cfg.rewards, "wheel_placement.free_x=0.2")   # argument of the capped function
        for bad in ("sprint_lift.good_air=0.12", "no_such_term.x=1", "sprint_lift.good_air_s=nan", "sprint_lift=1"):
            with self.assertRaises(SystemExit, msg=bad):
                train._set_reward_param(cfg.rewards, bad)

    def test_torque_headroom_follows_motor_curve(self):
        from types import SimpleNamespace as NS
        from xterra_loco.mjlab.tasks.velocity.mdp.rewards import torque_headroom
        one=lambda v: torch.full((1,3),v)
        motor=NS(target_ids=[0,1,2],saturation_effort=one(10.),velocity_limit_motor=one(20.),force_limit=one(10.))
        # joint 0: 5 N.m at rest (50%), joint 1: 9.5 N.m at rest (95%), joint 2: 5 N.m at 10 rad/s along it (curve 5 -> 100%)
        robot=NS(actuators=[motor],data=NS(qfrc_actuator=torch.tensor([[5.,9.5,5.]]),joint_vel=torch.tensor([[0.,0.,10.]])))
        env=NS(scene={"robot":robot})
        got=torque_headroom(env,0.85,NS(name="robot",joint_ids=slice(None)))
        self.assertAlmostEqual(float(got), (0.95-0.85)/0.15+1.0, places=4)

    def test_mean_tracking_charges_a_steady_bias_not_a_wobble(self):
        from xterra_loco.mjlab.tasks.velocity.mdp.rewards import mean_tracking_error
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg, configure_training_stage
        # Forward-only request of 3 m/s. Robot 0 wobbles in yaw (+-0.2 rad/s, alternating each step);
        # robot 1 turns steadily at 0.05 rad/s; robot 2 also runs 0.25 m/s too fast.
        cmd = torch.tensor([[3., 0., 0.]] * 3)
        lin = torch.tensor([[3., 0., 0.], [3., 0., 0.], [3.25, 0., 0.]]); ang = torch.zeros(3, 3)
        env = NS(scene={"robot": NS(data=NS(root_link_lin_vel_b=lin, root_link_ang_vel_b=ang))}, step_dt=0.02,
                 command_manager=NS(get_command=lambda _: cmd), common_step_counter=0, episode_length_buf=torch.full((3,), 5))
        for i in range(400):
            env.common_step_counter = i
            ang[:, 2] = torch.tensor([0.2 if i % 2 else -0.2, 0.05, 0.05])
            got = mean_tracking_error(env, "twist")
            both = mean_tracking_error(env, "twist", vx_scale=0.5)
        self.assertLess(float(got[0]), 0.05)                       # the wobble averages out
        self.assertAlmostEqual(float(got[1]), 0.5, places=2)       # 0.05 rad/s over a 0.1 rad/s scale
        self.assertAlmostEqual(float(both[2] - both[1]), 0.5, places=2)   # 0.25 m/s over 0.5 m/s, only when asked for
        self.assertAlmostEqual(float(got[2]), float(got[1]), places=4)
        ang[:, 2] = 5.0                                            # a huge error is capped at 1 per axis
        for i in range(400, 800):
            env.common_step_counter = i
            got = mean_tracking_error(env, "twist")
        self.assertAlmostEqual(float(got.max()), 1.0, places=3)
        cfg = dhav1w_phase1_highspeed_env_cfg(); configure_training_stage(cfg, "agile")
        self.assertEqual(cfg.rewards["mean_tracking"].weight, 0.0)   # off unless an experiment switches it on

    def test_forward_wobble_and_fast_pay_apply_only_to_forward_requests(self):
        from xterra_loco.mjlab.tasks.velocity.mdp.rewards import fast_speed_pay, forward_wobble
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg, configure_training_stage
        # Requests: fast forward; fast forward with steering; a side-step; a turn on the spot; slow forward.
        cmd = torch.tensor([[6., 0., 0.], [6., 0., 0.2], [0., 0.5, 0.], [0., 0., 1.0], [3., 0., 0.]])
        lin = torch.tensor([[5., 0.05, 0.], [5., 0., 0.], [0., 0.1, 0.], [0., 0., 0.], [3.4, 0.5, 0.]])
        ang = torch.zeros(5, 3); ang[:, 2] = torch.tensor([0.25, 0.3, 0.4, 0.2, -2.0])
        env = NS(scene={"robot": NS(data=NS(root_link_lin_vel_b=lin, root_link_ang_vel_b=ang))},
                 command_manager=NS(get_command=lambda _: cmd))
        got = forward_wobble(env, "twist")
        self.assertAlmostEqual(float(got[0]), 0.05 / 0.2 + 0.25 / 0.5, places=5)   # every step counts, from the first cm/s
        self.assertAlmostEqual(float(got[1]), 0.1 / 0.5, places=5)                 # measured against the steering request
        self.assertEqual((float(got[2]), float(got[3])), (0.0, 0.0))               # side-steps and turns are left alone
        self.assertAlmostEqual(float(got[4]), 2.0, places=5)                       # at most 1 per axis
        pay = fast_speed_pay(env, "twist", speed_from=4.5, speed_to=6.5)
        self.assertAlmostEqual(float(pay[0]), 0.25, places=5)                      # 5 m/s, a quarter of the way from 4.5 to 6.5
        self.assertEqual(float(pay[2:].abs().sum()), 0.0)
        lin[:, 0] = 9.0                                                            # every robot far too fast
        pay = fast_speed_pay(env, "twist", speed_from=4.5, speed_to=6.5)
        self.assertAlmostEqual(float(pay[0]), 0.75, places=5)                      # counted only up to the 6 m/s request
        self.assertEqual(float(pay[4]), 0.0)                                       # a 3 m/s request earns nothing at any speed
        cfg = dhav1w_phase1_highspeed_env_cfg(); configure_training_stage(cfg, "agile")
        self.assertEqual((cfg.rewards["forward_wobble"].weight, cfg.rewards["fast_pay"].weight), (0.0, 0.0))   # off unless --reward_weight

    def test_unasked_motion_charges_only_the_axes_whose_request_is_zero(self):
        from xterra_loco.mjlab.tasks.velocity.mdp.rewards import unasked_motion
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg, configure_training_stage
        # Requests: a side-step; a turn on the spot; fast forward; standing; forward with a side-step and a turn.
        cmd = torch.tensor([[0., 1., 0.], [0., 0., 1.], [7., 0., 0.], [0., 0., 0.], [2., 0.5, 1.]])
        lin = torch.tensor([[0.2, 0.9, 0.], [-0.1, 0.05, 0.], [5.8, -0.1, 0.], [0., 0., 0.], [1., 3., 0.]])
        ang = torch.zeros(5, 3); ang[:, 2] = torch.tensor([-0.3, 0.8, 0.3, 5.0, 3.0])
        env = NS(scene={"robot": NS(data=NS(root_link_lin_vel_b=lin, root_link_ang_vel_b=ang))},
                 command_manager=NS(get_command=lambda _: cmd))
        got = unasked_motion(env, "twist")
        self.assertAlmostEqual(float(got[0]), 0.2 / 0.5 + 0.3 / 1.0, places=5)    # forward creep and yaw; the side-step itself is free
        self.assertAlmostEqual(float(got[1]), 0.1 / 0.5 + 0.05 / 0.5, places=5)   # either sign counts; the turn itself is free
        self.assertAlmostEqual(float(got[2]), 0.1 / 0.5 + 0.3 / 1.0, places=5)    # forward speed is free under a forward request
        self.assertAlmostEqual(float(got[3]), 1.0, places=5)                      # at most 1 per axis
        self.assertEqual(float(got[4]), 0.0)                                      # every axis asked: nothing to charge
        self.assertAlmostEqual(float(unasked_motion(env, "twist", vx_scale=0.0)[0]), 0.3, places=5)   # a scale of 0 leaves the axis out
        free = unasked_motion(env, "twist", free=0.1)
        self.assertAlmostEqual(float(free[0]), 0.1 / 0.5 + 0.2 / 1.0, places=5)   # only the speed above the free part is charged
        self.assertAlmostEqual(float(free[1]), 0.0, places=5)                     # at or under the free part: nothing
        cfg = dhav1w_phase1_highspeed_env_cfg(); configure_training_stage(cfg, "agile")
        self.assertEqual(cfg.rewards["unasked_motion"].weight, 0.0)               # off unless --reward_weight

    def test_power_over_budget_charges_only_what_is_drawn_above_the_budget(self):
        from xterra_loco.mjlab.tasks.velocity.mdp.rewards import power_over_budget
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg, configure_training_stage
        # Two joints: under the budget; 1200 W with a braking joint that must not hide it; far over; braking only.
        tau = torch.tensor([[40., 40.], [60., -50.], [100., 100.], [-40., -40.]])
        vel = torch.tensor([[5., 10.], [20., 10.], [50., 50.], [10., 10.]])
        env = NS(scene={"robot": NS(data=NS(qfrc_actuator=tau, joint_vel=vel))})
        got = power_over_budget(env, budget_w=800.0)
        self.assertEqual(float(got[0]), 0.0)                                      # 600 W
        self.assertAlmostEqual(float(got[1]), 0.5, places=5)                      # 1200 W; the braking 500 W is not subtracted
        self.assertEqual((float(got[2]), float(got[3])), (2.0, 0.0))              # at most 2; braking draws nothing
        cfg = dhav1w_phase1_highspeed_env_cfg(); configure_training_stage(cfg, "agile")
        self.assertEqual(cfg.rewards["power_over_budget"].weight, 0.0)            # off unless --reward_weight

    def test_fast_off_keeps_a_charge_below_the_fast_request_and_removes_it_from_there(self):
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg, configure_training_stage
        spec = importlib.util.spec_from_file_location("xt_train", Path(__file__).resolve().parents[1] / "scripts/mjlab/train.py")
        train = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(train)
        cfg = dhav1w_phase1_highspeed_env_cfg(); configure_training_stage(cfg, "agile")
        cfg.rewards["forward_wobble"].weight = -2.0
        plain = cfg.rewards["forward_wobble"]
        for name in ("forward_wobble", "mean_tracking", "torque_headroom"):   # the three terms of the split run
            train._switch_off_above(cfg.rewards, name, 6.0)
        term = cfg.rewards["forward_wobble"]
        self.assertEqual(term.weight, -2.0)
        # Forward commands of 3, 5.8, 5.9, 6 and 8 m/s with the robot at 5 m/s, and 8 m/s with the robot still at 1 m/s.
        cmd = torch.zeros(6, 3); cmd[:, 0] = torch.tensor([3., 5.8, 5.9, 6., 8., 8.])
        lin = torch.zeros(6, 3); lin[:, 0] = torch.tensor([3., 5., 5., 5., 5., 1.]); lin[:, 1] = 0.1
        env = NS(scene={"robot": NS(data=NS(root_link_lin_vel_b=lin, root_link_ang_vel_b=torch.zeros(6, 3)))},
                 command_manager=NS(get_command=lambda _: cmd), common_step_counter=1, step_dt=0.02,
                 episode_length_buf=torch.full((6,), 5))
        full = plain.func(env, **plain.params)                                     # 0.1 m/s sideways: 0.5 each
        torch.testing.assert_close(term.func(env, **term.params), full * torch.tensor([1., 1., .5, 0., 0., 1.]))
        # --fast_speed 4: under an 8 m/s command the charge is whole up to 3 m/s of the robot's own speed and off from 4.
        gated = {**cfg.rewards, "forward_wobble": plain}
        train._switch_off_above(gated, "forward_wobble", 6.0, 4.0)
        cmd = torch.zeros(5, 3); cmd[:, 0] = 8.0
        lin = torch.zeros(5, 3); lin[:, 0] = torch.tensor([2.9, 3., 3.5, 4., 5.]); lin[:, 1] = 0.1
        env = NS(scene={"robot": NS(data=NS(root_link_lin_vel_b=lin, root_link_ang_vel_b=torch.zeros(5, 3)))},
                 command_manager=NS(get_command=lambda _: cmd), common_step_counter=1, step_dt=0.02,
                 episode_length_buf=torch.full((5,), 5))
        term = gated["forward_wobble"]
        torch.testing.assert_close(term.func(env, **term.params), plain.func(env, **plain.params) * torch.tensor([1., 1., .5, 0., 0.]))
        for bad, speed in (("forward_wobble", 6.0), ("no_such_term", 6.0), ("action_rate", 6.0), ("fast_pay", None)):
            with self.assertRaises(SystemExit, msg=bad):   # wrapped twice, unknown, already faded by the stage, no --fast_from
                train._switch_off_above(cfg.rewards, bad, speed)

    def test_noise_ceiling_falls_by_the_same_ratio_then_holds(self):
        from xterra_loco.mjlab.rl.ppo import XTerraPPO
        # A policy whose largest noise value is 2.4; --max_std 0.25 --max_std_fall 100.
        dist = NS(std_param=torch.tensor([0.7, 2.4]), std_range=[1e-6, 4.0])
        alg = NS(std_fall=(0.25, 100), updates=0, _std_fall_start=None, _raw_actor=NS(distribution=dist))
        seen = []
        for i in range(150):
            alg.updates = i
            XTerraPPO._lower_std_ceiling(alg)
            dist.std_param.clamp_(max=dist.std_range[1])                          # what the runner's hook does
            seen.append(dist.std_range[1])
        self.assertAlmostEqual(seen[0], 2.4 * (0.25 / 2.4) ** 0.01, places=5)     # no cut at the start: one step down
        self.assertTrue(all(a > b for a, b in zip(seen[:99], seen[1:100])))       # falling ...
        self.assertAlmostEqual(seen[1] / seen[0], seen[60] / seen[59], places=5)  # ... by the same ratio each update
        self.assertAlmostEqual(seen[99], 0.25, places=6)                          # reached after 100 updates
        self.assertEqual(seen[149], seen[99])                                     # then held
        self.assertAlmostEqual(float(dist.std_param.max()), 0.25, places=6)
        self.assertEqual(XTerraPPO.std_fall, None)                                # off unless train.py sets it

    def test_axle_clearance_charges_only_close_same_side_axles(self):
        from xterra_loco.mjlab.tasks.velocity.mdp.rewards import axle_clearance
        from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg, configure_training_stage
        names=("FL_axle","FR_axle","RL_axle","RR_axle")
        # env 0: left axles 0.30 m apart, right 0.172 m (touching); env 1: left 0.211 m (halfway), right 0.5 m
        pos=torch.zeros(2,4,3); pos[0,2,0]=-0.30; pos[0,3,0]=-0.172; pos[1,2,0]=-0.211; pos[1,3,0]=-0.5
        env=NS(scene={"robot":NS(site_names=names,data=NS(site_pos_w=pos))})
        got=axle_clearance(env)
        self.assertAlmostEqual(float(got[0]), 1.0, places=4)
        self.assertAlmostEqual(float(got[1]), 0.25, places=2)
        cfg=dhav1w_phase1_highspeed_env_cfg();configure_training_stage(cfg,"sprint_dr")
        term = cfg.rewards["axle_clearance"]
        self.assertEqual(term.weight, 0.0)
        pos.zero_()  # both same-side pairs deeply overlap
        self.assertTrue((term.func(env, **term.params) == 1.).all())
        # --reward_weight: a 0-weight term keeps its shape cap; a stage-scaled term keeps its weighted limit.
        spec = importlib.util.spec_from_file_location("xt_train", Path(__file__).resolve().parents[1] / "scripts/mjlab/train.py")
        train = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(train)
        train._set_reward_weight(term, -20.)
        self.assertEqual((term.weight, term.params["cap"]), (-20., 1.))
        scaled = NS(weight=-10., params={"capped_func": None, "cap": 2.})  # limit 20 per second
        train._set_reward_weight(scaled, -5.)
        self.assertEqual(scaled.params["cap"] * 5., 20.)


class TerrainLevelCheckpointTests(unittest.TestCase):
    """Terrain levels survive save/restore across robot counts and terrain mixes."""

    @staticmethod
    def _terrain(types, names, rows=20):
        types = torch.tensor(types)
        origins = torch.arange(rows * len(names) * 3, dtype=torch.float).reshape(rows, len(names), 3)
        return NS(cfg=NS(terrain_generator=NS(sub_terrains={n: None for n in names})),
                  terrain_types=types, terrain_levels=torch.zeros_like(types),
                  terrain_origins=origins, max_terrain_level=rows, env_origins=torch.zeros(len(types), 3))

    def test_round_trip_by_name_and_spread_fallback(self):
        from xterra_loco.mjlab.rl.runner import restore_terrain, terrain_state
        donor = self._terrain([0, 0, 1, 1], ["flat", "turf"])
        donor.terrain_levels[:] = torch.tensor([12, 14, 19, 19])
        saved = terrain_state(donor)
        self.assertEqual(sorted(saved), ["flat", "turf"])
        # More robots, columns in another order, one column the donor never had.
        new = self._terrain([0, 0, 0, 1, 1, 2], ["turf", "flat", "ledges"], rows=18)
        restore_terrain(new, saved)
        self.assertTrue(set(new.terrain_levels[:3].tolist()) <= {17})       # turf 19 clamped to 18 rows
        self.assertTrue(set(new.terrain_levels[3:5].tolist()) <= {12, 14})  # flat drawn from donor's flat
        self.assertEqual(int(new.terrain_levels[5]), 0)                     # ledges keeps its start
        self.assertTrue(torch.equal(new.env_origins, new.terrain_origins[new.terrain_levels, new.terrain_types]))
        old = self._terrain([0] * 400, ["flat"])
        restore_terrain(old, None)
        self.assertGreater(float(old.terrain_levels.float().mean()), 5.0)   # spread over all 20 rows
        self.assertEqual(restore_terrain(None, saved), "no terrain curriculum")


if __name__ == "__main__":
    unittest.main()
