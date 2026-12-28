"""Checks for scripts/eval_realworld.py: the compiled pitch matches the generated heights (seams included), worlds are reproducible per seed, and the latency model delays targets."""
import sys
import unittest
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO)]
import eval_realworld as rw  # noqa: E402


def ground_z(model, data, x, y):
    geomid = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(model, data, np.array([x, y, 2.0]), np.array([0, 0, -1.0]), None, 1, -1, geomid)
    return 2.0 - dist


class RealWorldEval(unittest.TestCase):
    def test_ground_matches_generated_heights_across_seams(self):
        model, _ = rw.build_world(101)
        data = mujoco.MjData(model)
        data.qpos[2] = 50.0                      # robot far above the rays
        mujoco.mj_forward(model, data)
        x = np.arange(round((rw.TRACK_M + 24) / rw.DX) + 1) * rw.DX - 4
        y = np.arange(round(2 * rw.HALF_WIDTH_M / rw.DX) + 1) * rw.DX - rw.HALF_WIDTH_M
        h = rw.pitch_heights(rw._streams(101)["pitch"], x, y)
        for xi in (0.0, 1.0, 5.9, 6.0, 6.1, 15.5, 56.0, 99.3):       # grid points; 6.0 and 56.0 are seams
            for yi in (-0.3, 0.0, 0.2):
                c, r = int(round((xi + 4) / rw.DX)), int(round((yi + rw.HALF_WIDTH_M) / rw.DX))
                self.assertAlmostEqual(ground_z(model, data, xi, yi), h[r, c], delta=2e-3,
                                       msg=f"ground at ({xi}, {yi})")
        self.assertAlmostEqual(ground_z(model, data, 0.0, 0.0), 0.0, delta=1e-3)   # level start

    def test_same_seed_same_day(self):
        _, a = rw.build_world(103)
        _, b = rw.build_world(103)
        _, c = rw.build_world(104)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_plane_ground_is_flat_and_keeps_the_robot_of_the_day(self):
        _, day = rw.build_world(103)
        model, flat = rw.build_world(103, plane=True)
        self.assertEqual(model.nhfield, 0)
        self.assertEqual(flat["relief_span_m"], 0.0)
        for key in ("payload_kg", "payload_com", "leg_friction", "wheel_drag", "rolling", "softness", "grip_mean"):
            self.assertEqual(flat[key], day[key], key)
        data = mujoco.MjData(model)
        data.qpos[2] = 50.0
        mujoco.mj_forward(model, data)
        for xi in (0.0, 37.3, 99.0):
            self.assertAlmostEqual(ground_z(model, data, xi, 1.0), 0.0, delta=1e-6)
        turf = model.geom("turf_0")
        self.assertAlmostEqual(float(turf.friction[0]), day["grip_mean"], places=6)
        self.assertAlmostEqual(float(turf.solref[0]), day["softness"], places=6)

    def test_failed_braking_and_invalid_actions_do_not_improve_finish_time(self):
        base = dict(checkpoint="a.pt", trial="dash_open@5", stop_dist_m=None, max_drift_m=0.)
        rows = [dict(base, status="no_stop", time_100m_s=20.),
                dict(base, status="invalid_action", time_100m_s=None),
                dict(base, status="finished", time_100m_s=31.)]
        summary = rw.summarize(rows)[0]
        self.assertEqual(summary["open_dash"], "1/3")
        self.assertEqual(summary["best_100m_s"], 31.)
        self.assertEqual(summary["invalid_trials"], 1)
        self.assertIsNone(summary["leg_torque_sat_pct"])

    def test_export_restores_trained_observation_statistics(self):
        import torch
        from rsl_rl.modules.normalization import EmpiricalNormalization
        from export_final import build_stock_actor

        normalizer = EmpiricalNormalization(2)
        normalizer.update(torch.tensor([[1., 2.], [3., 8.]]))
        layer = torch.nn.Linear(2, 1)
        state = {f"mlp.0.{k}": v for k, v in layer.state_dict().items()}
        state.update({f"obs_normalizer.{k}": v for k, v in normalizer.state_dict().items()})
        actor, _ = build_stock_actor({"actor_state_dict": state}, "elu")
        x = torch.tensor([[-1., 2.]])
        torch.testing.assert_close(torch.jit.script(actor)(x), layer(normalizer(x)))
        del state["obs_normalizer._std"]
        with self.assertRaises(RuntimeError):
            build_stock_actor({"actor_state_dict": state}, "elu")

    def test_latency_delays_targets(self):
        lat = rw.Latency(0.015)
        t0 = np.zeros(2)
        self.assertTrue(np.array_equal(lat(t0, 0.0), t0))
        new = np.ones(2)
        self.assertTrue(np.array_equal(lat(new, 0.02), t0))        # just sent: not yet applied
        self.assertTrue(np.array_equal(lat(new, 0.0345), t0))
        self.assertTrue(np.array_equal(lat(new, 0.0355), new))     # 15 ms later

    def test_compare_clearance_reports_a_fallen_or_invalid_speed_test(self):
        import csv
        import tempfile
        import compare_clearance as cc

        def write(path, rows):
            with path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ck = {it: f"run/model_{it}.pt" for it in cc.ITERATIONS}
            write(folder / "realworld.csv", [dict(checkpoint=ck[it], sha256=it, seed=s, trial=t, status="finished",
                                                  suite_version="realworld_v2")
                                             for it in cc.ITERATIONS for s in range(101, 116) for t in cc.TRIALS])
            write(folder / "realworld_days106-115.csv", [dict(checkpoint="", sha256="", seed=0, trial="",
                                                              status="", suite_version="")])
            speed = {100: ("ok", ""), 125: ("invalid_physics", ""), 149: ("ok", "5.0")}   # 100 fell in the speed test
            write(folder / "scorecard.csv", [dict(checkpoint=ck[it], suite_version="stability_v4", payload_kg=10,
                                                  top_cmd=8, status=speed[it][0], top_speed=speed[it][1])
                                             for it in cc.ITERATIONS])
            write(folder / "gate_box.csv", [dict(checkpoint=f"run/model_{it}", payload_kg=p, cmd_vx=c, fell=0,
                                                 self_contact_steps=0)
                                            for it in cc.ITERATIONS for p in (0, 10) for c in range(21)])
            got = cc.collect(folder)
        self.assertTrue(np.isnan(got[100]["speed"]) and got[100]["invalid"] == 0)
        self.assertEqual(got[125]["invalid"], 1)
        self.assertEqual(got[149]["speed"], 5.0)

    def test_rank_models_discounts_dash_speed_by_failures(self):
        import csv
        import tempfile
        import rank_models

        def write(path, rows):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            trial = dict(checkpoint="run/model_1.pt", status="finished")
            write(folder / "realworld/run__model_1.csv", [dict(trial, status="self_collision")] * 2 + [trial] * 103)
            write(folder / "realworld/run__model_1_summary.csv", [dict(
                checkpoint="run/model_1.pt", falls=2, invalid_trials=0, median_100m_s=25.0,
                steered_dash="30/30", push="15/15", course="15/15")])
            write(folder / "gate_box/run__model_1.csv",
                  [dict(fell=1, self_contact_steps=0, invalid="")] + [dict(fell=0, self_contact_steps=0, invalid="")] * 41)
            write(folder / "realworld/unfinished__model_2.csv", [trial])   # no gate box yet: left out
            rows = rank_models.rank(folder)
        self.assertEqual([r["model"] for r in rows], ["run/model_1"])
        self.assertAlmostEqual(rows[0]["score"], round(4.0 * (1 - 3 / 147), 3))
        self.assertEqual((rows[0]["self_collisions"], rows[0]["gate_fails"]), (2, "1/42"))

    def test_reanalysis_keeps_an_older_suite_field_csv(self):
        import tempfile
        from unittest import mock
        import experiment

        with tempfile.TemporaryDirectory() as tmp:
            ckpt, out = Path(tmp) / "model_1.pt", Path(tmp) / "model_1.csv"
            ckpt.write_bytes(b"weights")
            out.write_text("checkpoint,seed,trial,command_mps\nx,1,grass_dash,5\n")   # no suite column: legacy
            with mock.patch.object(experiment.subprocess, "run"):
                experiment._validate(ckpt, out, ["5"], ["1"])
            self.assertEqual((Path(tmp) / "model_1_legacy.csv").read_text().splitlines()[1], "x,1,grass_dash,5")
            self.assertFalse(out.exists())   # the rerun (mocked here) writes the new one


if __name__ == "__main__":
    unittest.main()
