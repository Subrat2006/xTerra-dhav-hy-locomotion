# Unit tests for the teacher network (xterra_loco/mjlab/rl/teacher.py) and the pull of a student toward it.
import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from rsl_rl.models import MLPModel  # noqa: E402

from xterra_loco.mjlab.rl.ppo import AnchorKL  # noqa: E402
from xterra_loco.mjlab.rl.teacher import TEACHER_OBS, TeacherModel, WideActor, checkpoint_shape, parse_size  # noqa: E402

_NET = {"hidden_dims": (512, 256, 128), "activation": "elu",
        "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar",
                             "std_range": (1e-6, 4.0)}}


class TeacherTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.obs = TensorDict({"actor": torch.randn(8, 360), "critic": torch.randn(8, 414)}, batch_size=[8])
        self.student = MLPModel(self.obs, {"actor": ["actor"]}, "actor", 16, **copy.deepcopy(_NET))
        self.teacher = TeacherModel(self.obs, {"actor": list(TEACHER_OBS)}, "actor", 16, **copy.deepcopy(_NET))

    def test_a_warm_started_teacher_acts_exactly_like_its_donor(self):
        with torch.no_grad():
            self.student.distribution.std_param.fill_(0.7)
        self.teacher.load_state_dict(self.student.state_dict())
        self.assertTrue(torch.equal(self.teacher(self.obs), self.student(self.obs)))
        self.assertTrue(torch.equal(self.teacher.distribution.std_param, self.student.distribution.std_param))
        self.assertGreater(sum(p.numel() for p in self.teacher.parameters()),
                           8 * sum(p.numel() for p in self.student.parameters()))
        # Once the head is trained the privileged observations change the action.
        with torch.no_grad():
            self.teacher.mlp.head.weight.normal_()
        other = self.obs.clone()
        other["critic"] = other["critic"] + 1.0
        self.assertFalse(torch.allclose(self.teacher(self.obs), self.teacher(other)))
        # Its own checkpoint loads strictly, and a network of another shape is refused.
        twin = TeacherModel(self.obs, {"actor": list(TEACHER_OBS)}, "actor", 16, **copy.deepcopy(_NET))
        twin.load_state_dict(self.teacher.state_dict())
        self.assertTrue(torch.equal(twin(self.obs), self.teacher(self.obs)))
        small = MLPModel(self.obs, {"actor": ["actor"]}, "actor", 16, **{**copy.deepcopy(_NET), "hidden_dims": (64, 64)})
        with self.assertRaises(RuntimeError):
            self.teacher.load_state_dict(small.state_dict())

    def test_input_statistics_are_learned_only_in_training(self):
        self.teacher.eval()
        self.teacher.update_normalization(self.obs)
        self.assertEqual(int(self.teacher.mlp.norm.count), 0)
        self.teacher.train()
        self.teacher.update_normalization(self.obs)
        self.assertEqual(int(self.teacher.mlp.norm.count), 8)

    def test_a_student_is_pulled_toward_the_teacher_and_the_teacher_stays_frozen(self):
        self.teacher.load_state_dict(self.student.state_dict())
        pull = AnchorKL(None, self.teacher)
        batch = SimpleNamespace(observations=self.obs)

        def loss():
            self.student.distribution.update(self.student.mlp(self.student.get_latent(self.obs)))
            return pull.compute_loss(self.student, batch, 8)

        self.assertAlmostEqual(loss().item(), 0.0, places=6)
        with torch.no_grad():
            pull.frozen.mlp.head.bias.fill_(0.5)       # the teacher now asks for other actions
        # KL between Gaussians of equal std 1: 16 dims x 0.5^2 / 2.
        value = loss()
        self.assertAlmostEqual(value.item(), 2.0, places=4)
        value.backward()
        self.assertGreater(float(self.student.mlp[-1].bias.grad.abs().sum()), 0.0)
        self.assertTrue(all(not p.requires_grad for p in pull.frozen.parameters()))
        self.assertEqual(float(self.teacher.mlp.head.bias.abs().sum()), 0.0)   # the pull holds a copy

    def test_fast_requests_are_pulled_toward_the_second_frozen_policy(self):
        from xterra_loco.mjlab.rl.ppo import ASKED_VX
        self.teacher.load_state_dict(self.student.state_dict())
        sprint, stride = copy.deepcopy(self.student), copy.deepcopy(self.student)
        with torch.no_grad():
            sprint.mlp[-1].bias.add_(0.5)              # the sprint policy asks for other actions everywhere
            stride.mlp[-1].bias.add_(1.0)              # the third policy too, by another amount
            stride.distribution.std_param.fill_(0.25)  # its own noise must not set how hard it pulls
            # Newest forward request of the 8 samples; an older frame of sample 0 says 8 m/s and must not count.
            self.obs["actor"][:, ASKED_VX] = torch.tensor([0.0, 3.0, 5.9, 6.0, 6.5, 8.0, -1.0, 5.0])
            self.obs["actor"][0, ASKED_VX - 3] = 8.0
        pull = AnchorKL(None, self.teacher, sprint, 6.0)
        self.student.distribution.update(self.student.mlp(self.student.get_latent(self.obs)))
        value = pull.compute_loss(self.student, SimpleNamespace(observations=self.obs), 8)
        # Three samples ask for 6 m/s or more: KL 2.0 each (16 dims x 0.5^2 / 2); the other five sit on the teacher.
        self.assertAlmostEqual(value.item(), 2.0 * 3 / 8, places=4)
        self.assertTrue(all(not p.requires_grad for p in pull.fast.parameters()))
        self.assertTrue(all(p.requires_grad for p in sprint.parameters()))            # the pull holds a copy
        # With a gate on the robot's own speed (entry 7 of the critic's observations, here at scale 2, 4 m/s):
        # of the three fast requests only the robots at 4 and 6 m/s count; a slow request at 6 m/s does not.
        with torch.no_grad():
            self.obs["critic"][:, 7] = 2.0 * torch.tensor([0.0, 6.0, 6.0, 3.9, 4.0, 6.0, 0.0, 0.0])
        gated = AnchorKL(None, self.teacher, sprint, 6.0, (7, 2.0 * 4.0))
        value = gated.compute_loss(self.student, SimpleNamespace(observations=self.obs), 8)
        self.assertAlmostEqual(value.item(), 2.0 * 2 / 8, places=4)
        # A third frozen policy for requests of 3 m/s or more at 2 m/s or more: it labels samples 1, 2 and 3
        # (KL 8.0 each: 16 dims x 1.0^2 / 2); the fast rule keeps samples 4 and 5; sample 7 stands still.
        three = AnchorKL(None, self.teacher, sprint, 6.0, (7, 2.0 * 4.0), (stride, 3.0, (7, 2.0 * 2.0)))
        value = three.compute_loss(self.student, SimpleNamespace(observations=self.obs), 8)
        self.assertAlmostEqual(value.item(), (8.0 * 3 + 2.0 * 2) / 8, places=4)
        self.assertTrue(all(not p.requires_grad for p in three.mid[0].parameters()))
        self.assertTrue(all(p.requires_grad for p in stride.parameters()))            # the pull holds a copy

    def test_a_frozen_policy_keeps_its_own_noise_under_the_students_ceiling(self):
        capped = MLPModel(self.obs, {"actor": ["actor"]}, "actor", 16, **{**copy.deepcopy(_NET), "distribution_cfg": {
            **_NET["distribution_cfg"], "std_range": (1e-6, 0.25)}})   # what --max_std 0.25 builds
        with torch.no_grad():
            capped.distribution.std_param.fill_(0.8)                    # a frozen policy's own noise, loaded into a copy
        pull = AnchorKL(None, capped)
        self.assertAlmostEqual(float(pull._target(pull.frozen, self.obs)[1].max()), 0.8, places=5)
        self.assertEqual(capped.distribution.std_range[1], 0.25)        # the student's own ceiling is untouched

    def test_a_larger_teacher_is_rebuilt_from_its_checkpoint(self):
        big = TeacherModel(self.obs, {"actor": list(TEACHER_OBS)}, "actor", 16, trunk=parse_size("64x3"), **copy.deepcopy(_NET))
        big.load_state_dict(self.student.state_dict())
        self.assertTrue(torch.equal(big(self.obs), self.student(self.obs)))          # still starts as its donor
        self.assertEqual(checkpoint_shape(big.state_dict()), ((512, 256, 128), (64, 3)))
        self.assertEqual(checkpoint_shape(self.teacher.state_dict()), ((512, 256, 128), (512, 2)))
        with self.assertRaises(RuntimeError):                                         # the default size cannot take it
            self.teacher.load_state_dict(big.state_dict())
        # A training run is sized through the environment (train.py --teacher_size).
        with mock.patch.dict("os.environ", {"XTERRA_TEACHER_SIZE": "96x1"}):
            sized = TeacherModel(self.obs, {"actor": list(TEACHER_OBS)}, "actor", 16, **copy.deepcopy(_NET))
        self.assertEqual(checkpoint_shape(sized.state_dict())[1], (96, 1))
        for bad in ("1024", "0x2", "axb"):
            with self.assertRaises(ValueError):
                parse_size(bad)

    def test_a_wider_student_starts_as_exactly_its_donor(self):
        with torch.no_grad():
            self.student.distribution.std_param.fill_(0.7)
        wide = WideActor(self.obs, {"actor": ["actor"]}, "actor", 16, **{**copy.deepcopy(_NET), "hidden_dims": (1024, 512, 256)})
        wide.load_state_dict(self.student.state_dict())
        self.assertTrue(torch.allclose(wide(self.obs), self.student(self.obs), atol=1e-5))
        self.assertTrue(torch.equal(wide.distribution.std_param, self.student.distribution.std_param))
        self.assertGreater(sum(p.numel() for p in wide.parameters()), 2.5 * sum(p.numel() for p in self.student.parameters()))
        # It is still the stock MLP layout, so the tools that read layer sizes from a checkpoint take it.
        self.assertEqual(set(wide.state_dict()), set(self.student.state_dict()))
        # ... here the loader of the scoring tools, the viewers and the export (the organizers' loader reads sizes the same way).
        from export_final import build_stock_actor
        net, dims = build_stock_actor({"actor_state_dict": wide.state_dict()}, "elu")
        self.assertEqual(dims, [360, 1024, 512, 256, 16])
        self.assertTrue(torch.allclose(net(self.obs["actor"]), wide(self.obs), atol=1e-6))
        # The new units are not dead: the action layer gets a gradient on them at once.
        wide(self.obs).sum().backward()
        self.assertGreater(float(wide.mlp[-1].weight.grad[:, 128:].abs().sum()), 0.0)
        # Its own checkpoint loads as it is.
        twin = WideActor(self.obs, {"actor": ["actor"]}, "actor", 16, **{**copy.deepcopy(_NET), "hidden_dims": (1024, 512, 256)})
        twin.load_state_dict(wide.state_dict())
        self.assertTrue(torch.equal(twin(self.obs), wide(self.obs)))
        # The pull toward a teacher does not care about the student's width.
        self.teacher.load_state_dict(self.student.state_dict())
        wide.distribution.update(wide.mlp(wide.get_latent(self.obs)))
        self.assertAlmostEqual(AnchorKL(None, self.teacher).compute_loss(wide, SimpleNamespace(observations=self.obs), 8).item(), 0.0, places=5)
        # A donor with another number of layers is refused (last: a refused load leaves the weights half-written).
        two = MLPModel(self.obs, {"actor": ["actor"]}, "actor", 16, **{**copy.deepcopy(_NET), "hidden_dims": (64, 64)})
        with self.assertRaises(RuntimeError):
            wide.load_state_dict(two.state_dict())


if __name__ == "__main__":
    unittest.main()
