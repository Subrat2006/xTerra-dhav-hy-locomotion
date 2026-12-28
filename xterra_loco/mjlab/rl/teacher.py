# Teacher policy for teacher-student training: the deploy actor's network plus a larger residual
# network that also reads the critic's (privileged) observations. Used by train.py --teacher.
# Also the wider deploy actor a student may use (train.py --actor_hidden_dims).
"""The teacher is trained with PPO like any actor; a student (the plain deploy actor) is then
trained on its own rollouts with a pull toward the teacher (train.py --distill_from).

    action mean = base(actor obs) + trunk(actor obs + critic obs)

* ``base`` is the deploy actor's own MLP, so a warm start from a deploy checkpoint fills it.
* ``trunk`` is new: running input normalization, a linear embedding, residual feed-forward blocks
  (LayerNorm, Linear, SiLU, Linear, each added to its input), LayerNorm, and a linear head that
  starts at zero. A freshly warm-started teacher therefore acts exactly like its donor, and
  learns from there what the privileged observations are worth.

Teacher checkpoints need the critic's observations, so the scoring tools cannot run them.

``WideActor`` is the student's side: the deploy actor with wider hidden layers. It stays a plain
MLP, and a narrower checkpoint is placed inside it so that it starts as exactly that policy.
"""

import os

from torch import nn
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization

# The teacher's input: what the deploy actor sees first, then the critic's observations.
TEACHER_OBS = ("actor", "critic")
# Width x residual blocks of the trunk (train.py --teacher_size). The default has about 2.5 M new weights
# (the deploy actor has 0.35 M) and is sized for the 8 GB laptop GPU: at 1024 robots the update peaks at
# 5.9 GB with --num_mini_batches 8; three blocks at 4 mini-batches took 7.7 GB. 1024x4 has 17.6 M.
_SIZE_ENV, _DEFAULT_SIZE, _EXPANSION = "XTERRA_TEACHER_SIZE", "512x2", 2


def parse_size(text: str) -> tuple[int, int]:
    """'1024x4' -> (1024, 4): trunk width and number of residual blocks."""
    width, blocks = (int(v) for v in text.lower().split("x"))
    if width < 1 or blocks < 1:
        raise ValueError(text)
    return width, blocks


def checkpoint_shape(state_dict) -> tuple[tuple[int, ...], tuple[int, int]]:
    """Hidden sizes of the base network and (width, blocks) of the trunk of the teacher that wrote ``state_dict``."""
    base = sorted((int(k.split(".")[2]), v.shape[0]) for k, v in state_dict.items()
                  if k.startswith("mlp.base.") and k.endswith(".weight"))
    blocks = len({k.split(".")[2] for k in state_dict if k.startswith("mlp.blocks.")})
    return tuple(n for _, n in base[:-1]), (state_dict["mlp.embed.weight"].shape[0], blocks)


class _Block(nn.Module):
    def __init__(self, width: int, expansion: int):
        super().__init__()
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, expansion * width), nn.SiLU(),
                                nn.Linear(expansion * width, width))

    def forward(self, h):
        return h + self.ff(h)


class ResidualNet(nn.Module):
    def __init__(self, base: nn.Module, in_dim: int, base_dim: int, out_dim: int, width: int, blocks: int):
        super().__init__()
        self.base, self.base_dim = base, base_dim
        self.norm = EmpiricalNormalization(in_dim)
        self.embed = nn.Linear(in_dim, width)
        self.blocks = nn.Sequential(*(_Block(width, _EXPANSION) for _ in range(blocks)))
        self.out_norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, out_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        # Contact forces reach +-100 raw; the clamp keeps a rare spike from swamping the embedding.
        h = self.embed(self.norm(x).clamp(-10.0, 10.0))
        return self.base(x[..., :self.base_dim]) + self.head(self.out_norm(self.blocks(h)))


class TeacherModel(MLPModel):
    """rsl-rl actor model whose ``mlp`` is a ResidualNet. Its first obs group must be the deploy actor's."""

    def __init__(self, obs, obs_groups, obs_set, output_dim, trunk: tuple[int, int] | None = None, **kwargs):
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)   # builds self.mlp as the base MLP
        # rsl-rl builds the model from fixed settings, so a training run gets its size from the environment.
        width, blocks = trunk or parse_size(os.environ.get(_SIZE_ENV, _DEFAULT_SIZE))
        self.mlp = ResidualNet(self.mlp, self.obs_dim, self._get_latent_dim(), self.mlp[-1].out_features, width, blocks)

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        groups, dim = super()._get_obs_dim(obs, obs_groups, obs_set)
        self._base_dim = obs[groups[0]].shape[-1]
        return groups, dim

    def _get_latent_dim(self) -> int:
        return self._base_dim

    def update_normalization(self, obs) -> None:
        self.mlp.norm.update(self.get_latent(obs))

    def load_state_dict(self, state_dict, strict: bool = True, **kwargs):
        # A deploy actor's checkpoint (keys mlp.0.weight, ...) fills the base; the trunk keeps its zero start.
        if "mlp.0.weight" in state_dict:
            trunk = {k: v for k, v in self.state_dict().items() if not k.startswith(("mlp.base.", "distribution."))}
            donor = {k.replace("mlp.", "mlp.base.", 1) if k.startswith("mlp.") else k: v for k, v in state_dict.items()}
            state_dict = {**trunk, **donor}
        return super().load_state_dict(state_dict, strict=strict, **kwargs)


def _embed(small, big):
    """Place a narrower layer inside a wider one so that the old units compute what they did."""
    if small.dim() != big.dim() or any(s > b for s, b in zip(small.shape, big.shape)):
        return small                                      # not a narrower layer: the strict load reports it
    out = big.clone()                                     # new units keep their fresh weights
    if small.dim() == 2:
        out[:small.shape[0], small.shape[1]:] = 0.0       # old units (and the action outputs) ignore the new ones
        out[:small.shape[0], :small.shape[1]] = small
    else:
        out[:small.shape[0]] = small
    return out


class WideActor(MLPModel):
    """The deploy actor with wider hidden layers: the same plain MLP, so every tool reads its sizes from the checkpoint.

    A checkpoint with narrower layers (the same number of them) is placed inside: old units keep their weights
    and ignore the new units, so the wide actor starts as exactly its donor and learns to use the rest.
    """

    def load_state_dict(self, state_dict, strict: bool = True, **kwargs):
        own = self.state_dict()
        state_dict = {k: _embed(v, own[k]) if k.startswith("mlp.") and k in own and v.shape != own[k].shape else v
                      for k, v in state_dict.items()}
        return super().load_state_dict(state_dict, strict=strict, **kwargs)
