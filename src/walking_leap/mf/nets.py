"""Networks of the model-free baselines and their export for the evaluation scripts.

The actors read exactly what ``wm.model.Actor`` reads (295 numbers: command, gait clock,
gyro, gravity, joints, joint speeds and last action, five steps) through the same input
normalizer and hidden layers. TD3 and SAC bound their actions with a tanh scaled per
joint by ``bound`` (``action_bound``: 1 rad from the stance, symmetric, so that action 0
is still the stance); PPO uses ``wm.model.Actor`` unchanged. FastTD3 and FastSAC use
the same two actors (FastSAC samples with ``scaled_squashed_sample``, holosoma's
convention) and the categorical twin critics ``DistQ``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from walking_leap.env_cfg import ACTION_SCALE
from walking_leap.wm import state as st
from walking_leap.wm.commands import KEYS
from walking_leap.wm.model import CRITIC_IN, Normalizer, mlp

ACTOR_IN = st.HISTORY * st.FRAME_DIM


def action_bound(hand: st.Hand, limit: float = 4.0) -> torch.Tensor:
  """Per joint, the bound of the squashed actions [16]: ``limit`` action units (4.0 =
  1 rad from the stance; the clip gait_smooth2 never needs more than 3.1), or less
  where the joint's target limits are closer."""
  lo = (hand.lo - hand.default) / hand.scale
  hi = (hand.hi - hand.default) / hand.scale
  return torch.maximum(lo.abs(), hi.abs()).clamp(max=limit)


class SquashedActor(nn.Module):
  """TD3's deterministic actor: ``bound * tanh(mlp(normalized window))``."""

  def __init__(self, hidden: tuple[int, ...], bound: torch.Tensor) -> None:
    super().__init__()
    self.inputs = Normalizer(ACTOR_IN)
    self.net = mlp(ACTOR_IN, hidden, st.N_JOINTS, last_gain=0.1)
    self.register_buffer("bound", bound.clone())

  def forward(self, window: torch.Tensor) -> torch.Tensor:
    return self.bound * torch.tanh(self.net(self.inputs(st.actor_input(window))))


class GaussianActor(nn.Module):
  """SAC's actor (pytorch_sac's DiagGaussianActor with a tanh-squashed normal): the
  mean and the log std of a normal over pre-tanh actions; ``forward`` is the
  deterministic policy ``bound * tanh(mean)``, ``sample`` draws with the
  reparameterization trick and gives the log-probability in the tanh space [-1, 1]
  (as pytorch_sac, whose actions are in [-1, 1]; the scale ``bound`` is the env's)."""

  def __init__(
    self,
    hidden: tuple[int, ...],
    bound: torch.Tensor,
    log_std_bounds: tuple[float, float] = (-5.0, 2.0),
  ) -> None:
    super().__init__()
    self.inputs = Normalizer(ACTOR_IN)
    self.net = mlp(ACTOR_IN, hidden, 2 * st.N_JOINTS, last_gain=0.1)
    self.register_buffer("bound", bound.clone())
    self.log_std_bounds = log_std_bounds

  def mean_std(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """From the flat, unnormalized actor input [B, ACTOR_IN]."""
    mu, log_std = self.net(self.inputs(x)).chunk(2, dim=-1)
    lo, hi = self.log_std_bounds
    log_std = lo + 0.5 * (hi - lo) * (torch.tanh(log_std) + 1.0)
    return mu, log_std.exp()

  def forward(self, window: torch.Tensor) -> torch.Tensor:
    mu, _ = self.mean_std(st.actor_input(window))
    return self.bound * torch.tanh(mu)

  def sample(self, window: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(action in action units [B, 16], log-probability of tanh(u) [B, 1])."""
    y, logp = squashed_sample(*self.mean_std(st.actor_input(window)))
    return self.bound * y, logp

  def sample_scaled(self, window: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FastSAC's sample: (action in action units [B, 16], log p in action units [B])."""
    return scaled_squashed_sample(*self.mean_std(st.actor_input(window)), self.bound)


def squashed_sample(
  mu: torch.Tensor, std: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """y = tanh(u), u ~ N(mu, std) (rsample), and log p(y) summed over the last axis,
  keepdim; the Jacobian term is pytorch_sac's TanhTransform.log_abs_det_jacobian."""
  u = mu + std * torch.randn_like(mu)
  log_normal = -((u - mu) ** 2) / (2 * std**2) - std.log() - 0.5 * math.log(2 * math.pi)
  log_det = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
  return torch.tanh(u), (log_normal - log_det).sum(-1, keepdim=True)


class TwinQ(nn.Module):
  """Two action values Q(features, action / bound); the features are the critic's of
  ``wm.model.Critic`` (state, command, clock, clip flag), normalized like it."""

  def __init__(self, hidden: tuple[int, ...], bound: torch.Tensor) -> None:
    super().__init__()
    self.inputs = Normalizer(CRITIC_IN)
    self.q1 = mlp(CRITIC_IN + st.N_JOINTS, hidden, 1, norm=True)
    self.q2 = mlp(CRITIC_IN + st.N_JOINTS, hidden, 1, norm=True)
    self.register_buffer("bound", bound.clone())

  def _x(self, feats: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    return torch.cat([self.inputs(feats), action / self.bound], dim=-1)

  def forward(
    self, feats: torch.Tensor, action: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    x = self._x(feats, action)
    return self.q1(x), self.q2(x)

  def Q1(self, feats: torch.Tensor, action: torch.Tensor) -> torch.Tensor:  # noqa: N802
    return self.q1(self._x(feats, action))


def scaled_squashed_sample(
  mu: torch.Tensor, std: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """FastSAC's sample (holosoma ``fast_sac.Actor.get_actions_and_log_probs``): action =
  ``scale * tanh(u)``, u ~ N(mu, std) (``Normal.rsample``), and log p(action) [B] in
  action units: the normal's log-density minus log(1 - tanh(u)^2 + 1e-6) minus
  log(scale + 1e-6), summed over the joints. Unlike ``squashed_sample`` (pytorch_sac),
  the density is of the scaled action, so the entropy target is in action units."""
  dist = torch.distributions.Normal(mu, std)
  u = dist.rsample()
  y = torch.tanh(u)
  logp = dist.log_prob(u) - torch.log(1 - y.pow(2) + 1e-6) - torch.log(scale + 1e-6)
  return y * scale, logp.sum(-1)


def c51_projection(
  next_probs: torch.Tensor,
  rewards: torch.Tensor,
  bootstrap: torch.Tensor,
  discount: torch.Tensor,
  support: torch.Tensor,
  v_min: float,
  v_max: float,
) -> torch.Tensor:
  """The categorical (C51) TD target of FastTD3 (``DistributionalQNetwork.projection``,
  third_party/FastTD3/fast_td3/fast_td3.py; holosoma's FastSAC uses the same): the
  next-state distribution ``next_probs`` [B, A] over ``support`` [A], shifted to
  r + bootstrap * discount * z, clipped to [v_min, v_max] and split onto the two
  nearest atoms. ``rewards``, ``bootstrap``, ``discount``: [B]. The per-row offsets are
  ``arange(B) * A`` (exact) where the reference uses a float linspace (the same values
  while they are exactly representable)."""
  batch, atoms = next_probs.shape
  delta_z = (v_max - v_min) / (atoms - 1)
  target_z = rewards[:, None] + bootstrap[:, None] * discount[:, None] * support
  target_z = target_z.clamp(v_min, v_max)
  b = (target_z - v_min) / delta_z
  lower = torch.floor(b).long()
  upper = torch.ceil(b).long()
  is_int = lower == upper
  lower_mask = is_int & (lower > 0)
  upper_mask = is_int & (lower == 0)
  lower = torch.where(lower_mask, lower - 1, lower)
  upper = torch.where(upper_mask, upper + 1, upper)
  offset = (torch.arange(batch, device=next_probs.device) * atoms)[:, None]
  proj = torch.zeros_like(next_probs)
  proj.view(-1).index_add_(
    0, (lower + offset).view(-1), (next_probs * (upper.float() - b)).view(-1)
  )
  proj.view(-1).index_add_(
    0, (upper + offset).view(-1), (next_probs * (b - lower.float())).view(-1)
  )
  return proj


def _dist_mlp(kind: str, n_in: int, hidden: int, atoms: int) -> nn.Sequential:
  """One C51 critic. "fasttd3": FastTD3's DistributionalQNetwork (net + fc_head: ReLU,
  no normalization; third_party/FastTD3/fast_td3/fast_td3.py). "fastsac": holosoma's
  (Linear, LayerNorm, SiLU; agents/fast_sac/fast_sac.py). Widths h, h/2, h/4."""
  widths = (hidden, hidden // 2, hidden // 4)
  layers: list[nn.Module] = []
  for w in widths:
    layers.append(nn.Linear(n_in, w))
    if kind == "fastsac":
      layers += [nn.LayerNorm(w), nn.SiLU()]
    elif kind == "fasttd3":
      layers.append(nn.ReLU())
    else:
      raise ValueError(f"unknown critic kind {kind}")
    n_in = w
  layers.append(nn.Linear(n_in, atoms))
  return nn.Sequential(*layers)


class DistQ(nn.Module):
  """Twin categorical critics (FastTD3 / FastSAC) over the critic features of
  ``wm.model.Critic`` plus the previous action (the one the reward's action-rate term
  charges), normalized like ``TwinQ``, and the action / bound. The interface is the
  references' (``forward`` -> logits [2, B, A], ``projection``, ``get_value``), so the
  update rules run unchanged on their networks in tests/test_mf.py."""

  IN = CRITIC_IN + st.N_JOINTS  # critic features + previous action

  def __init__(
    self,
    kind: str,
    hidden: int,
    num_atoms: int,
    v_min: float,
    v_max: float,
    bound: torch.Tensor,
  ) -> None:
    super().__init__()
    self.inputs = Normalizer(self.IN)
    self.qnets = nn.ModuleList(
      [_dist_mlp(kind, self.IN + st.N_JOINTS, hidden, num_atoms) for _ in range(2)]
    )
    self.v_min, self.v_max = v_min, v_max
    self.register_buffer("q_support", torch.linspace(v_min, v_max, num_atoms))
    self.register_buffer("bound", bound.clone())

  def _x(self, feats: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    return torch.cat([self.inputs(feats), action / self.bound], dim=-1)

  def forward(self, feats: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    x = self._x(feats, action)
    return torch.stack([q(x) for q in self.qnets])

  def projection(
    self,
    feats: torch.Tensor,
    action: torch.Tensor,
    rewards: torch.Tensor,
    bootstrap: torch.Tensor,
    discount: torch.Tensor,
  ) -> torch.Tensor:
    probs = torch.softmax(self(feats, action), dim=-1)
    return torch.stack(
      [
        c51_projection(
          p, rewards, bootstrap, discount, self.q_support, self.v_min, self.v_max
        )
        for p in probs
      ]
    )

  def get_value(self, probs: torch.Tensor) -> torch.Tensor:
    return (probs * self.q_support).sum(-1)


@torch.no_grad()
def soft_update(net: nn.Module, target: nn.Module, tau: float) -> None:
  """Polyak averaging of the parameters (as TD3 / pytorch_sac); buffers (the input
  normalizers' statistics, the bounds) are copied, so a target sees the same inputs."""
  for p, tp in zip(net.parameters(), target.parameters(), strict=True):
    tp.data.copy_(tau * p.data + (1 - tau) * tp.data)
  for b, tb in zip(net.buffers(), target.buffers(), strict=True):
    tb.copy_(b)


def export_policy(
  actor: nn.Module,
  hand: st.Hand,
  table: tuple[np.ndarray, np.ndarray],
  out: Path,
  bound: torch.Tensor | None,
  source: str = "{}",
) -> None:
  """The deterministic policy as the ``.npz`` of ``wm.export`` (normalizer and linear
  layers, the format of real/policy.py) plus, for a squashed actor, ``squash_bound``:
  the action is ``squash_bound * tanh(net output)``. Only ``scripts/eval_paired.py``
  reads ``squash_bound``; real/policy.py does not, so squashed policies are for
  simulation only. For SAC only the mean's rows of the last layer are written."""
  velocities, periods = table
  linears = [m for m in actor.net if isinstance(m, nn.Linear)]
  weights = {}
  for i, layer in enumerate(linears):
    w = layer.weight.detach().cpu().numpy()
    b = layer.bias.detach().cpu().numpy()
    if i == len(linears) - 1:
      w, b = w[: st.N_JOINTS], b[: st.N_JOINTS]
    weights[f"w{i}"], weights[f"b{i}"] = w, b
  norm = actor.inputs
  extra = {} if bound is None else {"squash_bound": bound.detach().cpu().numpy()}
  np.savez(
    out,
    kind="velocity",
    history=st.HISTORY,
    mean=norm.mean.detach().cpu().numpy(),
    std=(norm.var.sqrt() + norm.eps).detach().cpu().numpy(),
    default=hand.default.cpu().numpy(),
    scale=ACTION_SCALE,
    lo=hand.lo.cpu().numpy(),
    hi=hand.hi.cpu().numpy(),
    clock_period=float(np.median(periods)),
    clock_periods=periods,
    command_names=list(KEYS),
    command_values=velocities,
    command_range=np.stack([velocities.min(0), velocities.max(0)], axis=1),
    source=source,
    **weights,
    **extra,
  )
