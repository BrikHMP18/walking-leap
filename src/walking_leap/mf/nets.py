"""Networks of the model-free baselines and their export for the evaluation scripts.

The actors read exactly what ``wm.model.Actor`` reads (295 numbers: command, gait clock,
gyro, gravity, joints, joint speeds and last action, five steps) through the same input
normalizer and hidden layers. TD3 and SAC bound their actions with a tanh scaled per
joint by ``bound`` (``action_bound``: 1 rad from the stance, symmetric, so that action 0
is still the stance); PPO uses ``wm.model.Actor`` unchanged.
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
