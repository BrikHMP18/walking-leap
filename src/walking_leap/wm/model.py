"""Networks: the differentiable world model (dynamics), the actor and the critic."""

from __future__ import annotations

import torch
import torch.nn as nn

from walking_leap.wm import state as st


class Normalizer(nn.Module):
  """Running mean and std of the inputs; ``forward`` gives (x - mean) / (std + eps), the
  form real/export_policy.py writes (its std already holds eps)."""

  def __init__(self, dim: int, eps: float = 1e-2) -> None:
    super().__init__()
    self.eps = eps
    self.register_buffer("mean", torch.zeros(dim))
    self.register_buffer("var", torch.ones(dim))
    self.register_buffer("count", torch.zeros(()))

  @torch.no_grad()
  def update(self, x: torch.Tensor) -> None:
    x = x.reshape(-1, x.shape[-1])
    n = x.shape[0]
    total = self.count + n
    delta = x.mean(0) - self.mean
    self.mean += delta * n / total
    self.var.copy_(
      (
        self.var * self.count
        + x.var(0, unbiased=False) * n
        + delta**2 * self.count * n / total
      )
      / total
    )
    self.count.copy_(total)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return (x - self.mean) / (self.var.sqrt() + self.eps)


def mlp(
  inp: int,
  hidden: tuple[int, ...],
  out: int,
  norm: bool = False,
  last_gain: float = 1.0,
) -> nn.Sequential:
  layers: list[nn.Module] = []
  width = inp
  for h in hidden:
    layers += [nn.Linear(width, h)]
    if norm:
      layers += [nn.LayerNorm(h), nn.GELU()]
    else:
      layers += [nn.ELU()]
    width = h
  head = nn.Linear(width, out)
  with torch.no_grad():
    head.weight.mul_(last_gain)
    head.bias.zero_()
  layers.append(head)
  return nn.Sequential(*layers)


DYN_IN = 16 * 4 + 3 + 1 + 3 + 3  # q, qd, setpoint error before and after, g, z, v, w
DYN_OUT = 16 + 16 + 3 + 1 + 3 + 3  # changes of q, qd, g, z, v, w
# Output channel groups, for the per-group errors in the logs.
DYN_GROUPS = {
  "joint_pos": slice(0, 16),
  "joint_vel": slice(16, 32),
  "gravity": slice(32, 35),
  "height": slice(35, 36),
  "lin_vel": slice(36, 39),
  "ang_vel": slice(39, 42),
}


class Dynamics(nn.Module):
  """``(state, action) -> next state``: one control step of the hand (50 Hz).

  The servo's setpoint moves analytically (``Hand.next_setpoint``); a network predicts
  the changes of everything else, in units of each channel's typical change
  (``out_scale``, set from data by ``calibrate``). The palm's "down" is renormalized."""

  def __init__(self, hidden: tuple[int, ...] = (512, 512, 512)) -> None:
    super().__init__()
    self.net = mlp(DYN_IN, hidden, DYN_OUT, norm=True, last_gain=0.1)
    self.inputs = Normalizer(DYN_IN)
    self.register_buffer("out_scale", torch.ones(DYN_OUT))

  def features(
    self, s: torch.Tensor, new_sp: torch.Tensor, hand: st.Hand
  ) -> torch.Tensor:
    q = s[..., st.Q]
    return torch.cat(
      [
        q - hand.default,
        s[..., st.QD],
        s[..., st.SP] - q,
        new_sp - q,
        s[..., st.G],
        s[..., st.Z],
        s[..., st.V],
        s[..., st.W],
      ],
      dim=-1,
    )

  @torch.no_grad()
  def calibrate(
    self, s: torch.Tensor, s_next: torch.Tensor, floor: float = 1e-4
  ) -> None:
    """Scale each output channel by the standard deviation of its change in the data."""
    delta = self.delta(s, s_next)
    self.out_scale.copy_(delta.std(0).clamp(min=floor))

  @staticmethod
  def delta(s: torch.Tensor, s_next: torch.Tensor) -> torch.Tensor:
    """What the network predicts, for a transition: the changes, [B, DYN_OUT]."""
    return torch.cat(
      [
        s_next[..., st.Q] - s[..., st.Q],
        s_next[..., st.QD] - s[..., st.QD],
        s_next[..., st.G] - s[..., st.G],
        s_next[..., st.Z] - s[..., st.Z],
        s_next[..., st.V] - s[..., st.V],
        s_next[..., st.W] - s[..., st.W],
      ],
      dim=-1,
    )

  def forward(
    self, s: torch.Tensor, action: torch.Tensor, hand: st.Hand
  ) -> torch.Tensor:
    new_sp = hand.next_setpoint(s[..., st.SP], action)
    out = self.net(self.inputs(self.features(s, new_sp, hand))) * self.out_scale
    q, qd, g, z, v, w = torch.split(out, [16, 16, 3, 1, 3, 3], dim=-1)
    gravity = s[..., st.G] + g
    gravity = gravity / gravity.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return torch.cat(
      [
        s[..., st.Q] + q,
        s[..., st.QD] + qd,
        new_sp,
        gravity,
        s[..., st.Z] + z,
        s[..., st.V] + v,
        s[..., st.W] + w,
      ],
      dim=-1,
    )

  def loss_terms(
    self, pred: torch.Tensor, truth: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    """Squared error of each channel group in units of the group's typical change,
    averaged over the batch and the group's channels."""
    err = self.delta(pred, truth) / self.out_scale  # truth - pred, per channel
    return {k: (err[..., sl] ** 2).mean() for k, sl in DYN_GROUPS.items()}


class Actor(nn.Module):
  """Command, clock and the last HISTORY frames of sensors -> 16 joint actions."""

  def __init__(self, hidden: tuple[int, ...] = (256, 128, 64)) -> None:
    super().__init__()
    self.inputs = Normalizer(st.HISTORY * st.FRAME_DIM)
    self.net = mlp(st.HISTORY * st.FRAME_DIM, hidden, st.N_JOINTS, last_gain=0.1)

  def forward(self, window: torch.Tensor) -> torch.Tensor:
    """window [B, HISTORY, FRAME_DIM] (oldest first)."""
    return self.net(self.inputs(st.actor_input(window)))


CRITIC_IN = st.STATE_DIM + 3 + 2 + 1


class Critic(nn.Module):
  """Value of a state, the command, the clock and whether the clip is being followed."""

  def __init__(self, hidden: tuple[int, ...] = (256, 128, 64)) -> None:
    super().__init__()
    self.inputs = Normalizer(CRITIC_IN)
    self.net = mlp(CRITIC_IN, hidden, 1)

  @staticmethod
  def features(state, command, clock, mimic) -> torch.Tensor:
    return torch.cat([state, command, clock, mimic[..., None]], dim=-1)

  def forward(self, feats: torch.Tensor) -> torch.Tensor:
    return self.net(self.inputs(feats))
