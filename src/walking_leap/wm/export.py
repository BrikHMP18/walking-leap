"""A trained actor as the .npz the real loop runs (real/policy.py ``VelocityPolicy``), in
plain numpy, in the format real/export_policy.py writes for the keyboard students."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from walking_leap import robot
from walking_leap.env_cfg import ACTION_SCALE
from walking_leap.wm import state as st
from walking_leap.wm.commands import KEYS
from walking_leap.wm.model import Actor


def export_velocity_policy(
  actor: Actor,
  hand: st.Hand,
  table: tuple[np.ndarray, np.ndarray],
  out: Path,
  source: str = "{}",
) -> None:
  """Write ``actor`` (its normalizer and its linear layers) to ``out``.

  ``table``: the keys' velocities [6, 3] and gait cycles [6] (``commands.key_table``)."""
  velocities, periods = table
  linears = [m for m in actor.net if isinstance(m, nn.Linear)]
  weights = {}
  for i, layer in enumerate(linears):
    weights[f"w{i}"] = layer.weight.detach().cpu().numpy()
    weights[f"b{i}"] = layer.bias.detach().cpu().numpy()
  norm = actor.inputs
  std = norm.var.sqrt() + norm.eps  # the loop divides by this
  reach = np.stack([velocities.min(0), velocities.max(0)], axis=1)  # [3, 2] (min, max)
  np.savez(
    out,
    kind="velocity",
    history=st.HISTORY,
    mean=norm.mean.detach().cpu().numpy(),
    std=std.detach().cpu().numpy(),
    default=hand.default.cpu().numpy(),
    scale=ACTION_SCALE,
    lo=hand.lo.cpu().numpy(),
    hi=hand.hi.cpu().numpy(),
    clock_period=float(np.median(periods)),
    clock_periods=periods,
    command_names=list(KEYS),
    command_values=velocities,
    command_range=reach,
    source=source,
    **weights,
  )


def check_joint_order() -> None:
  """The loop's joint order is the repo's (``robot.JOINT_NAMES``)."""
  assert len(robot.JOINT_NAMES) == st.N_JOINTS


@torch.no_grad()
def numpy_matches(actor: Actor, path: Path, window: torch.Tensor) -> float:
  """Largest difference between the actor and its exported numpy network on ``window``
  [B, HISTORY, FRAME_DIM] (the same inputs the loop builds)."""
  d = np.load(path)
  x = st.actor_input(window).cpu().numpy().astype(np.float64)
  x = (x - d["mean"]) / d["std"]
  n = sum(1 for k in d.files if k[0] == "w" and k[1:].isdigit())
  for i in range(n):
    x = x @ d[f"w{i}"].T.astype(np.float64) + d[f"b{i}"]
    if i < n - 1:
      x = np.where(x > 0, x, np.expm1(x))
  return float(np.abs(x - actor(window).cpu().numpy()).max())
