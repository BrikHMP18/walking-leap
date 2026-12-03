"""Keyboard commands and the gait clock, as the real loop runs them (real/policy.py).

``KeyCommands`` draws what a keyboard or a joystick sends (one key, two keys, standing,
a scaled amount), changes it at random times and runs the clock the policy reads: it
runs at the period of the key closest to the command while the command is not zero and
rests at (sin, cos) = (0, 1) while standing. ``ClipGoals`` reads the same two numbers
from a clip (its planned velocity and gait phase), for rollouts that follow the clip.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from walking_leap import clips

KEYS = ("forward", "back", "left", "right", "turn_left", "turn_right")


@dataclass
class KeyCommandsCfg:
  clip: str = "gait_smooth2"  # whose keys' velocities and cycles the keyboard sends
  stand_prob: float = 0.15  # share of commands that stand still
  combo_prob: float = 0.25  # two keys at once (W+Q: an arc)
  exact_prob: float = (
    0.5  # the key's own speed; otherwise scaled by U(scale_lo, scale_hi)
  )
  scale_lo: float = 0.5
  scale_hi: float = 1.5
  resample_s: tuple[float, float] = (0.5, 3.0)  # a key pressed or released at any phase


def key_table(clip: str) -> tuple[np.ndarray, np.ndarray]:
  """The keys' velocities [6, 3] (forward m/s, left m/s, turn rad/s) and gait cycles [6]
  (s) of a clip, in KEYS order."""
  velocities = clips.gait_command_velocities(clip)
  periods = clips.gait_cycle_periods(clip)
  return (
    np.array([velocities[k] for k in KEYS], dtype=np.float32),
    np.array([periods[k] for k in KEYS], dtype=np.float32),
  )


class KeyCommands:
  """A batch of independent keyboards. ``step`` advances every one by a control step and
  returns the command and the clock (sin, cos) the policy reads at that step."""

  def __init__(
    self, num: int, dt: float, cfg: KeyCommandsCfg, device: str, table=None
  ) -> None:
    self.n, self.dt, self.cfg, self.device = num, dt, cfg, device
    velocities, periods = table if table is not None else key_table(cfg.clip)
    self.keys = torch.tensor(velocities, device=device)  # [6, 3]
    self.periods = torch.tensor(periods, device=device)  # [6]
    reach = self.keys.abs().max(0).values + 1e-9
    unit = self.keys / reach
    self._unit = unit / unit.norm(dim=1, keepdim=True).clamp(min=1e-12)
    self._reach = reach
    self.command = torch.zeros(num, 3, device=device)
    self.phase = torch.zeros(num, device=device)
    self.moving = torch.zeros(num, dtype=torch.bool, device=device)
    self.timer = torch.zeros(num, device=device)  # s until the next change

  def _period(self, command: torch.Tensor) -> torch.Tensor:
    """Period of the key whose direction is closest to each command (real/policy.py)."""
    c = command / self._reach
    sim = (c @ self._unit.T) / (c.norm(dim=1, keepdim=True) + 1e-12)
    return self.periods[sim.argmax(1)]

  def _draw(self, count: int) -> torch.Tensor:
    cfg, dev = self.cfg, self.device
    first = torch.randint(0, len(KEYS), (count,), device=dev)
    second = torch.randint(0, len(KEYS), (count,), device=dev)
    # A second key on another axis than the first (an arc, a diagonal).
    axis = torch.tensor([0, 0, 1, 1, 2, 2], device=dev)
    combo = torch.rand(count, device=dev) < cfg.combo_prob
    combo &= axis[first] != axis[second]
    cmd = self.keys[first] + combo[:, None] * self.keys[second]
    exact = torch.rand(count, device=dev) < cfg.exact_prob
    scale = cfg.scale_lo + (cfg.scale_hi - cfg.scale_lo) * torch.rand(count, device=dev)
    cmd = cmd * torch.where(exact, torch.ones_like(scale), scale)[:, None]
    stand = torch.rand(count, device=dev) < cfg.stand_prob
    return cmd * (~stand)[:, None]

  def reset(self, ids: torch.Tensor | None = None) -> None:
    ids = torch.arange(self.n, device=self.device) if ids is None else ids
    if len(ids) == 0:
      return
    self.command[ids] = self._draw(len(ids))
    lo, hi = self.cfg.resample_s
    self.timer[ids] = lo + (hi - lo) * torch.rand(len(ids), device=self.device)
    self.phase[ids] = 0.0
    self.moving[ids] = False

  def restore(self, command: torch.Tensor, clock: torch.Tensor) -> None:
    """Continue from commands and clocks (as logged at a step): the state ``step`` would
    have left after returning them. For imagined rollouts that start mid-play."""
    moving = (command != 0).any(1)
    phase = torch.atan2(clock[:, 0], clock[:, 1]) / (2.0 * math.pi) % 1.0
    advance = self.dt / self._period(command)
    self.command = command.clone()
    self.phase = torch.where(moving, (phase + advance) % 1.0, torch.zeros_like(phase))
    self.moving = moving
    lo, hi = self.cfg.resample_s
    self.timer = lo + (hi - lo) * torch.rand(len(command), device=self.device)

  def step(self) -> tuple[torch.Tensor, torch.Tensor]:
    """The command and clock now; then the clock moves on one step."""
    self.timer -= self.dt
    due = torch.nonzero(self.timer <= 0).squeeze(-1)
    if len(due):
      self.command[due] = self._draw(len(due))
      lo, hi = self.cfg.resample_s
      self.timer[due] = lo + (hi - lo) * torch.rand(len(due), device=self.device)
    moving = (self.command != 0).any(1)
    # The clock restarts at 0 when a command starts after standing.
    self.phase = torch.where(
      moving & self.moving, self.phase, torch.zeros_like(self.phase)
    )
    angle = 2.0 * math.pi * self.phase
    clock = torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1)
    advance = self.dt / self._period(self.command)
    self.phase = torch.where(
      moving, (self.phase + advance) % 1.0, torch.zeros_like(self.phase)
    )
    self.moving = moving
    return self.command.clone(), clock


class ClipGoals:
  """The clip's planned command and gait clock at a frame (gait.plan's ``command`` and
  ``phase`` arrays, 0 while standing), as tables on the device."""

  def __init__(self, clip: str, device: str) -> None:
    data = np.load(clips.CLIPS_DIR / f"{clip}.npz")
    self.command = torch.tensor(data["command"], dtype=torch.float32, device=device)
    angle = (
      2.0 * math.pi * torch.tensor(data["phase"], dtype=torch.float32, device=device)
    )
    self.clock = torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1)
    self.joint_pos = torch.tensor(data["joint_pos"], dtype=torch.float32, device=device)
    # The clip palm's "down" in its own frame, from its orientation (w, x, y, z).
    w, x, y, z = (
      torch.tensor(data["body_quat_w"][:, 0], dtype=torch.float32, device=device)
    ).T
    self.gravity = -torch.stack(
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=-1
    )
    self.frames = self.command.shape[0]

  def at(self, frame: torch.Tensor):
    """(command [B, 3], clock [B, 2], joints [B, 16], down [B, 3]) at ``frame`` [B]."""
    f = frame.clamp(max=self.frames - 1)
    return self.command[f], self.clock[f], self.joint_pos[f], self.gravity[f]
