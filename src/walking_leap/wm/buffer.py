"""The replay buffer of simulator transitions: one circular ring of steps per env.

An entry is what the policy saw and did at one step: the state, the (noisy) action the
simulator ran, the policy's own last action, the command and clock it read, the clip frame
and ``ep_step`` (steps since the env's last reset). Two entries ``j`` steps apart in an
env belong to one unbroken stretch of play iff their ``ep_step`` differ by ``j``, which
is how windows that cross a reset (or the ring's seam) are left out.
"""

from __future__ import annotations

import torch

from walking_leap.wm import state as st


class Replay:
  FIELDS = {
    "state": st.STATE_DIM,
    "action": st.N_JOINTS,
    "last_action": st.N_JOINTS,
    "command": 3,
    "clock": 2,
  }

  def __init__(self, envs: int, length: int, device: str) -> None:
    self.envs, self.length, self.device = envs, length, device
    self.data = {
      k: torch.zeros(envs, length, d, device=device) for k, d in self.FIELDS.items()
    }
    self.clip_frame = torch.zeros(envs, length, dtype=torch.long, device=device)
    self.ep_step = torch.zeros(envs, length, dtype=torch.long, device=device)
    self.ptr = 0  # the slot the next insert writes
    self.filled = 0

  def __len__(self) -> int:
    return self.filled

  def insert(self, clip_frame: torch.Tensor, ep_step: torch.Tensor, **fields) -> None:
    for k, v in fields.items():
      self.data[k][:, self.ptr] = v
    self.clip_frame[:, self.ptr] = clip_frame
    self.ep_step[:, self.ptr] = ep_step
    self.ptr = (self.ptr + 1) % self.length
    self.filled = min(self.length, self.filled + 1)

  def _slot(self, age: torch.Tensor) -> torch.Tensor:
    """Ring slot of an age (0 = oldest entry)."""
    base = self.ptr if self.filled == self.length else 0
    return (base + age) % self.length

  def windows(self, steps: int, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Unbroken stretches of ``steps`` transitions: states [B, steps + 1, STATE_DIM] and
    the actions that ran between them [B, steps, N_JOINTS]."""
    n, dev = self.filled, self.device
    if n < steps + 1:
      raise RuntimeError("the buffer holds fewer steps than a window")
    want = 2 * batch
    env = torch.randint(self.envs, (want,), device=dev)
    age = torch.randint(0, n - steps, (want,), device=dev)
    slots = self._slot(age[:, None] + torch.arange(steps + 1, device=dev))
    ep = self.ep_step[env[:, None], slots]
    ok = ep[:, -1] == ep[:, 0] + steps
    good = ok.nonzero().squeeze(-1)
    if len(good) == 0:
      raise RuntimeError("no unbroken window in the buffer")
    pick = good[torch.randint(len(good), (batch,), device=dev)]
    env, slots = env[pick], slots[pick]
    return (
      self.data["state"][env[:, None], slots],
      self.data["action"][env[:, None], slots[:, :-1]],
    )

  def starts(
    self, batch: int, hand: st.Hand, env_range: tuple[int, int]
  ) -> dict[str, torch.Tensor]:
    """States to imagine from, with the last ``HISTORY`` noise-free sensor frames that
    ended at each: ``state``, ``window`` [B, HISTORY, FRAME_DIM], ``last_action``,
    ``command``, ``clock``, ``frame`` (clip frame), from envs ``env_range``."""
    n, dev, hist = self.filled, self.device, st.HISTORY
    env = torch.randint(env_range[0], env_range[1], (batch,), device=dev)
    age = torch.randint(0, n, (batch,), device=dev)
    cur = self._slot(age)
    back = torch.minimum(
      self.ep_step[env, cur], age
    )  # entries of this episode still stored
    off = torch.minimum(torch.arange(hist - 1, -1, -1, device=dev)[None], back[:, None])
    slots = self._slot(age[:, None] - off)  # [B, HISTORY]
    e = env[:, None]
    window = st.frame(
      self.data["state"][e, slots],
      self.data["last_action"][e, slots],
      self.data["command"][e, slots],
      self.data["clock"][e, slots],
      hand,
    )
    return {
      "state": self.data["state"][env, cur],
      "window": window,
      "last_action": self.data["last_action"][env, cur],
      "command": self.data["command"][env, cur],
      "clock": self.data["clock"][env, cur],
      "frame": self.clip_frame[env, cur],
    }
