"""Watch a world-model policy (scripts/train_wm.py) walk in mjlab's MuJoCo viewer.

The hand is sent a program of keys, as the panel would: stand 2 s, then each of forward,
back, left, right, turn left, turn right for 6 s with a 1 s stand in between. The gait
clock runs as on the hand (real/policy.py). The window's top right says which key it is.

  uv run python scripts/watch_wm.py outputs/wm/<model_N.pt>
  uv run python scripts/watch_wm.py outputs/wm/<model_N.pt> --headless   # numbers only

Space pauses, Enter resets. The GPU runs the physics (MuJoCo Warp); the window needs a
display.
"""

import argparse
import math
from pathlib import Path

import mjlab.tasks  # noqa: F401  (registers the walking_leap tasks)
import mujoco
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.viewer import NativeMujocoViewer

from walking_leap.motion_cfg import walking_leap_wm_env_cfg
from walking_leap.wm import state as st
from walking_leap.wm.commands import KEYS, key_table
from walking_leap.wm.model import Actor

STAND_S, HOLD_S, GAP_S = 2.0, 6.0, 1.0


class KeyProgram:
  """The actor driven by a fixed program of keys; callable as the viewer's policy."""

  def __init__(self, env, ckpt: dict, device: str) -> None:
    self.env, self.device = env, device
    cfg = ckpt["cfg"]
    self.actor = Actor(tuple(cfg["actor_hidden"])).to(device)
    self.actor.load_state_dict(ckpt["actor"])
    self.actor.eval()
    self.hand = st.Hand.from_env(env).to(device)
    velocities, periods = key_table(cfg["clip"])
    self.velocities = torch.tensor(velocities, device=device)
    self.periods = torch.tensor(periods, device=device)
    self.program = [(None, STAND_S)]
    for i in range(len(KEYS)):
      self.program += [(i, HOLD_S), (None, GAP_S)]
    self.length = sum(s for _, s in self.program)
    self.reset()

  def reset(self) -> None:
    self.t = 0.0
    self.ring = None
    self.last = torch.zeros(1, st.N_JOINTS, device=self.device)
    self.phase = torch.zeros(1, device=self.device)
    self.started = False
    self.key_name = "stand"

  def _key(self) -> int | None:
    t = self.t % self.length
    for key, seconds in self.program:
      if t < seconds:
        return key
      t -= seconds
    return None

  @torch.no_grad()
  def __call__(self, obs=None) -> torch.Tensor:
    if int(self.env.episode_length_buf[0]) == 0 and self.t > 0:
      self.reset()  # the env reset itself (a fall or a time out)
    key = self._key()
    self.key_name = "stand" if key is None else KEYS[key]
    if key is None:
      cmd, period = torch.zeros(1, 3, device=self.device), 1.0
    else:
      cmd, period = self.velocities[key][None], float(self.periods[key])
    moving = key is not None
    if not (moving and self.started):
      self.phase.zero_()  # the clock restarts when a key is pressed
    angle = 2 * math.pi * self.phase
    clock = torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1)
    self.phase = (
      (self.phase + self.hand.dt / period) % 1.0 if moving else self.phase * 0
    )
    self.started = moving
    state = st.read_state(self.env)
    frame = st.frame(state, self.last, cmd, clock, self.hand)
    self.ring = (
      frame[:, None].repeat(1, st.HISTORY, 1)
      if self.ring is None
      else torch.cat([self.ring[:, 1:], frame[:, None]], 1)
    )
    action = self.actor(self.ring)
    self.last = action
    self.t += self.hand.dt
    return action

  def status(self) -> str:
    return f"key: {self.key_name}"


class Viewer(NativeMujocoViewer):
  def __init__(self, env, policy, title: str, **kwargs):
    super().__init__(env, policy, **kwargs)
    self.title = title

  def _set_status_overlay(self, viewer: mujoco.viewer.Handle) -> None:
    status = self.get_status()
    viewer.set_texts(
      [
        (
          mujoco.mjtFontScale.mjFONTSCALE_200.value,
          mujoco.mjtGridPos.mjGRID_TOPRIGHT.value,
          f"{self.title}\n{self.policy.status()}",
          f"{'PAUSED' if status.paused else 'RUNNING'}",
        )
      ]
    )


def headless(env, program: KeyProgram) -> None:
  """Each key of the program once: displacement in the palm's heading (mm/s, deg/s)."""
  env.reset()
  program.reset()
  steps = int(program.length / program.hand.dt)
  acc: dict[str, list] = {}
  falls = 0
  for _ in range(steps):
    action = program()
    _, _, term, _, _ = env.step(action)
    falls += int(term.any())
    lin, yaw = st.heading_velocity(st.read_state(env))
    if program.t % program.length > STAND_S and program.key_name != "stand":
      acc.setdefault(program.key_name, []).append(
        (lin[0, 0].item(), lin[0, 1].item(), yaw[0].item())
      )
  print(f"falls: {falls}")
  for name, rows in acc.items():
    rows = rows[len(rows) // 3 :]  # skip the first third while it settles
    fwd, left, yaw = (sum(r[i] for r in rows) / len(rows) for i in range(3))
    print(
      f"{name:11s} fwd {fwd * 1000:+6.1f} mm/s  left {left * 1000:+6.1f} mm/s"
      f"  turn {yaw * 180 / math.pi:+6.1f} deg/s"
    )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("checkpoint", type=Path, help="model_<it>.pt from train_wm.py")
  parser.add_argument("--headless", action="store_true")
  parser.add_argument(
    "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
  )
  args = parser.parse_args()
  ckpt = torch.load(args.checkpoint, map_location=args.device)
  env_cfg = walking_leap_wm_env_cfg(play=True, clip=ckpt["cfg"]["clip"])
  env_cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(env_cfg, device=args.device)
  env.reset()
  program = KeyProgram(env, ckpt, args.device)
  if args.headless:
    headless(env, program)
  else:
    title = f"world model, {args.checkpoint.parent.name} it {ckpt['iteration']}"
    Viewer(env, program, title).run()
  env.close()


if __name__ == "__main__":
  main()
