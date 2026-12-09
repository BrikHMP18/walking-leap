"""Steer an exported velocity policy (.npz) with the keyboard in mjlab's MuJoCo viewer.

Any policy in the real loop's format: the Experiment 3 benchmark (TD3, SAC, PPO,
SuperMimic six-hour run: outputs/mf6h/final/*.npz), SuperMimic v0, the distilled
student. The network is eval_paired.NpzPolicy (the real loop's maths); the policy reads
what the real hand measures (palm IMU gyro and gravity, encoders, their speeds), the
command, the gait clock and its last action, 5 steps of each. The clock runs as on the
hand: it restarts at a key press, advances over that key's cycle and rests at (0, 1)
while standing.

Keys (as scripts/steer_student.py): arrows move (forward, back, left, right), ',' and
'.' turn left and right; the same key again stops. Enter resets, Space pauses.

  uv run python scripts/steer_npz.py outputs/mf6h/final/td3_policy_98205.npz
  uv run python scripts/steer_npz.py <policy.npz> --sim student   # randomized hand

--sim wm (default): the nominal hand the benchmark trained in; --sim student: the
student's simulator (randomized friction, centre of mass, encoder bias, motors). The
window renders on the NVIDIA GPU through PRIME offload unless --igpu.
"""

import os
import sys

if "--igpu" not in sys.argv:
  os.environ.setdefault("__NV_PRIME_RENDER_OFFLOAD", "1")
  os.environ.setdefault("__GLX_VENDOR_LIBRARY_NAME", "nvidia")

import argparse
import math
from pathlib import Path

import mjlab.tasks  # noqa: F401  (registers the walking_leap tasks)
import numpy as np
import torch
from eval_paired import CLIP, STUDENT_TASK, NpzPolicy, read_state
from mjlab.envs import ManagerBasedRlEnv
from scripted_gaits import TELEOP_KEYS
from watch import LabeledViewer

from walking_leap.motion_cfg import walking_leap_wm_env_cfg
from walking_leap.wm import state as st
from walking_leap.wm.commands import KEYS, key_table


class KeyboardPolicy:
  """The .npz policy driven by the keyboard; the viewer calls it every control step."""

  def __init__(self, env: ManagerBasedRlEnv, policy: NpzPolicy, device: str) -> None:
    self.env, self.policy, self.device = env, policy, device
    self.hand = st.Hand.from_env(env).to(device)
    assert torch.allclose(self.hand.default, policy.default, atol=1e-5), (
      "stance differs"
    )
    velocities, periods = key_table(CLIP)
    assert np.allclose(velocities, policy.commands, atol=1e-6), "command table differs"
    self.velocities = torch.tensor(velocities, device=device)
    self.periods = [float(p) for p in periods]
    self.key: int | None = None  # index into KEYS; None: stand
    self.reset()

  def reset(self) -> None:
    self.ring = None
    self.last = torch.zeros(1, st.N_JOINTS, device=self.device)
    self.phase = 0.0
    self.steps = 0
    self.speed = np.zeros(3)  # palm: fwd m/s, left m/s, turn rad/s, smoothed over ~1 s

  def press(self, code: int) -> None:
    name = TELEOP_KEYS.get(code)
    if name is None:
      return
    index = KEYS.index(name)
    self.key = None if self.key == index else index
    self.phase = 0.0  # the clock restarts at a key press
    v = self.command()[0].cpu().numpy()
    print(
      f"[steer] {self.name()}: {1e3 * v[0]:+.0f} mm/s forward, {1e3 * v[1]:+.0f} mm/s "
      f"left, {math.degrees(v[2]):+.0f} deg/s",
      flush=True,
    )

  def name(self) -> str:
    return "stand" if self.key is None else KEYS[self.key]

  def command(self) -> torch.Tensor:
    if self.key is None:
      return torch.zeros(1, 3, device=self.device)
    return self.velocities[self.key][None]

  @torch.no_grad()
  def __call__(self, obs=None) -> torch.Tensor:
    if int(self.env.episode_length_buf[0]) == 0 and self.steps > 0:
      self.reset()  # the env reset itself (a fall or a time out)
    if self.key is None:
      clock = torch.tensor([[0.0, 1.0]], device=self.device)
    else:
      angle = 2 * math.pi * self.phase
      clock = torch.tensor([[math.sin(angle), math.cos(angle)]], device=self.device)
      self.phase = (self.phase + self.hand.dt / self.periods[self.key]) % 1.0
    state = read_state(self.env)
    lin, yaw = st.heading_velocity(state)
    now = np.array([lin[0, 0].item(), lin[0, 1].item(), yaw[0].item()])
    self.speed += (self.hand.dt / 1.0) * (now - self.speed)
    frame = st.frame(state, self.last, self.command(), clock, self.hand)
    self.ring = (
      frame[:, None].repeat(1, st.HISTORY, 1)
      if self.ring is None
      else torch.cat([self.ring[:, 1:], frame[:, None]], 1)
    )
    action = self.policy(st.actor_input(self.ring))
    self.last = action
    self.steps += 1
    return action

  def status(self) -> str:
    v = self.command()[0].cpu().numpy()
    s = self.speed
    return (
      f"key: {self.name()} (command {1e3 * v[0]:+.0f} fwd, {1e3 * v[1]:+.0f} left mm/s,"
      f" {math.degrees(v[2]):+.0f} deg/s)\n"
      f"palm (1 s mean): {1e3 * s[0]:+.0f} fwd, {1e3 * s[1]:+.0f} left mm/s,"
      f" {math.degrees(s[2]):+.1f} deg/s\n"
      "arrows move, ',' '.' turn, same key: stop"
    )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("policy", type=Path, help="an exported velocity policy (.npz)")
  parser.add_argument("--sim", choices=("wm", "student"), default="wm")
  parser.add_argument("--label", default=None, help="title in the window")
  parser.add_argument("--igpu", action="store_true", help="render on the Intel iGPU")
  parser.add_argument(
    "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
  )
  args = parser.parse_args()
  if args.sim == "wm":
    cfg = walking_leap_wm_env_cfg(play=True, clip=CLIP)
  else:
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(STUDENT_TASK, play=True)
    if hasattr(cfg.commands["motion"], "fallen_start_prob"):
      cfg.commands["motion"].fallen_start_prob = 0.0
  cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg, device=args.device)
  env.reset()
  npz = NpzPolicy(args.policy, args.device)
  policy = KeyboardPolicy(env, npz, args.device)
  title = args.label or args.policy.stem
  hand = "nominal hand" if args.sim == "wm" else "randomized hand (student's sim)"
  subtitle = f"{args.policy.name}, {hand}"
  print(
    f"[steer] {title} ({npz.sha256[:12]}): arrows move, ',' and '.' turn, the same key "
    "again stops; Enter resets, Space pauses",
    flush=True,
  )
  LabeledViewer(
    env, policy, title, subtitle, status=policy.status, key_callback=policy.press
  ).run()
  env.close()


if __name__ == "__main__":
  main()
