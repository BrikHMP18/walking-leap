"""Paired keyboard evaluation of velocity policies, as the real loop runs them.

Every policy is the exported .npz the real hand runs (real/policy.py ``VelocityPolicy``),
evaluated in the same simulator, from the same start poses, with the same commands, the
same gait clock and the same metric. Used for the COMP 765 report (Experiment 1 against
Experiment 2).

Protocol (per policy, per condition):
  * Simulator: the world-model task's hand (``walking_leap_wm_env_cfg``, play): the real
    hand as Gait-v5 trains it (measured stiffness, torsional friction, 5 rad/s setpoint
    slew), no pushes, cables or random physics.
  * Start: ``--hands`` hands per key, each on a frame of gait_smooth2 drawn uniformly with
    a fixed seed. The draw happens before any policy acts, so every policy starts from
    the same poses (checked: the initial joint positions are hashed into the output).
  * Timeline: 2 s standing (zero command, clock at rest), then the key held 8 s.
  * Command: the key's velocity from gait_smooth2 (the one both policies trained with);
    the clock runs from the key press at the key's own cycle, as on the hand.
  * Sensors: clean, or with the training noise (``--noise``, the robust actor's uniform
    half-widths, ``wm.state.NOISE_HALF_WIDTH``).
  * Metrics, per hand, in the palm's heading at the key press:
      net_*: displacement over the 8 s hold divided by 8 s (as scripts/eval_keys.py);
      late_*: mean heading-frame velocity over the hold's last 6 s (as wm.trainer);
      fell: tilt > 0.5 rad or palm below 0.09 m at any time during the 10 s.
    Fallen hands are left out of the velocity means and counted in ``fell``.

  uv run python scripts/eval_paired.py \\
    --policy distilled=outputs/real/policies/brik_keyboard_v1.npz \\
    --policy supermimic=outputs/wm/v0_policy_20000.npz --hands 32 --out outputs/eval/paired
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import mjlab.tasks  # noqa: F401  (registers the walking_leap tasks)
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv

from walking_leap.motion_cfg import (
  WM_FALL_HEIGHT,
  WM_FALL_TILT,
  walking_leap_wm_env_cfg,
)
from walking_leap.wm import state as st
from walking_leap.wm.commands import KEYS, key_table

ROOT = Path(__file__).parents[1]
STAND_S, HOLD_S, LATE_SKIP_S = 2.0, 8.0, 2.0
CLIP = "gait_smooth2"
NAMES = ("stand", *KEYS)


class NpzPolicy:
  """A ``VelocityPolicy`` .npz as a batched torch network (same maths as real/policy.py)."""

  def __init__(self, path: Path, device: str) -> None:
    d = np.load(path)
    assert str(d["kind"]) == "velocity", f"{path}: not a velocity policy"
    assert int(d["history"]) == st.HISTORY
    n = sum(1 for k in d.files if k[0] == "w" and k[1:].isdigit())
    t = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float64), device=device)  # noqa: E731
    self.W = [(t(d[f"w{i}"]), t(d[f"b{i}"])) for i in range(n)]
    self.mean, self.std = t(d["mean"]), t(d["std"])
    self.default = t(d["default"]).float()
    self.scale = float(d["scale"])
    self.periods = np.asarray(d["clock_periods"], dtype=float)
    self.commands = np.asarray(d["command_values"], dtype=float)
    self.names = [str(k) for k in d["command_names"]]
    self.source = str(d["source"]) if "source" in d.files else ""
    self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    # Model-free baselines (walking_leap.mf.nets.export_policy): TD3 and SAC bound their
    # actions as squash_bound * tanh(net output). real/policy.py has no such field.
    self.squash = t(d["squash_bound"]) if "squash_bound" in d.files else None

  @torch.no_grad()
  def __call__(self, x: torch.Tensor) -> torch.Tensor:
    x = (x.double() - self.mean) / self.std
    for k, (w, b) in enumerate(self.W):
      x = x @ w.T + b
      if k < len(self.W) - 1:
        x = torch.where(x > 0, x, torch.expm1(x))
    if self.squash is not None:
      x = self.squash * torch.tanh(x)
    return x.float()


def yaw_of(q: torch.Tensor) -> torch.Tensor:
  w, x, y, z = q.unbind(-1)
  return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


STUDENT_TASK = "Walking-Leap-Motion-Gait-Flat-Student-v5"


def make_env(
  hands: int, seed: int, device: str, start: str, sim: str
) -> ManagerBasedRlEnv:
  if sim == "wm":
    cfg = walking_leap_wm_env_cfg(play=True, clip=CLIP)
  else:  # the released student's own simulator (its play config, as eval_keys.py)
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(STUDENT_TASK, play=True)
    if hasattr(cfg.commands["motion"], "fallen_start_prob"):
      cfg.commands["motion"].fallen_start_prob = 0.0
  # "uniform": varied start poses, fixed by seed; "start": the clip's first frame.
  cfg.commands["motion"].sampling_mode = start
  cfg.scene.num_envs = len(NAMES) * hands
  cfg.seed = seed
  return ManagerBasedRlEnv(cfg, device=device)


@torch.no_grad()
def read_state(env: ManagerBasedRlEnv) -> torch.Tensor:
  """``wm.state.read_state`` with the joint positions as the encoders read them: the
  joint plus the encoder's random bias (zero in the world-model task; random in the
  student's simulator, whose action term subtracts it from the targets)."""
  state = st.read_state(env)
  state[:, st.Q] = state[:, st.Q] + env.scene["robot"].data.encoder_bias
  return state


def run(
  policy: NpzPolicy,
  hands: int,
  seed: int,
  noise: bool,
  device: str,
  start: str,
  sim: str = "wm",
) -> dict:
  env = make_env(hands, seed, device, start, sim)
  env.reset()
  hand = st.Hand.from_env(env).to(device)
  assert torch.allclose(hand.default, policy.default, atol=1e-5), "stance differs"
  assert abs(float(hand.scale[0]) - policy.scale) < 1e-6, "action scale differs"
  robot = env.scene["robot"]
  n = len(NAMES) * hands
  velocities, periods = key_table(CLIP)
  assert np.allclose(velocities, policy.commands, atol=1e-6), "command table differs"
  assert np.allclose(periods, policy.periods, atol=1e-6), "clock periods differ"
  table = torch.cat([torch.zeros(1, 3), torch.tensor(velocities)]).to(device)
  command_all = table.repeat_interleave(hands, dim=0)
  period = torch.tensor([1.0, *periods], device=device).repeat_interleave(hands)
  start_hash = hashlib.sha256(
    robot.data.joint_pos.cpu().numpy().round(6).tobytes()
  ).hexdigest()[:16]
  torch.manual_seed(seed + 1)  # the sensor-noise stream, the same for every policy

  dt = env.step_dt
  stand, steps = round(STAND_S / dt), round((STAND_S + HOLD_S) / dt)
  late_from = stand + round(LATE_SKIP_S / dt)
  last = torch.zeros(n, st.N_JOINTS, device=device)
  phase = torch.zeros(n, device=device)
  ring = None
  fell = torch.zeros(n, dtype=torch.bool, device=device)
  late_lin = torch.zeros(n, 2, device=device)
  late_yaw = torch.zeros(n, device=device)
  late_count = 0
  series = torch.zeros(steps, n, 3, device=device)  # heading-frame fwd, left, yaw rate
  turned = torch.zeros(n, device=device)
  p0 = q0 = y_prev = None
  for step in range(steps):
    state = read_state(env)
    holding = step >= stand
    cmd = command_all * float(holding)
    moving = cmd.abs().sum(1) > 0
    angle = 2 * math.pi * phase
    clock = torch.where(
      moving[:, None],
      torch.stack([torch.sin(angle), torch.cos(angle)], -1),
      torch.tensor([0.0, 1.0], device=device),
    )
    phase = torch.where(moving, (phase + dt / period) % 1.0, torch.zeros_like(phase))
    frame = st.frame(state, last, cmd, clock, hand)
    if noise:
      frame = st.add_noise(frame)
    ring = (
      frame[:, None].repeat(1, st.HISTORY, 1)
      if ring is None
      else torch.cat([ring[:, 1:], frame[:, None]], 1)
    )
    action = policy(st.actor_input(ring))
    if step == stand:
      p0 = robot.data.root_link_pos_w[:, :2].clone()
      q0 = robot.data.root_link_quat_w.clone()
      y_prev = yaw_of(q0)
    _, _, term, _, _ = env.step(action)
    last = action
    state = read_state(env)
    lin, yaw_rate = st.heading_velocity(state)
    series[step] = torch.cat([lin, yaw_rate[:, None]], -1)
    height = state[:, st.Z].squeeze(-1)
    fell |= term | (st.tilt(state) > WM_FALL_TILT) | (height < WM_FALL_HEIGHT)
    if step >= stand:
      y_now = yaw_of(robot.data.root_link_quat_w)
      turned += torch.remainder(y_now - y_prev + math.pi, 2 * math.pi) - math.pi
      y_prev = y_now
    if step >= late_from:
      late_lin += lin
      late_yaw += yaw_rate
      late_count += 1

  d = robot.data.root_link_pos_w[:, :2] - p0
  y0 = yaw_of(q0)
  fwd = (torch.cos(y0) * d[:, 0] + torch.sin(y0) * d[:, 1]) * 1e3 / HOLD_S
  left = (-torch.sin(y0) * d[:, 0] + torch.cos(y0) * d[:, 1]) * 1e3 / HOLD_S
  turn = torch.rad2deg(turned) / HOLD_S
  late = torch.cat([late_lin * 1e3, torch.rad2deg(late_yaw)[:, None]], -1) / late_count
  env.close()

  out = {"start_hash": start_hash, "keys": {}}
  alive_all = ~fell
  for i, name in enumerate(NAMES):
    sl = slice(i * hands, (i + 1) * hands)
    alive = alive_all[sl]
    cmd = [float(x) for x in table[i].cpu().numpy()]
    entry = {
      "command": [1e3 * cmd[0], 1e3 * cmd[1], math.degrees(cmd[2])],
      "fell": float(fell[sl].float().mean()),
      "hands_alive": int(alive.sum()),
    }
    for tag, values in (
      ("net", torch.stack([fwd[sl], left[sl], turn[sl]], -1)),
      ("late", late[sl]),
    ):
      v = values[alive].cpu().numpy()
      entry[f"{tag}_mean"] = v.mean(0).tolist() if len(v) else [math.nan] * 3
      entry[f"{tag}_std"] = v.std(0).tolist() if len(v) else [math.nan] * 3
      entry[f"{tag}_per_hand"] = values.cpu().numpy().tolist()
    s = series[:, sl][:, alive]
    ts = torch.stack([s[..., 0] * 1e3, s[..., 1] * 1e3, torch.rad2deg(s[..., 2])], -1)
    entry["series_mean"] = ts.mean(1).cpu().numpy().round(3).tolist()
    entry["series_std"] = ts.std(1).cpu().numpy().round(3).tolist()
    out["keys"][name] = entry
  return out


def check_against_loop(policy: NpzPolicy, path: Path, device: str) -> float:
  """Largest gap between this batched network and real/policy.py on random windows."""
  sys.path.insert(0, str(ROOT))
  from real.policy import VelocityPolicy

  ref = VelocityPolicy(str(path))
  rng = np.random.default_rng(0)
  worst = 0.0
  for _ in range(16):
    window = torch.tensor(
      rng.normal(size=(1, st.HISTORY, st.FRAME_DIM)), dtype=torch.float32
    )
    x = st.actor_input(window).to(device)
    mine = policy(x).cpu().numpy()[0]
    theirs = ref.net(x.cpu().numpy()[0].astype(float))
    if policy.squash is not None:
      theirs = policy.squash.cpu().numpy() * np.tanh(theirs)
    worst = max(worst, float(np.abs(mine - theirs).max()))
  return worst


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--policy", action="append", required=True, help="label=path.npz")
  parser.add_argument("--hands", type=int, default=32)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--start", choices=("uniform", "start"), default="uniform")
  parser.add_argument(
    "--sim",
    choices=("wm", "student"),
    default="wm",
    help="wm: the measured hand of the world-model task; student: Student-v5's own play env",
  )
  parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "eval" / "paired")
  parser.add_argument(
    "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
  )
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  summary = {
    "protocol": {
      "simulator": (
        "walking_leap_wm_env_cfg(play=True, clip='gait_smooth2')"
        if args.sim == "wm"
        else f"{STUDENT_TASK} play config"
      ),
      "start_frames": args.start,
      "hands_per_key": args.hands,
      "seed": args.seed,
      "stand_s": STAND_S,
      "hold_s": HOLD_S,
      "late_window_s": HOLD_S - LATE_SKIP_S,
      "fall": f"tilt > {WM_FALL_TILT} rad or height < {WM_FALL_HEIGHT} m",
    },
    "results": {},
  }
  for spec in args.policy:
    label, path = spec.split("=", 1)
    path = Path(path)
    policy = NpzPolicy(path, args.device)
    gap = check_against_loop(policy, path, args.device)
    print(
      f"{label}: {path} (sha256 {policy.sha256[:12]}), max gap to real/policy.py {gap:.2e}"
    )
    assert gap < 1e-6, "the batched network does not match the real loop's"
    summary["results"][label] = {
      "path": str(path),
      "sha256": policy.sha256,
      "source": policy.source,
      "loop_gap": gap,
    }
    for noise in (False, True):
      cond = "noisy" if noise else "clean"
      r = run(policy, args.hands, args.seed, noise, args.device, args.start, args.sim)
      summary["results"][label][cond] = r
      print(f"  {cond} (start {r['start_hash']}):")
      for name, e in r["keys"].items():
        c, m, lt = e["command"], e["net_mean"], e["late_mean"]
        print(
          f"    {name:10s} cmd {c[0]:+6.1f} {c[1]:+6.1f} {c[2]:+6.1f} | "
          f"net {m[0]:+6.1f} {m[1]:+6.1f} {m[2]:+6.1f} | "
          f"late {lt[0]:+6.1f} {lt[1]:+6.1f} {lt[2]:+6.1f} | fell {e['fell']:.0%}"
        )
  hashes = {
    (label, cond): res[cond]["start_hash"]
    for label, res in summary["results"].items()
    for cond in ("clean", "noisy")
  }
  assert len(set(hashes.values())) == 1, f"start poses differ: {hashes}"
  tag = ("" if args.start == "uniform" else f"_{args.start}") + (
    "" if args.sim == "wm" else f"_sim-{args.sim}"
  )
  out = args.out / f"paired_h{args.hands}_s{args.seed}{tag}.json"
  out.write_text(json.dumps(summary))
  print(f"wrote {out}")


if __name__ == "__main__":
  main()
