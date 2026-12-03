"""The world-model task (src/walking_leap/wm, docs/supermimic_plan.md), on the CPU."""

import os
import sys

import mjlab  # noqa: F401  (loads entry-point tasks)
import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

from walking_leap.motion_cfg import walking_leap_wm_env_cfg
from walking_leap.wm import state as st
from walking_leap.wm.buffer import Replay
from walking_leap.wm.commands import (
  KEYS,
  ClipGoals,
  KeyCommands,
  KeyCommandsCfg,
  key_table,
)
from walking_leap.wm.export import export_velocity_policy, numpy_matches
from walking_leap.wm.model import Actor, Dynamics

sys.path.insert(
  0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "real")
)
import policy  # noqa: E402

DEVICE = "cpu"
NUM_ENVS = 4


@pytest.fixture(scope="module")
def env():
  cfg = walking_leap_wm_env_cfg()
  cfg.scene.num_envs = NUM_ENVS
  cfg.seed = 0
  env = ManagerBasedRlEnv(cfg, device=DEVICE)
  env.reset()
  yield env
  env.close()


def test_heading_velocity_matches_mjlab():
  """The heading-frame velocity and turn rate from gravity alone equal mjlab's."""
  torch.manual_seed(0)
  n = 2000
  q = torch.nn.functional.normalize(torch.randn(n, 4), dim=-1)
  v_w, w_w = torch.randn(n, 3), torch.randn(n, 3)
  v_b, w_b = quat_apply_inverse(q, v_w), quat_apply_inverse(q, w_w)
  g = quat_apply_inverse(q, torch.tensor([0.0, 0.0, -1.0]).expand(n, 3))
  state = torch.zeros(n, st.STATE_DIM)
  state[:, st.G], state[:, st.V], state[:, st.W] = g, v_b, w_b
  keep = (
    st.tilt(state) < 1.2
  )  # the hand never tilts that far; near 90 deg Euler's pitch degenerates
  q, v_w, w_w, state = q[keep], v_w[keep], w_w[keep], state[keep]
  lin, yaw = st.heading_velocity(state)
  want = quat_apply_inverse(yaw_quat(q), v_w)[:, :2]
  assert torch.allclose(lin, want, atol=1e-4)
  assert torch.allclose(yaw, w_w[:, 2], atol=1e-4)


def test_state_layout_and_frames(env):
  s = st.read_state(env)
  assert s.shape == (NUM_ENVS, st.STATE_DIM)
  data = env.scene["robot"].data
  assert torch.allclose(s[:, st.Q], data.joint_pos)
  # Upright palm-down stance: "down" is -z in the palm frame, tilt about zero.
  assert torch.allclose(s[:, st.G][:, 2], -torch.ones(NUM_ENVS), atol=0.05)
  assert st.tilt(s).max() < 0.1
  assert (s[:, st.Z] > 0.1).all()
  hand = st.Hand.from_env(env)
  f = st.frame(
    s,
    torch.zeros(NUM_ENVS, 16),
    torch.zeros(NUM_ENVS, 3),
    torch.zeros(NUM_ENVS, 2),
    hand,
  )
  assert f.shape == (NUM_ENVS, st.FRAME_DIM) == (NUM_ENVS, 59)
  window = f[:, None].repeat(1, st.HISTORY, 1)
  assert st.actor_input(window).shape == (NUM_ENVS, 295)  # the students' input size


def test_setpoint_follows_the_slew_rule(env):
  """Hand.next_setpoint is what the simulator's action term does in one control step."""
  hand = st.Hand.from_env(env)
  env.reset()
  torch.manual_seed(1)
  s = st.read_state(env)
  for _ in range(5):
    a = torch.randn(NUM_ENVS, 16) * 2.0
    want = hand.next_setpoint(s[:, st.SP], a)
    env.step(a)
    s = st.read_state(env)
    assert torch.allclose(s[:, st.SP], want, atol=1e-5)


def test_fall_rules_agree():
  """The sim's termination and the world model's soft one use the same thresholds."""
  cfg = st.RewardCfg()
  s = torch.zeros(3, st.STATE_DIM)
  s[:, st.G] = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.8, 0.0, -0.6]])
  s[:, st.Z] = torch.tensor([[0.13], [0.05], [0.13]])
  p = st.fall_probability(s, cfg)
  assert p[0] < 0.01 and p[1] > 0.99 and p[2] > 0.99


def test_clock_and_keys_match_the_real_loop():
  """KeyCommands' clock is the one real/policy.py runs, and its period the same key's."""
  table = key_table("gait_smooth2")
  dt = 0.02
  keys = KeyCommands(1, dt, KeyCommandsCfg(combo_prob=0.0), DEVICE, table)
  # A policy file with the same keys, to borrow its clock.
  hand_default = np.zeros(16)
  d = {
    "kind": "velocity", "history": 5, "mean": np.zeros(295), "std": np.ones(295),
    "default": hand_default, "scale": 0.25, "lo": -np.ones(16), "hi": np.ones(16),
    "clock_period": float(np.median(table[1])), "clock_periods": table[1],
    "command_names": list(KEYS), "command_values": table[0],
    "w0": np.zeros((16, 295)), "b0": np.zeros(16),
  }  # fmt: skip
  path = os.path.join(os.path.dirname(__file__), "_wm_policy_tmp.npz")
  np.savez(path, **d)
  try:
    real = policy.VelocityPolicy(path)
    script = (
      [table[0][0]] * 30 + [np.zeros(3)] * 5 + [table[0][4]] * 40 + [table[0][3]] * 20
    )
    for command in script:
      keys.command = torch.tensor(command, dtype=torch.float32)[None]
      keys.timer[:] = 1e9
      _, clock = keys.step()
      want = real.clock(np.asarray(command, float))
      assert np.allclose(clock[0].numpy(), want, atol=1e-5)
  finally:
    os.remove(path)


def test_key_commands_distribution():
  keys = KeyCommands(2000, 0.02, KeyCommandsCfg(), DEVICE)
  seen = torch.zeros(2000, 3)
  for _ in range(400):
    cmd, clock = keys.step()
    assert clock.shape == (2000, 2)
    seen = torch.maximum(seen, cmd.abs())
  assert ((seen > 0).float().mean(0) > 0.5).all()  # every axis gets commanded
  stand = ((cmd == 0).all(1)).float().mean()
  assert 0.05 < stand < 0.3


def test_clip_goals_read_the_plan():
  goals = ClipGoals("gait_smooth2", DEVICE)
  cmd, clock, q, g = goals.at(torch.tensor([0, 100, 10**9]))
  assert cmd.shape == (3, 3) and clock.shape == (3, 2) and q.shape == (3, 16)
  assert torch.allclose(g.norm(dim=-1), torch.ones(3), atol=1e-3)


def test_replay_windows_never_cross_a_reset():
  buf = Replay(envs=3, length=40, device=DEVICE)
  hand_state = torch.zeros(3, st.STATE_DIM)
  for t in range(100):  # an env resets every 7 steps, another every 11, one never
    ep = torch.tensor([t % 7, t % 11, t])
    buf.insert(
      clip_frame=torch.zeros(3, dtype=torch.long),
      ep_step=ep,
      state=hand_state + torch.arange(3)[:, None] * 0 + ep[:, None].float(),
      action=torch.zeros(3, 16),
      last_action=torch.zeros(3, 16),
      command=torch.zeros(3, 3),
      clock=torch.zeros(3, 2),
    )
  states, actions = buf.windows(4, 256)
  assert states.shape == (256, 5, st.STATE_DIM) and actions.shape == (256, 4, 16)
  # The stored "ep_step" rides in the state: it must count up by one inside a window.
  inside = states[:, :, 0]
  assert torch.allclose(inside[:, 1:] - inside[:, :-1], torch.ones(256, 4))


def test_replay_start_windows_pad_with_the_first_frame():
  buf = Replay(envs=1, length=30, device=DEVICE)
  hand = st.Hand(
    default=torch.zeros(16), scale=torch.ones(16), lo=-torch.ones(16), hi=torch.ones(16),
    soft_lo=-torch.ones(16), soft_hi=torch.ones(16), dt=0.02,
  )  # fmt: skip
  for t in range(20):
    s = torch.zeros(1, st.STATE_DIM)
    s[:, st.Q] = float(t)
    buf.insert(
      clip_frame=torch.zeros(1, dtype=torch.long),
      ep_step=torch.tensor([t % 10]),  # an episode starts at t = 10
      state=s,
      action=torch.zeros(1, 16),
      last_action=torch.zeros(1, 16),
      command=torch.zeros(1, 3),
      clock=torch.zeros(1, 2),
    )
  out = buf.starts(512, hand, (0, 1))
  assert out["window"].shape == (512, st.HISTORY, st.FRAME_DIM)
  q = out["window"][:, :, st.FRAME["joint_pos"]][..., 0]  # joint 0 of each frame
  ep = (out["state"][:, 0] % 10).long()  # steps since the episode began
  for i in range(512):
    if ep[i] < st.HISTORY - 1:  # the oldest frames repeat the episode's first
      first = out["state"][i, 0] - ep[i]
      assert (q[i, : st.HISTORY - 1 - ep[i]] == first).all()
    assert q[i, -1] == out["state"][i, 0]


def test_dynamics_fits_a_few_simulator_steps(env):
  """Calibrated and trained on the sim's own transitions, the model beats copying the
  state (the baseline that predicts no change) on held-out steps."""
  hand = st.Hand.from_env(env)
  env.reset()
  torch.manual_seed(0)
  states, actions = [st.read_state(env)], []
  for _ in range(60):
    a = torch.randn(NUM_ENVS, 16) * 0.3
    env.step(a)
    states.append(st.read_state(env))
    actions.append(a)
  s = torch.stack(states)  # [T+1, B, D]
  a = torch.stack(actions)
  dyn = Dynamics((64, 64))
  s0, s1 = s[:-1].flatten(0, 1), s[1:].flatten(0, 1)
  a0 = a.flatten(0, 1)
  dyn.calibrate(s0, s1)
  new_sp = hand.next_setpoint(s0[:, st.SP], a0)
  dyn.inputs.update(dyn.features(s0, new_sp, hand))
  opt = torch.optim.Adam(dyn.parameters(), lr=3e-3)
  train = slice(0, 160)
  for _ in range(150):
    pred = dyn(s0[train], a0[train], hand)
    loss = sum(dyn.loss_terms(pred, s1[train]).values())
    opt.zero_grad()
    loss.backward()
    opt.step()
  with torch.no_grad():
    held = slice(160, None)
    fit = sum(dyn.loss_terms(dyn(s0[held], a0[held], hand), s1[held]).values())
    copy = sum(dyn.loss_terms(s0[held], s1[held]).values())
  assert torch.isfinite(fit) and fit < copy
  assert torch.allclose(
    dyn(s0[:5], a0[:5], hand)[:, st.G].norm(dim=-1), torch.ones(5), atol=1e-4
  )


def test_export_runs_in_the_real_loop_layout(env, tmp_path):
  """The numpy policy of the loop reads the same inputs the actor does and gives the
  same actions."""
  hand = st.Hand.from_env(env)
  actor = Actor((32, 16))
  actor.inputs.update(torch.randn(256, st.HISTORY * st.FRAME_DIM))
  table = key_table("gait_smooth2")
  path = tmp_path / "p.npz"
  export_velocity_policy(actor, hand, table, path)
  torch.manual_seed(0)
  frames = torch.randn(6, st.HISTORY, st.FRAME_DIM)
  assert numpy_matches(actor, path, frames) < 1e-4
  # And the loop's own input builder lays the history out as actor_input does.
  loop = policy.VelocityPolicy(str(path))
  rng = np.random.default_rng(0)
  seq = rng.normal(size=(st.HISTORY, st.FRAME_DIM))
  cmd = seq[:, st.FRAME["command"]]
  clock = seq[:, st.FRAME["clock"]]
  built = None
  loop.last = seq[0, st.FRAME["actions"]]
  for i in range(st.HISTORY):
    loop.last = seq[i, st.FRAME["actions"]]
    built = loop.obs(
      cmd[i],
      seq[i, st.FRAME["joint_pos"]] + loop.default,
      seq[i, st.FRAME["joint_vel"]],
      seq[i, st.FRAME["base_ang_vel"]],
      seq[i, st.FRAME["projected_gravity"]],
      clock=clock[i],
    )
  # The loop starts a history by repeating the first frame: with HISTORY frames in, the
  # oldest are the first frame repeated only until it is overwritten.
  want = st.actor_input(torch.tensor(seq, dtype=torch.float32)[None])[0].numpy()
  # frames 0..HISTORY-1 pushed one by one: the first pushed repeats HISTORY times and
  # then slides out, so the loop's window is the last HISTORY frames in order.
  assert np.allclose(built, want, atol=1e-5)


def test_training_loop_runs_on_a_tiny_setup(tmp_path):
  """A few iterations of the whole loop on eight envs: finite losses, a checkpoint and a
  policy file, the evaluation runs. (Correctness of learning is judged on Modal.)"""
  from walking_leap.wm.trainer import TrainCfg, Trainer

  cfg = TrainCfg(
    num_envs=8, buffer_len=60, warmup_steps=40, collect_steps=1, iterations=3,
    wm_hidden=(32, 32), actor_hidden=(32, 16), critic_hidden=(32, 16),
    wm_batches=2, wm_batch=64, pi_batch=32, horizon=4, log_every=1, save_every=3,
    eval_every=3, eval_hands=1,
  )  # fmt: skip
  trainer = Trainer(cfg, DEVICE, tmp_path)
  trainer.train()
  assert (tmp_path / "model_3.pt").exists() and (tmp_path / "policy_3.npz").exists()
  rows = [
    __import__("json").loads(x)
    for x in (tmp_path / "metrics.jsonl").read_text().splitlines()
  ]
  fit = [r for r in rows if "WM/loss" in r]
  assert fit and all(
    np.isfinite(r["WM/loss"]) and np.isfinite(r["Policy/return"]) for r in fit
  )
  ev = [r for r in rows if "Eval/forward_mm_s" in r]
  assert ev and all(np.isfinite(v) for v in ev[-1].values())
  trainer.env.close()
