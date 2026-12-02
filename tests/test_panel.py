"""The control panel (real/panel/): its clips, its 3D model, a session on the twin."""

import json
import os
import sys
import time

import mujoco
import numpy as np
from mjlab.entity import Entity

from walking_leap import robot

REAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "real")
sys.path.insert(0, REAL)
sys.path.insert(0, os.path.join(REAL, "panel"))
import server  # noqa: E402
import wlc  # noqa: E402


def test_moves_and_emotes_chain_from_the_stand():
  """Every move and emote starts and ends in one pose: the stand, or lying (as a session
  starts), within 0.05 rad, so they chain."""
  pose = {"stand": wlc.Clip("stand_up").q[-1], "lying": wlc.Clip("stand_up").q[0]}
  names = list(server.MOVES.values()) + [e for e, _ in server.EMOTES]
  for name in names:
    c = wlc.Clip(name)
    assert c.start == c.end and c.start in pose, name
    assert c.start == "stand" or name not in server.MOVES.values(), (
      name
    )  # moves: standing
    assert np.abs(c.q[0] - pose[c.start]).max() <= 0.05, name
    assert np.abs(c.q[-1] - pose[c.start]).max() <= 0.05, name


def test_the_dead_crawl_lies_and_stays_safe():
  """The dead crawl never stands: lying from start to end, its plan tilts the palm less
  than 30 deg, no joint faster than 3 rad/s, the thumb as lying."""
  c, lying = wlc.Clip("crawl_dead"), wlc.Clip("stand_up").q[0]
  assert (c.start, c.end) == ("lying", "lying")
  tilt = np.degrees(np.arccos(np.clip(-c.grav[:, 2], -1, 1)))
  assert tilt.max() < 30
  assert np.abs(np.diff(c.q, axis=0)).max() * wlc.HZ <= 3.0
  thumb = [wlc.JOINT_NAMES.index(n) for n in ("th_cmc", "th_axl", "th_mcp", "th_ipl")]
  assert np.abs(c.q[:, thumb] - lying[thumb]).max() < 1e-6


def test_moves_go_where_their_keys_say():
  """W forward, S back, A left (thumb side), D right, Q turns left, E right (planned)."""
  want = {
    "w": (1, 0, 0),
    "s": (-1, 0, 0),
    "a": (0, 1, 0),
    "d": (0, -1, 0),
    "q": (0, 0, 1),
    "e": (0, 0, -1),
  }
  for key, sign in want.items():
    end = wlc.Clip(server.MOVES[key]).palm[-1]
    got = (end[0] * 1e3, end[1] * 1e3, np.degrees(end[2]))  # mm, mm, degrees
    for value, s in zip(got, sign, strict=True):
      if s:
        assert value * s > 5, (key, got)
    if not sign[2]:
      assert abs(got[2]) < 1, (key, got)


def test_catalog_lists_every_key():
  info = server.catalog({})
  assert set(info["moves"]) == set("wasdqe")
  assert {e["name"] for e in info["emotes"]} >= {
    "bow",
    "crawl_dead",
    "crawl_happy",
    "pushups",
  }


def test_3d_model_is_the_repos():
  """hand.json was made from the hand as it is now (make_model.py): same bodies, same frames."""
  with open(os.path.join(REAL, "panel", "static", "hand.json")) as f:
    saved = json.load(f)
  m = Entity(robot.get_leap_hand_cfg(as_built=True, feet=False)).spec.compile()
  assert [b["name"] for b in saved["bodies"]] == [
    m.body(i).name for i in range(1, m.nbody)
  ]
  for i, b in enumerate(saved["bodies"]):
    np.testing.assert_allclose(b["pos"], m.body_pos[i + 1], atol=1e-6)
  d = mujoco.MjData(m)
  check = saved["checks"][0]
  d.qpos[:3], d.qpos[3:7] = check["root_pos"], check["root_quat"]
  for i, n in enumerate(robot.JOINT_NAMES):
    d.qpos[m.joint(n).qposadr[0]] = check["q"][i]
  mujoco.mj_kinematics(m, d)
  np.testing.assert_allclose(d.xpos[1:], check["xpos"], atol=1e-6)


def test_a_twin_session_connects_and_stops():
  s = server.Session("twin", (1200, 0, 600), {})
  assert s.start()[0]
  t0 = time.monotonic()
  while s.state != "on" and time.monotonic() - t0 < 60:
    time.sleep(0.1)
  assert s.state == "on" and s.where == "lying"
  time.sleep(0.5)
  assert s.status()["q"] is not None
  assert s.ask("clip", "step_forward")[0]  # queued; lying, so it gets skipped
  time.sleep(0.3)
  assert s.stop()[0]
  s.thread.join(20)
  assert s.state == "off"
  texts = [e[2] for e in s.events]
  assert any("skipped" in t for t in texts) and texts[-1] == "torque off"


def test_keys_and_the_joystick_follow_the_policy():
  old = server.walk_keys({"forward": 0, "back": 0, "turn_left": 0, "turn_right": 0})
  assert old == {"w": "forward", "s": "back", "q": "turn_left", "e": "turn_right"}
  carrot = server.walk_keys(
    {"forward": 0, "back": 0, "forward_left": 0, "forward_right": 0}
  )
  assert carrot == {
    "w": "forward",
    "s": "back",
    "q": "forward_left",
    "e": "forward_right",
  }
  r = np.array(
    [[-0.02, 0.03], [0.0, 0.0], [-0.3, 0.3]]
  )  # back 20, forward 30 mm/s, 0.3 rad/s
  np.testing.assert_allclose(server.stick_command(0, 1, r), [0.03, 0, 0])
  np.testing.assert_allclose(server.stick_command(0, -0.5, r), [-0.01, 0, 0])
  np.testing.assert_allclose(server.stick_command(-1, 1, r), [0.03, 0, 0.3])  # up-left
  np.testing.assert_allclose(
    server.stick_command(0.5, 0, r), [0, 0, -0.15]
  )  # right: turn right
  np.testing.assert_allclose(
    server.stick_command(9, 9, r), [0.03, 0, -0.3]
  )  # never out of it


def test_a_fake_session_walks_with_a_velocity_policy(tmp_path):
  """A velocity policy on the fake motors, live: a held key walks (the policy's targets
  are sent), released it stands still, the joystick steers inside the policy's range, and
  the walk ends back on the stance."""
  import policy

  from walking_leap.env_cfg import ACTION_SCALE
  from walking_leap.motion_cfg import STUDENT_HISTORY

  n = STUDENT_HISTORY * sum(policy.VELOCITY_SIZES)
  f = tmp_path / "student.npz"
  rng = np.random.default_rng(0)
  np.savez(
    f, w0=rng.normal(0, 0.01, (16, n)), b0=np.zeros(16), mean=np.zeros(n), std=np.ones(n),
    default=wlc.Clip("lie_down").q[0], scale=ACTION_SCALE, lo=-np.ones(16) * 9,
    hi=np.ones(16) * 9, kind="velocity", history=STUDENT_HISTORY,
    command_names=["forward", "forward_left"], command_values=[[0.03, 0, 0], [0.03, 0, 0.3]],
    command_range=[[-0.02, 0.03], [0.0, 0.0], [-0.3, 0.3]],
    source=json.dumps(dict(run="a_run_s42", checkpoint="model_7.pt")),
  )  # fmt: skip
  pol = server.catalog({"student": str(f)})["policies"]["student"]
  assert pol["kind"] == "velocity" and pol["commands"]["forward"] == [30.0, 0.0, 0.0]
  assert pol["keys"] == {"w": "forward", "q": "forward_left"}
  assert pol["range"] == [[-20.0, 30.0], [0.0, 0.0], [-17.2, 17.2]]
  assert pol["source"] == "a_run_s42 / model_7.pt"

  def wait(cond, s=40):
    t0 = time.monotonic()
    while not cond() and time.monotonic() - t0 < s:
      time.sleep(0.05)
    assert cond()

  s = server.Session("fake", (1200, 0, 600), {"student": str(f)})
  assert s.start()[0]
  wait(lambda: s.state == "on")
  assert not s.walk("forward", True)[0]  # no velocity policy yet
  assert s.ask("clip", "stand_up")[0]
  wait(lambda: s.status()["where"] == "stand" and s.clip is None)
  assert s.set_policy("student", True)[0]
  assert not s.walk("turn_left", True)[0]  # not one of its commands
  assert s.walk("forward")[0] and not s.walk_pending  # a repeat alone starts nothing
  assert s.walk("forward", True)[0]
  wait(lambda: s.status()["walk_cmd"] == "forward", 5)
  for _ in range(8):
    time.sleep(0.1)
    s.walk("forward")
  assert s.status()["walking"] and s.status()["policy_on"]
  assert not s.set_policy(None, False)[0]  # not while walking
  time.sleep(server.WALK_ALIVE_S + 0.2)  # the page goes quiet: it stands still
  assert s.status()["walk_cmd"] == "stand"
  assert s.walk("forward_left")[0]  # Q on this policy: curve left
  time.sleep(0.1)
  assert s.status()["walk_vec"] == [30.0, 0.0, 17.2]
  assert s.walk_stick(0.5, 1.0)[0]  # the joystick: up and a bit right
  time.sleep(0.1)
  assert s.status()["walk_cmd"] == "joystick"
  assert s.status()["walk_vec"] == [30.0, 0.0, -8.6]
  assert s.walk_stick(0.0, 0.0)[0]  # back in the middle: stand still
  time.sleep(0.1)
  assert s.status()["walk_cmd"] == "stand"
  assert s.end_walk()[0]
  wait(lambda: not s.walking, 10)
  assert s.status()["where"] == "stand"
  assert s.stop()[0]
  s.thread.join(40)
  texts = [e[2] for e in s.events]
  assert "steer: forward" in texts and any(t.startswith("steer: done") for t in texts)
  assert texts[-1] == "torque off"


def test_the_last_abort_stays_until_the_next_connection():
  """The page keeps the guard that stopped the hand on screen: an ABORT (or a session
  ended on an error) is kept through later events, a new connection clears it."""
  s = server.Session("fake", (1200, 0, 600), {})
  s.event("torque on, lying, 22-24 C")
  assert s.status()["last_abort"] is None
  s.event("ABORT: rf_mcp at its current limit for 1.5 s -> hold, then torque off")
  s.event("torque off")
  last = s.status()["last_abort"]
  assert last["text"].startswith("ABORT: rf_mcp") and last["id"] == 2
  assert s.start()[0] and s.status()["last_abort"] is None
  t0 = time.monotonic()
  while s.state != "on" and time.monotonic() - t0 < 40:
    time.sleep(0.05)
  assert s.stop()[0]
  s.thread.join(40)
  assert s.state == "off"


def test_the_panel_names_its_commit_and_who_has_its_port(monkeypatch, capsys):
  """The page shows the commit the server runs; a taken port is explained, not a
  traceback (an ssh tunnel started on the hand's PC once took it)."""
  import socket

  commit = server.repo_commit()
  assert commit and all(c in "0123456789abcdef" for c in commit)
  with socket.socket() as taken:
    taken.bind(("127.0.0.1", 0))
    taken.listen()
    port = taken.getsockname()[1]
    monkeypatch.setattr(sys, "argv", ["server.py", "--fake", "--port", str(port)])
    assert server.main() == 1
  assert f"port {port} is taken" in capsys.readouterr().err


def test_exported_policies_are_named_and_keep_their_ranges(tmp_path):
  """export_policy names a file after its run's task, seed and iteration, records where
  it came from, and reads the velocity ranges the run trained on from its params/env.yaml
  (mjlab's Python tags read safely); a run without them gets none (keys only)."""
  import export_policy

  run = "2026-11-27_02-50-07_Walking-Leap-Motion-Gait-Flat-Velocity-v0_s42"
  assert (
    export_policy.default_name(f"outputs/hf/runs/{run}/model_1200.pt")
    == "Motion-Gait-Flat-Velocity-v0_s42_it1200"
  )
  assert export_policy.default_name("runs/2026-11-25_11-43-22/model_2999.pt") == (
    "2026-11-25_11-43-22_it2999"
  )
  source = json.loads(export_policy.source_of(f"outputs/hf/runs/{run}/model_1200.pt"))
  assert source["run"] == run and source["checkpoint"] == "model_1200.pt"

  params = tmp_path / run / "params"
  params.mkdir(parents=True)
  (params / "env.yaml").write_text(
    "commands:\n"
    "  motion:\n"
    "    class_type: !!python/name:walking_leap.mdp.GaitMotionCommand ''\n"
    "  twist:\n"
    "    resampling_time_range: !!python/tuple\n    - 0.5\n    - 3.0\n"
    "    ranges:\n"
    "      lin_vel_x: !!python/tuple\n      - -0.02\n      - 0.03\n"
    "      lin_vel_y: !!python/tuple\n      - -0.01\n      - 0.015\n"
    "      ang_vel_z: !!python/tuple\n      - -0.33\n      - 0.33\n"
    "scene:\n"
    "  joints: !!python/object/apply:builtins.slice\n  - 0\n  - 3\n  - null\n"
  )
  np.testing.assert_allclose(
    export_policy.trained_command_range(str(tmp_path / run)),
    [[-0.02, 0.03], [-0.01, 0.015], [-0.33, 0.33]],
  )
  (params / "env.yaml").write_text("commands:\n  motion:\n    debug_vis: false\n")
  assert export_policy.trained_command_range(str(tmp_path / run)) is None
  assert export_policy.trained_command_range(str(tmp_path / "no_such_run")) is None


def test_move_keys_play_the_gait_clips_a_policy_tracks():
  """W A S D Q E play the scripted steps, or the fast gait clips (stand to stand) when
  the selected policy tracks them."""
  from types import SimpleNamespace

  for name in server.GAIT_MOVES.values():
    c = wlc.Clip(name)
    assert (c.start, c.end) == ("stand", "stand"), name
  tracker = SimpleNamespace(clip="gait", covers=lambda n: n.startswith("gait_"))
  for key, step in server.MOVES.items():
    assert server.move_clip(key, None) == step
    assert server.move_clip(key, tracker) == server.GAIT_MOVES[key]


# ---------------------------------------------------------------------------- world-model data
def _walker(tmp_path, name="walker", clock=1.0, ranged=True):
  """A forward walker's file (a clock, the medium band) with small random weights."""
  import policy

  from walking_leap.env_cfg import ACTION_SCALE

  hist = 5
  n = hist * sum(policy.CLOCK_SIZES if clock else policy.VELOCITY_SIZES)
  rng = np.random.default_rng(0)
  extra = dict(clock_period=clock) if clock else {}
  if ranged:
    extra["command_range"] = [[0.025, 0.045], [0.0, 0.0], [-0.15, 0.15]]
  f = tmp_path / f"{name}.npz"
  np.savez(
    f, w0=rng.normal(0, 0.01, (16, n)), b0=np.zeros(16), mean=np.zeros(n), std=np.ones(n),
    default=wlc.Clip("stand_up").q[-1], scale=ACTION_SCALE, lo=-np.ones(16) * 9,
    hi=np.ones(16) * 9, kind="velocity", history=hist,
    command_names=["forward", "forward_left", "forward_right"],
    command_values=[[0.035, 0, 0], [0.035, 0, 0.1], [0.035, 0, -0.1]], **extra,
  )  # fmt: skip
  return str(f)


def _wait(cond, s=40):
  t0 = time.monotonic()
  while not cond() and time.monotonic() - t0 < s:
    time.sleep(0.05)
  assert cond()


def test_wm_programs_cover_the_band_as_the_walkers_trained(tmp_path):
  """The coverage program holds the band's low, middle and high speeds, turns both ways
  held and while walking, and stops; each walk's speed ramps up from 0 over 1 s, a turn
  changes at most full range a second, a stop is at once, nothing leaves the range. A
  policy without a range gets its keys in turn."""
  import wmdata
  from policy import VelocityPolicy

  p = VelocityPolicy(_walker(tmp_path))
  progs = wmdata.programs(p)
  assert set(progs) == {"coverage", "straight", "turns", "stops"}
  prog = wmdata.Program("coverage", *progs["coverage"], p)
  c = []
  while not prog.done:
    c.append(prog.next())
  c = np.array(c)
  assert len(c) == round(prog.total_s * 50) and 90 < prog.total_s < 110
  fwd, left, turn = c.T
  assert (left == 0).all() and fwd.min() >= 0 and fwd.max() <= 0.045 + 1e-12
  assert np.abs(turn).max() <= 0.15 + 1e-12
  for v in (0.025, 0.035, 0.045):  # each speed held 7 s or more (8 s, less the ramp)
    assert (np.abs(fwd - v) < 1e-9).sum() >= 7 * 50 - 1, v
  assert (np.abs(turn - 0.1) < 1e-9).sum() >= 7 * 50 - 1  # left held, 2/3 of full
  assert (np.abs(turn + 0.1) < 1e-9).sum() >= 7 * 50 - 1
  assert np.isclose(turn.max(), 0.15) and np.isclose(turn.min(), -0.15)  # the sweep
  starts = np.flatnonzero((fwd[1:] > 0) & (fwd[:-1] == 0)) + 1
  stops = np.flatnonzero((fwd[1:] == 0) & (fwd[:-1] > 0)) + 1
  assert len(starts) == len(stops) >= 9
  for i in starts:  # 1 s up, then held
    assert np.all(np.diff(fwd[i : i + 50]) > 0) and fwd[i + 49] == fwd[i + 50]
  assert (turn[stops] == 0).all()  # a stop stops the turn too
  steady = np.setdiff1d(np.arange(1, len(c)), stops)
  assert np.abs(np.diff(turn))[steady - 1].max() <= 0.3 / 50 + 1e-12

  keys = VelocityPolicy(_walker(tmp_path, "keys", ranged=False))
  ((name, (title, steps)),) = wmdata.programs(keys).items()
  assert name == "keys" and [s[2] for s in steps[1::2]] == list(keys.commands)


def test_wm_markers_split_and_drop():
  """A Flick cuts 3 rows at the twin's push (on the hand: the second before it), "moving it" drops from half a second before it
  went on until it went off, "bad" drops the segment it ends, a fall ends one (and says
  so), a change of what drove the hand splits."""
  import wmdata

  n, k = 400, wmdata.SLICES
  rows = np.zeros((n, wmdata.WIDTH))
  rows[:, k["kind"]], rows[:, k["live"]], rows[:, k["policy_idx"]] = 1, 1, 0
  rows[:50, k["kind"]] = 0  # holding, then walking
  markers = [
    dict(kind="record_on", tick=0), dict(kind="flick", tick=120, push_tick=100),
    dict(kind="handled_on", tick=200, drop_from=175), dict(kind="handled_off", tick=260),
    dict(kind="bad", tick=330), dict(kind="fall", tick=400), dict(kind="record_off", tick=400),
  ]  # fmt: skip
  seg, keep, cause, bad = wmdata.segments(rows, markers)
  assert not keep[99:102].any() and keep[98] and keep[102]
  assert not keep[175:260].any() and keep[174] and keep[260]
  assert [int(seg[i]) for i in (0, 50, 102, 260, 330)] == [0, 1, 2, 3, 4]
  assert seg[49] == 0 and seg[98] == 1 and seg[174] == 2 and seg[399] == 4
  assert bad == [3]  # [260, 330), the one the press ended
  assert cause["2"] == "flick" and cause["3"] == "handled" and cause["end_4"] == "fall"
  hand = [dict(kind="record_on", tick=0), dict(kind="flick", tick=120, push_tick=None)]
  seg, keep, cause, bad = wmdata.segments(
    rows, hand
  )  # the hand's: the second before it
  assert not keep[70:121].any() and keep[69] and keep[121] and seg[121] == seg[69] + 1


def test_wm_noise_only_where_allowed(tmp_path):
  """Action noise: never on the real hand unless the panel was started with
  --allow-noise, then at most 0.1; on the policy's raw action, capped at 2 sigma, kept as
  its last action; off, the policy is as it was."""
  from types import SimpleNamespace

  import wmdata
  from policy import VelocityPolicy

  s = SimpleNamespace(mode="real", event=lambda t: None, policy=None)
  assert not wmdata.Collector(s).set_noise(0.1)["ok"]
  c = wmdata.Collector(s, allow_noise=True)
  assert not c.set_noise(0.2)["ok"] and c.set_noise(0.1)["ok"]
  s.mode = "twin"
  c = wmdata.Collector(s)
  assert not c.set_noise(0.7)["ok"] and c.set_noise(0.3)["ok"]
  p = VelocityPolicy(_walker(tmp_path))
  clean = VelocityPolicy(_walker(tmp_path))
  s.policy = p
  c._noise_on_policy()
  x = [
    np.array([0.035, 0, 0]),
    clean.default,
    np.zeros(16),
    np.zeros(3),
    np.array([0, 0, -1.0]),
  ]
  a = p.act(*x)
  b = clean.act(*x)
  n = p._wm_noise
  assert np.abs(n).max() <= 0.6 + 1e-12 and np.abs(n).max() > 0
  np.testing.assert_allclose(p.last - clean.last, n, atol=1e-12)
  np.testing.assert_allclose(a - b, p.scale * n, atol=1e-12)
  c.set_noise(0.0)
  c._noise_on_policy()
  assert "net" not in p.__dict__


def test_wm_records_what_the_policy_saw_on_the_fake_motors(tmp_path, monkeypatch):
  """A recording on the fake motors with a program: each walking tick's row is the
  policy's own input frame (the command the stick gave, its clock, its last action), its
  raw action and the targets made from it and sent; the markers split it; the
  transitions mask what the hand can't measure (linear velocity, height, kicks,
  contacts)."""
  import hashlib

  import wmdata

  monkeypatch.setattr(wmdata, "OUT", str(tmp_path / "wm"))
  short = [
    ("stand still", 0.4, (0.0, 0.0, 0.0)), ("straight", 1.6, (0.035, 0.0, 0.0)),
    ("turning", 1.0, (0.035, 0.0, 0.1)), ("stop", 0.6, (0.0, 0.0, 0.0)),
  ]  # fmt: skip
  monkeypatch.setattr(wmdata, "programs", lambda p: {"short": ("a short one", short)})
  f = _walker(tmp_path)
  s = server.Session("fake", (1200, 0, 600), {"walker": f})
  assert not s.wm.ask_record(True)["ok"]  # not connected
  assert s.start()[0]
  _wait(lambda: s.state == "on")
  assert s.wm.ask_record(True)["ok"]
  _wait(lambda: s.wm.rec is not None, 5)
  assert s.ask("clip", "stand_up")[0]
  _wait(lambda: s.status()["where"] == "stand" and s.clip is None)
  assert not s.wm.start_program("short")["ok"]  # no velocity policy yet
  assert s.set_policy("walker", True)[0]
  assert not s.wm.start_program("nope")["ok"]
  assert s.wm.start_program("short")["ok"]
  _wait(lambda: s.walking, 5)
  time.sleep(2.0)
  assert s.wm.mark("flick")["ok"]  # the second before it is cut
  _wait(lambda: s.wm.program is None, 15)
  _wait(lambda: not s.walking, 10)
  assert s.wm.mark("handled")["ok"] and s.wm.handled
  time.sleep(0.3)
  assert s.wm.mark("handled")["ok"] and not s.wm.handled
  time.sleep(0.3)
  assert s.wm.mark("bad")["ok"]
  st = s.wm.state()
  assert st["recording"] and st["rows"] > 200 and st["policy_rows"] > 150
  assert s.stop()[
    0
  ]  # still recording: the stop and the lying down too, saved at torque off
  s.thread.join(60)
  assert s.state == "off" and s.wm.rec is None and os.path.exists(s.wm.last_file)
  texts = [e[2] for e in s.events]
  assert any(t.startswith("program short 2/4: straight") for t in texts)
  assert "program short: done" in texts

  d = np.load(s.wm.last_file)
  meta = json.loads(str(d["meta"]))
  assert meta["gains"] == [1200, 0, 600] and meta["current_limit_ma"] == 450
  (pol,) = meta["policies"]
  assert pol["md5"] == hashlib.md5(open(f, "rb").read()).hexdigest()
  assert pol["command_range"] == [[0.025, 0.045], [0.0, 0.0], [-0.15, 0.15]]
  assert "commit" in meta and meta["mode"] == "fake"  # None in a copy without git
  w = d["kind"][:, 0] == 1
  assert (
    w.sum() > 150 and (d["exact"][w, 0] == 1).all() and (d["live"][w, 0] == 1).all()
  )
  from policy import VelocityPolicy

  p = VelocityPolicy(f)
  np.testing.assert_allclose(d["policy_q"][w], np.clip(p.default + p.scale * d["action"][w], p.lo, p.hi), atol=1e-5)  # fmt: skip
  hand = wlc.Hand((1200, 0, 600), fake=True)
  np.testing.assert_allclose(
    d["sent"][w], np.clip(d["policy_q"][w], hand.lo, hand.hi), atol=1e-5
  )
  np.testing.assert_array_equal(
    d["command"][w], d["stick"][w]
  )  # what the stick gave, that tick
  i = np.flatnonzero(w)
  pair = i[1:][np.diff(i) == 1]
  np.testing.assert_allclose(d["last_action"][pair], d["action"][pair - 1], atol=1e-6)
  fwd = d["command"][w, 0]
  assert fwd.max() <= 0.035 + 1e-6 and (d["source"][w, 0] == 2).any()
  go = w & (d["command"][:, 0] > 0)
  ang = np.unwrap(np.arctan2(d["clock"][go, 0], d["clock"][go, 1]).astype(float))
  steps = np.diff(ang)[np.diff(np.flatnonzero(go)) == 1]
  np.testing.assert_allclose(steps, 2 * np.pi / 50, atol=1e-4)  # 1 s period
  assert np.allclose(d["temps"][w][-50:], 25) and (d["temps_age"][w][-50:] < 2).all()
  assert np.isfinite(d["late_ms"][w]).all()
  kinds = [m["kind"] for m in meta["markers"]]
  assert {"flick", "handled_on", "handled_off", "bad", "stop"} <= set(kinds)
  log = sorted(f for f in os.listdir(wlc.LOGS) if f.endswith("_panel_fake.npz"))[-1]
  cmd = np.load(os.path.join(wlc.LOGS, log))["cmd"]
  rows = d["cmd_row"][:, 0].astype(
    int
  )  # every tick from Record to torque off, none missed
  assert (np.diff(rows) == 1).all() and rows[-1] == len(cmd) - 1
  np.testing.assert_allclose(d["sent"], cmd[rows, 3:19], atol=1e-5)
  assert meta["bad_segments"] and not d["keep"].all()

  eps = wmdata.transitions(s.wm.last_file, min_len=10)
  assert len(eps) == 2  # the walk, cut at the Flick
  for e in eps:
    L = len(e["action"])
    a, b = e["rows"]
    assert e["state"].shape == (L + 1, 42) and b - a == L
    assert (~e["state_mask"][38:]).all() and e["state_mask"][:38].all()
    assert np.isnan(e["state"][:, 38:]).all() and np.isfinite(e["state"][:, :38]).all()
    assert (
      np.isnan(e["contact"]).all() and not e["contact_known"] and not e["kick_known"]
    )
    np.testing.assert_array_equal(e["action"], d["action"][a:b])
    np.testing.assert_array_equal(e["state"][:-1, :16], d["q"][a:b])
    np.testing.assert_array_equal(e["state"][-1, :16], d["q_end"][b - 1])


def test_wm_the_twin_gives_the_whole_state(tmp_path, monkeypatch):
  """On the twin the recording also has the palm's linear velocity, height, contacts and
  the Flick's push (a known kick); its transitions are whole, or masked as the hand's."""
  import wmdata

  monkeypatch.setattr(wmdata, "OUT", str(tmp_path / "wm"))
  short = [("straight", 2.0, (0.035, 0.0, 0.0)), ("stop", 1.0, (0.0, 0.0, 0.0))]
  monkeypatch.setattr(wmdata, "programs", lambda p: {"short": ("a short one", short)})
  s = server.Session("twin", (1200, 0, 600), {"walker": _walker(tmp_path)})
  assert s.start()[0]
  _wait(lambda: s.state == "on", 60)
  assert s.ask("clip", "stand_up")[0]
  _wait(lambda: s.status()["where"] == "stand" and s.clip is None, 60)
  assert s.set_policy("walker", True)[0]
  assert s.wm.ask_record(True)["ok"]
  _wait(lambda: s.wm.rec is not None, 5)
  assert s.wm.start_program("short")["ok"]
  _wait(lambda: s.walking, 5)
  time.sleep(1.0)
  assert "push" in s.wm.mark("flick")["msg"]
  _wait(lambda: s.wm.program is None and not s.walking, 20)
  assert s.wm.ask_record(False)["ok"]
  _wait(lambda: s.wm.last_file is not None and os.path.exists(s.wm.last_file), 10)
  assert s.stop()[0]
  s.thread.join(60)
  d = np.load(s.wm.last_file)
  w = d["kind"][:, 0] == 1
  assert np.isfinite(d["lin_vel"][w]).all() and np.isfinite(d["contact"][w]).all()
  assert 0.02 < np.median(d["height"][w]) < 0.2  # the palm above the table, m
  assert d["contact"][w, 1:].sum(1).mean() >= 2  # standing on its tips
  kicked = np.flatnonzero(np.abs(d["kick"]).sum(1) > 0)
  assert len(kicked) == 1
  assert np.isclose(np.linalg.norm(d["kick"][kicked[0], :3]), wmdata.TWIN_FLICK_MS)
  whole = wmdata.transitions(s.wm.last_file, min_len=10)
  assert whole and all(e["state_mask"].all() and e["contact_known"] for e in whole)
  assert all(
    np.isfinite(e["state"]).all() and np.isfinite(e["contact"]).all() for e in whole
  )
  real = wmdata.transitions(s.wm.last_file, min_len=10, as_real=True)
  assert len(real) == len(whole) and all((~e["state_mask"][38:]).all() for e in real)
