"""Data for a world model, from the panel: every 50 Hz tick of a session with what the
policy saw and did, markers set from the page, command programs for coverage, and the
recording turned into transitions (state, action) with masks for what the hand can't
measure.

On the page, the card "World-model data": **Record**, then walk (the stick, the keys or a
program). Markers split the recording into segments:

  Flick       you just pushed the palm (direction unknown): the second before the
              press is cut out (the push is in it), the recovery after it kept.
  Moving it   on while you handle the hand (carry it back, untangle a cable), off when
              you let go: that time is dropped, and the program waits.
  Bad         the segment since the last split is dropped (anything that looked wrong).
  (the loop)  a guard's stop, a fall (tilt), the policy changing or going live end a
              segment by themselves.

One file a recording: ``outputs/real/wm/<date>_wm_<mode>_<policy>.npz`` (``WL_WM`` to
change); a journal (``.part``) is written as it goes, so a crash keeps what was recorded
(``wmdata.py --recover FILE.part``). The panel's own log (``outputs/real/logs``) is
untouched.

The world model's state is 42 numbers (the RWM tools' ``collect.py``): joint angles 16,
joint speeds 16, the palm's gravity 3, angular velocity 3, linear velocity 3, height 1.
The hand gives the first 38; linear velocity and height come only from the twin, and so
do the kicks and the contacts. ``transitions`` marks which is which.

Headless, a program on the twin (or the fake motors), stand up to lie down:

  uv run python real/panel/wmdata.py --twin --policy forward_medium_it3999 --program coverage
"""

# ruff: noqa: B905
import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.dirname(HERE)
sys.path.insert(0, REAL)
import wlc  # noqa: E402
from policy import VelocityPolicy  # noqa: E402

OUT = os.environ.get(
  "WL_WM", os.path.join(os.path.dirname(REAL), "outputs", "real", "wm")
)
HZ = wlc.HZ

# One row per 50 Hz tick while recording: (name, width). The policy's input frame (command
# to last_action) is exactly what VelocityPolicy saw this tick (``exact`` 1); on other ticks
# (a hold, a clip, a motion policy) it is the previous tick's read after it (``exact`` 0).
COLUMNS = (
  ("t", 1),  # s, the panel log's clock (its Recorder's t0)
  ("late_ms", 1),  # how late the tick started (Control.step)
  (
    "cmd_row",
    1,
  ),  # this tick's row in the panel log's ``cmd`` (the two logs join on it)
  (
    "kind",
    1,
  ),  # 0 no policy (hold, clip, ramp), 1 a velocity policy walking, 2 a motion policy
  ("live", 1),  # 1: the policy's targets were sent (0: shadow, or no policy)
  ("exact", 1),  # 1: command..last_action are the policy's own input frame
  ("source", 1),  # the command's: 0 none, 1 the operator (stick or keys), 2 a program
  ("program_step", 1),  # the program's step, -1 none
  ("handled", 1),  # 1 while "moving it by hand" is on
  ("policy_idx", 1),  # in meta["policies"], -1 none
  ("stick", 3),  # the session's command (forward m/s, left m/s, turn rad/s)
  ("command", 3),  # the command the policy saw (NaN off a velocity tick)
  ("clock", 2),  # its gait clock (sin, cos)
  ("gyro", 3),  # rad/s, palm axes
  ("gravity", 3),  # unit vector, palm axes
  ("q", 16),  # joint angles, rad, absolute, the repo's order
  ("dq", 16),  # joint speeds, rad/s
  ("last_action", 16),  # its "actions" input
  ("action", 16),  # its raw output (before scale, offset, clip), noise included
  ("noise", 16),  # the noise added to it (0 when off)
  ("policy_q", 16),  # its targets: default + scale * action, clipped
  ("sent", 16),  # the target sent, after the hand's limits (the stance in the shadow)
  ("q_end", 16),  # after the tick (the guard's read): joints
  ("dq_end", 16),
  ("cur_end", 16),  # mA
  ("setpoint_end", 16),  # the driver's setpoint (rate-limited target)
  ("gyro_end", 3),
  ("gravity_end", 3),
  ("temps", 16),  # C, the latest read (once a second, off the loop's thread)
  ("temps_age", 1),  # s since that read
  (
    "lin_vel",
    3,
  ),  # the twin only (NaN on the hand): palm's linear velocity, m/s, its axes
  ("height", 1),  # palm's height, m
  ("contact", 5),  # palm, then the index, middle, ring, thumb tips on the table
  ("pose", 3),  # x, y (m), heading (rad) on the table
  ("kick", 6),  # a kick applied during this tick (m/s world, rad/s): the twin's Flick
)
WIDTH = sum(w for _, w in COLUMNS)
SLICES = {}
_i = 0
for _n, _w in COLUMNS:
  SLICES[_n] = slice(_i, _i + _w)
  _i += _w

MARKS = ("flick", "handled", "bad")
# A Flick on the hand cuts the FLICK_WINDOW_S before the press: the push is in there, but
# the gyro can't say where (walking alone jumps up to 5 rad/s between two ticks on the
# real hand, 1.8 on the twin, where a 0.2 m/s push gives 0.4-1.1). The largest jump in it
# is kept in the marker, as a guess. The twin's own push is cut at its tick, FLICK_DROP rows.
FLICK_WINDOW_S = 1.0
FLICK_DROP = 3
HANDLED_PRE_S = 0.5  # dropped before "moving it" goes on (the hand reached it first)
TEMPS_EVERY_S = (
  1.0  # one sync read of 16 bytes; measured on the hand: no late motor tick
)
TWIN_FLICK_MS = 0.2  # the twin's Flick: this horizontal speed, a random direction
NOISE_LEVELS = (0.0, 0.05, 0.1, 0.2, 0.3)  # raw action units (x0.25 rad at the joints)
REAL_NOISE_MAX = 0.1  # the real hand, and only with --allow-noise
NOISE_CAP = 2.0  # each component clipped at this many sigmas


def md5(path):
  h = hashlib.md5()
  with open(path, "rb") as f:
    for b in iter(lambda: f.read(1 << 20), b""):
      h.update(b)
  return h.hexdigest()


def git_state():
  """The repo's commit and whether files differ from it."""
  repo = os.path.dirname(REAL)
  try:
    head = subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=2).stdout.strip()  # fmt: skip
    dirty = subprocess.run(["git", "-C", repo, "status", "--porcelain", "-uno"], capture_output=True, text=True, timeout=2).stdout.strip()  # fmt: skip
  except (OSError, subprocess.SubprocessError):
    return None, None
  return head or None, bool(dirty)


# ---------------------------------------------------------------------------- programs
def band(policy):
  """A velocity policy's forward speeds for the programs (low, middle, high, m/s) and its
  turn rates (held, full; rad/s), from its file's ``command_range``. A range reaching back
  or to 0 walks forward from a quarter of its fastest."""
  r = policy.command_range
  hi = float(r[0, 1])
  lo = float(r[0, 0]) if r[0, 0] > 0 else 0.25 * hi
  turn = float(min(abs(r[2, 0]), abs(r[2, 1])))
  return (lo, 0.5 * (lo + hi), hi), (round(2 / 3 * turn, 4), turn)


def programs(policy):
  """name -> (title, steps); a step is (label, seconds, command): a vector (forward m/s,
  left m/s, turn rad/s) for a policy with a range (smoothed as in training: a walk's speed
  ramps up from 0 over 1 s, a turn changes at most full range a second, a stop is at
  once), else a command's name (as its keys). Walks are one speed each, stops between."""
  if not isinstance(policy, VelocityPolicy):
    return {}
  if policy.command_range is None:
    names = list(policy.commands)
    steps = [("stand still", 3.0, "stand")]
    for n in names:
      steps += [(n.replace("_", " "), 6.0, n), ("stop", 3.0, "stand")]
    return {"keys": (f"each key in turn ({len(names)})", steps)}
  (lo, mid, hi), (ht, ft) = band(policy)

  def v(f, t=0.0):
    return (round(f, 4), 0.0, round(t, 4))

  stop = ("stop", 3.0, v(0))
  straight = [("stand still", 3.0, v(0))]
  for name, f in (("low", lo), ("middle", mid), ("high", hi)):
    straight += [(f"straight, {name} {f * 1e3:.0f} mm/s", 8.0, v(f)), stop]
  held = [("left held", 8.0, v(mid, ht)), stop, ("right held", 8.0, v(mid, -ht)), stop]
  sweep = [("straight", 3.0, v(mid))]
  for t in (ft, -ft, ft / 2, -ft / 2, 0.0):
    sweep.append((f"turning {np.degrees(t):+.1f} deg/s", 4.0, v(mid, t)))
  sweep.append(stop)
  stops = []
  for _ in range(4):
    stops += [("go", 2.0, v(mid)), ("stop", 2.0, v(0))]
  return {
    "coverage": ("all of it, about 100 s", straight + held + sweep + stops),
    "straight": ("low, middle, high, stops between", straight),
    "turns": ("left and right held, then turns while walking", held + sweep),
    "stops": ("go, stop, four times", stops),
  }


class Program:
  """A program playing: one step at a time, a tick at a time (``next``)."""

  def __init__(self, name, title, steps, policy, repeat=1):
    self.name, self.title, self.policy = name, title, policy
    self.steps = list(steps) * max(1, int(repeat))
    self.ticks = [max(1, int(round(s * HZ))) for _, s, _ in self.steps]
    self.k, self.tick = 0, 0  # step, tick inside it
    self.out = np.zeros(3)  # the smoothed command
    self.ramp_from = None  # a walk's speed ramping up: (start tick count, target)
    self.started = False
    r = policy.command_range
    self.turn_rate = None if r is None else (r[2, 1] - r[2, 0]) / 1.0 / HZ  # per tick

  @property
  def done(self):
    return self.k >= len(self.steps)

  @property
  def total_s(self):
    return sum(self.ticks) / HZ

  @property
  def left_s(self):
    return (sum(self.ticks[self.k :]) - self.tick) / HZ

  def label(self):
    return "done" if self.done else self.steps[self.k][0]

  def next(self):
    """The command for this tick (a vector, or a command's name), then one tick on."""
    label, _, cmd = self.steps[self.k]
    if isinstance(cmd, str):
      out = cmd
    else:
      out = self.smooth(np.asarray(cmd, float))
    self.tick += 1
    if self.tick >= self.ticks[self.k]:
      self.k, self.tick = self.k + 1, 0
    return out

  def smooth(self, want):
    """As the forward walkers trained: forward held for a walk, ramped up from 0 over
    1 s; turn rate-limited (full range in 1 s); a stop (forward 0) at once."""
    o = self.out
    if want[0] == 0 and want[2] == 0:
      self.out[:] = 0.0
      return self.out.copy()
    if o[0] == 0 or abs(want[0] - o[0]) > 1e-9:  # a walk starts, or its speed changes
      step = abs(want[0]) / HZ  # 0 to the speed in 1 s
      o[0] = (
        want[0]
        if abs(want[0] - o[0]) <= step
        else o[0] + np.sign(want[0] - o[0]) * step
      )
    rate = self.turn_rate if self.turn_rate else np.inf
    o[2] = o[2] + np.clip(want[2] - o[2], -rate, rate)
    o[1] = want[1]
    return o.copy()

  def pause(self):
    """The operator steers (or handles the hand): next time, the walk ramps up again."""
    self.out[:] = 0.0


# ---------------------------------------------------------------------------- the recorder
class Collector:
  """The panel's world-model recorder. ``Session`` calls ``tick`` (every 50 Hz tick, its
  own thread), ``on_event`` (its events), ``operator`` (each /api/walk), ``end_session``
  (torque off), ``api`` (the card's requests)."""

  def __init__(self, session, allow_noise=False):
    self.s = session
    self.allow_noise = allow_noise
    self.lock = threading.Lock()
    self.want = None  # "on"/"off": asked by the page, done in tick (the loop's thread)
    self.rec = None  # the recording: dict, or None
    self._pending = None  # a recording prepared by the page, started by the next tick
    self.program, self.program_msg = None, ""
    self.operator_until = 0.0
    self.handled = False
    self.sigma = 0.0
    self._noisy = None  # (policy, its net) while noise is on it
    self._noise_rng = np.random.default_rng()
    self._kick_pending = None  # the twin's Flick, applied at the next tick
    self._kick_rows = deque()  # a kick applied: written in the next row
    self.last_file = None
    self.cost = deque(maxlen=3000)  # s per tick (tick's own time), the last minute
    self._rng = np.random.default_rng()
    self._truth = None
    self._src, self._step = 0, -1  # who set the command the next tick uses
    self._cmd_rows = 0  # the panel log's command rows at our last tick
    self.error = None

  # ------------------------------------------------------------------ from the page
  def api(self, method, path, body):
    what = path.rsplit("/", 1)[-1]
    if method == "GET" and what == "state":
      return self.state()
    if method != "POST":
      return dict(ok=False, msg="no such request")
    if what == "record":
      return self.ask_record(bool(body.get("on")))
    if what == "mark":
      return self.mark(str(body.get("kind", "")))
    if what == "program":
      if body.get("stop"):
        return self.stop_program("stopped from the page")
      return self.start_program(str(body.get("name", "")), int(body.get("repeat") or 1))
    if what == "noise":
      return self.set_noise(float(body.get("sigma") or 0.0))
    return dict(ok=False, msg="no such request")

  def ask_record(self, on):
    """Record on: the file is prepared here (the page's thread: git, hashes, files), the
    loop starts writing rows at its next tick. Off: the loop stops at its next tick and
    a writer thread saves."""
    if not on:
      if self.rec is None and self._pending is None:
        return dict(ok=True, msg="already off")
      self.want = "off"
      return dict(ok=True, msg="saving")
    if self.s.state != "on":
      return dict(ok=False, msg="connect first")
    if self.rec is not None or self._pending is not None:
      return dict(ok=True, msg="already recording")
    try:
      self._pending = self._prepare()
    except Exception as e:  # noqa: BLE001
      return dict(ok=False, msg=f"not recording: {type(e).__name__}: {e}")
    self.want = "on"
    return dict(ok=True, msg="recording")

  def mark(self, kind):
    if kind not in MARKS:
      return dict(ok=False, msg=f"no marker {kind}")
    if kind == "handled":
      self.handled = not self.handled
      if self.program is not None:
        self.program.pause()
      self._marker("handled_on" if self.handled else "handled_off")
      return dict(
        ok=True, msg="moving it by hand: " + ("on" if self.handled else "off")
      )
    push = kind == "flick" and self.s.mode == "twin"
    if push:
      a = self._rng.uniform(0, 2 * np.pi)
      self._kick_pending = np.array([np.cos(a), np.sin(a), 0, 0, 0, 0]) * TWIN_FLICK_MS
    self._marker(kind)
    return dict(
      ok=True, msg=f"marked: {kind}" + (" (the twin gets a push)" if push else "")
    )

  def operator(self, body):
    """Every /api/walk: the operator's stick or keys take over from a program while held;
    "Stop walking" ends it."""
    if body.get("end"):
      if self.program is not None:
        self.stop_program("Stop walking")
      return
    stick = body.get("stick")
    held = bool(body.get("key")) or (
      stick is not None and max(abs(float(x)) for x in stick) > 0.05
    )
    if held:
      self.operator_until = time.monotonic() + 0.6
      if self.program is not None:
        self.program.pause()

  def start_program(self, name, repeat=1):
    s = self.s
    pol = s.policy
    if s.state != "on":
      return dict(ok=False, msg="connect first")
    if not isinstance(pol, VelocityPolicy):
      return dict(ok=False, msg="a program needs a velocity policy")
    progs = programs(pol)
    if name not in progs:
      return dict(ok=False, msg=f"{s.policy_name} has no program {name}")
    where = s.ctl.where if s.ctl is not None else s.where
    if where != pol.start:
      return dict(
        ok=False, msg=f"this policy walks from {pol.start}, the hand is {where}"
      )
    if s.queue:
      return dict(ok=False, msg="the queue first (or clear it)")
    title, steps = progs[name]
    self.program = Program(name, title, steps, pol, repeat)
    self.program_msg = ""
    s.event(
      f"program {name}: {len(self.program.steps)} steps, {self.program.total_s:.0f} s, {'LIVE' if s.live else 'shadow'}"
    )
    return dict(ok=True, msg=f"program {name} ({self.program.total_s:.0f} s)")

  def stop_program(self, why):
    p, self.program = self.program, None
    if p is None:
      return dict(ok=False, msg="no program running")
    self.program_msg = f"{p.name}: {why}"
    self.s.event(
      f"program {p.name}: done" if why == "done" else f"program {p.name} stopped: {why}"
    )
    if p.started and (self.s.walking or self.s.walk_pending) and why != "Stop walking":
      self.s.end_walk()
    return dict(ok=True, msg=f"program {p.name} stopped")

  def set_noise(self, sigma):
    if sigma not in NOISE_LEVELS:
      return dict(ok=False, msg=f"noise one of {NOISE_LEVELS}")
    if sigma > 0 and self.s.mode == "real":
      if not self.allow_noise:
        return dict(
          ok=False, msg="no noise on the real hand (start the panel with --allow-noise)"
        )
      if sigma > REAL_NOISE_MAX:
        return dict(ok=False, msg=f"at most {REAL_NOISE_MAX} on the real hand")
    self.sigma = sigma
    self.s.event(
      f"action noise: {'off' if sigma == 0 else f'sigma {sigma} (x{NOISE_CAP:g} capped)'}"
    )
    return dict(ok=True, msg="noise " + ("off" if sigma == 0 else str(sigma)))

  # ------------------------------------------------------------------ the loop's thread
  def tick(self, t):
    """After every tick (Session.tick): this tick's row, then the program's command for
    the next one. Never raises: a fault here stops the recording and the program, not
    the hand."""
    c0 = time.perf_counter()
    try:
      self._noise_on_policy()
      if self.want is not None:
        want, self.want = self.want, None
        pending, self._pending = self._pending, None
        if want == "on" and self.rec is None and pending is not None:
          self._activate(pending)
        elif pending is not None:
          self._discard(pending)
        if want == "off" and self.rec is not None:
          self._close(wait=False)
      if self.rec is not None:
        self._row(t, self._src, self._step)
      self._src, self._step = self._drive()
      self._apply_kick()
    except Exception as e:  # noqa: BLE001 - the loop goes on without us
      self._fault(e)
    finally:
      ctl = self.s.ctl
      self._cmd_rows = len(ctl.rec.c) if ctl is not None else 0
      self.cost.append(time.perf_counter() - c0)

  def _fault(self, e):
    self.error = f"{type(e).__name__}: {e}"
    self.program = None
    try:
      if self.rec is not None:
        self._close(wait=False)
    except Exception:  # noqa: BLE001
      self.rec = None
    self.s.event(f"wm: recorder stopped ({self.error}); the hand is not affected")

  def _drive(self):
    """A program's command for the next tick, written where the page's stick writes it.
    Returns (the command's source, the program's step)."""
    s, p = self.s, self.program
    held = s.walk_label() != "stand"
    src = 1 if held else 0
    if p is None:
      return src, -1
    now = time.monotonic()
    if s.state != "on" or s.policy is not p.policy:
      self.stop_program("the policy or the session changed")
      return src, -1
    if p.started and not (s.walking or s.walk_pending):
      self.stop_program("the walk ended")
      return src, -1
    if now < self.operator_until:
      return 1, p.k  # the operator steers: the program waits
    if self.handled:  # it stands still while you handle it
      s.walk_key, s.walk_vec, s.walk_seen = "joystick", np.zeros(3), now
      if p.policy.command_range is None:
        s.walk_key = None
      return 2, p.k
    if p.done:
      self.stop_program("done")
      return 0, -1
    step = p.k
    if p.tick == 0:  # a new step starts with the next tick: say it
      lab, sec, c = p.steps[p.k]
      what = (
        c
        if isinstance(c, str)
        else f"{c[0] * 1e3:.0f} mm/s, {np.degrees(c[2]):+.1f} deg/s"
      )
      s.event(f"program {p.name} {p.k + 1}/{len(p.steps)}: {lab} ({what}, {sec:g} s)")
    cmd = p.next()
    if isinstance(cmd, str):
      s.walk_key, s.walk_vec = (None if cmd == "stand" else cmd), None
    else:
      s.walk_key, s.walk_vec = "joystick", cmd
    s.walk_seen = now
    if not p.started:
      p.started = True
      ok, msg = s._walk_start(True, "program")
      if not ok:
        self.stop_program(msg)
        return 0, -1
    return 2, step

  def _noise_on_policy(self):
    """Noise on the raw action of the velocity policy now in use (its net, this
    object only): added before its targets are made, kept as its last action, as the
    simulator's noisy policies."""
    pol = self.s.policy if isinstance(self.s.policy, VelocityPolicy) else None
    on = self.sigma > 0 and pol is not None
    if self._noisy is not None and (not on or self._noisy[0] is not pol):
      old = self._noisy[0]
      if "net" in old.__dict__:
        del old.__dict__["net"]
      self._noisy = None
    if on and self._noisy is None:
      clean = type(pol).net

      def net(o, pol=pol, clean=clean):
        a = clean(pol, o)
        n = np.clip(
          self._noise_rng.normal(0.0, self.sigma, a.shape),
          -NOISE_CAP * self.sigma,
          NOISE_CAP * self.sigma,
        )
        pol._wm_noise = n
        return a + n

      pol.net = net
      self._noisy = (pol, net)

  def _apply_kick(self):
    """The twin's Flick: the palm's speed changed now, between two ticks."""
    k, self._kick_pending = self._kick_pending, None
    if k is None or self.s.sim is None:
      return
    d = self.s.sim.d
    d.qvel[0:3] += k[:3]
    self._kick_rows.append(k)

  def _truth_now(self):
    """The twin's palm after the tick: linear velocity (its axes), height, contacts
    (palm, then the tips), pose. NaN without the twin."""
    sim = self.s.sim
    if sim is None:
      return None
    m, d = sim.m, sim.d
    if self._truth is None:
      from walking_leap import robot

      self._truth = (sim.palm, [m.body(b).id for b in robot.FINGERTIP_BODIES])
    palm, tips = self._truth
    R = d.xmat[palm].reshape(3, 3)
    v = R.T @ d.qvel[0:3]
    c = np.zeros(5)
    for i in range(d.ncon):
      g1, g2 = d.contact[i].geom1, d.contact[i].geom2
      if sim.floor not in (g1, g2):
        continue
      b = m.geom_bodyid[g2 if g1 == sim.floor else g1]
      if b == palm:
        c[0] = 1
      elif b in tips:
        c[1 + tips.index(b)] = 1
    return v, float(d.xpos[palm][2]), c, np.array(sim.pose())

  def _row(self, t, src, step, final=False):
    s, ctl, r = self.s, self.s.ctl, self.rec
    row = np.full(WIDTH, np.nan)

    def put(name, x):
      row[SLICES[name]] = x

    pol = ctl.policy if ctl is not None else None
    pq = t.get("policy_q")
    velocity = (
      isinstance(pol, VelocityPolicy) and (s.walking or final) and pq is not None
    )
    kind = 1 if velocity else (2 if pq is not None else 0)
    put("t", time.monotonic() - ctl.rec.t0)
    put("late_ms", t.get("late", np.nan))
    put("cmd_row", len(ctl.rec.c) - 1)
    put("kind", kind)
    put("live", float(bool(s.live) and kind > 0))
    put("source", src)
    put("program_step", step)
    put("handled", float(self.handled))
    put("policy_idx", self._policy_idx(s.policy))
    put("stick", s.walk_vector() if s.walking else np.zeros(3))
    sh, q, dq, cur, qc = ctl.hand.read()
    if velocity and pol.past is not None:
      frame = [f[-1] for f in pol.past]
      if pol.clock_period is None:
        frame.insert(1, np.full(2, np.nan))
      cmd, clock, gyro, grav, qrel, dq0, last = frame
      put("command", cmd)
      put("clock", clock)
      put("gyro", gyro)
      put("gravity", grav)
      put("q", qrel + pol.default)
      put("dq", dq0)
      put("last_action", last)
      put("action", pol.last)
      put(
        "noise",
        getattr(pol, "_wm_noise", np.zeros(16)) if self._noisy else np.zeros(16),
      )
      put("exact", 1)
    else:
      if r["prev_end"] is not None:
        (
          row[SLICES["gyro"]],
          row[SLICES["gravity"]],
          row[SLICES["q"]],
          row[SLICES["dq"]],
        ) = r["prev_end"]
      if pq is not None and hasattr(pol, "last"):
        put("action", pol.last)
      put("exact", 0)
    if pq is not None:
      put("policy_q", pq)
    put("sent", t["sent"])
    put("q_end", q)
    put("dq_end", dq)
    put("cur_end", cur)
    put("setpoint_end", qc)
    try:
      gyro_end = np.asarray(ctl.imu.gyro_mean(0.01), float)
    except Exception:  # noqa: BLE001 - an IMU hiccup: the guard will say so
      gyro_end = np.full(3, np.nan)
    put("gyro_end", gyro_end)
    put("gravity_end", t["g"])
    r["prev_end"] = (gyro_end, np.asarray(t["g"], float), q, dq)
    tv, tt = r["temps"]
    put("temps", tv)
    put("temps_age", time.monotonic() - tt if np.isfinite(tt) else np.nan)
    truth = self._truth_now()
    if truth is not None:
      v, h, c, pose = truth
      put("lin_vel", v)
      put("height", h)
      put("contact", c)
      put("pose", pose)
      put("kick", self._kick_rows.popleft() if self._kick_rows else np.zeros(6))
    r["f"].write(row.tobytes())
    r["n"] += 1
    r["gyro"].append(gyro_end)
    r["kinds"][kind] = r["kinds"].get(kind, 0) + 1
    if kind and s.live:
      r["live_rows"] += 1
    r["last"] = (kind, float(bool(s.live)), s.policy_name)

  def _policy_idx(self, pol):
    """The policy in use, from the loaded object (the page sets the name a moment before
    the object): its index in the meta's list, added the first time."""
    name = getattr(pol, "name", None)
    if name is None:
      return -1
    pols = self.rec["policies"]
    for i, p in enumerate(pols):
      if p["name"] == name:
        return i
    path = self.s.policies.get(name)
    info = dict(name=name, file=None if path is None else os.path.basename(path))
    if path is not None and os.path.exists(path):
      # hashed off the loop's thread (in the meta by the time it is saved)
      threading.Thread(target=lambda: info.update(md5=md5(path)), daemon=True).start()
      if isinstance(pol, VelocityPolicy):
        info.update(
          kind="velocity", history=pol.history, scale=pol.scale, default=pol.default.tolist(),
          clock_period=pol.clock_period, start=pol.start,
          command_range=None if pol.command_range is None else pol.command_range.tolist(),
          commands={k: v.tolist() for k, v in pol.commands.items()},
        )  # fmt: skip
      else:
        info["kind"] = "motion"
    pols.append(info)
    self._marker("policy", note=name)
    return len(pols) - 1

  def on_event(self, text):
    """The loop's own markers: a stop, a fall (tilt), the walk ending. An ABORT or a
    stop is raised inside the tick, before its row: that last row is written here."""
    if self.rec is None:
      return
    try:
      if text.startswith(("ABORT", "stopping:")):
        ctl = self.s.ctl
        # the tick that stopped sent its target, then its guard raised before our tick:
        # its row, from the panel log's last command row and the read now
        if (
          threading.current_thread() is self.s.thread
          and ctl is not None
          and len(ctl.rec.c) > self._cmd_rows
        ):
          c = np.asarray(ctl.rec.c[-1], float)
          pq = c[38:54] if np.isfinite(c[38:54]).all() else None
          g = np.array(ctl.imu.latest.gravity)
          self._row(
            dict(sent=c[3:19], g=g, late=c[54], policy_q=pq),
            self._src,
            self._step,
            final=True,
          )
          self._cmd_rows = len(ctl.rec.c)
        fall = "tilt" in text and text.startswith("ABORT")
        self._marker("fall" if fall else "stop", note=text)
      elif text.startswith(
        ("steer: LIVE", "steer: in the shadow", "steer: done", "policy:")
      ):
        self._marker("walk", note=text)
    except Exception as e:  # noqa: BLE001 - never in the way of a stop
      self.error = f"{type(e).__name__}: {e}"

  def _marker(self, kind, note=""):
    r = self.rec
    if r is None:
      return
    m = dict(
      kind=kind,
      tick=r["n"],
      t=time.monotonic() - self.s.ctl.rec.t0 if self.s.ctl else None,
      note=note,
    )
    if kind == "flick":
      m.update(self._find_push())
    if kind == "handled_on":
      m["drop_from"] = max(0, r["n"] - int(HANDLED_PRE_S * HZ))
    with self.lock:
      r["markers"].append(m)
    r["dirty"].set()  # the writer puts it on disk (a crash keeps the markers too)
    if kind in ("flick", "bad", "handled_on", "handled_off", "fall", "stop"):
      self.s.event(
        f"wm: {kind.replace('_', ' ')}"
        + (
          (
            f" (the twin's push, tick {m['push_tick']})"
            if m.get("known")
            else f" (the last {FLICK_WINDOW_S:g} s cut)"
          )
          if kind == "flick"
          else ""
        )
      )

  def _find_push(self):
    """A Flick press: on the twin, the tick its push is applied (known); on the hand, a
    guess only (the largest jump of the gyro between two ticks in the window before the
    press; the whole window is cut)."""
    r = self.rec
    if self._kick_pending is not None:
      return dict(push_tick=r["n"] + 1, known=self._kick_pending.tolist())
    g = np.array(r["gyro"])[-int(FLICK_WINDOW_S * HZ) :]
    if len(g) < 3:
      return dict(push_tick=None)
    jump = np.linalg.norm(np.diff(g, axis=0), axis=1)
    i = int(np.nanargmax(jump)) if np.isfinite(jump).any() else 0
    return dict(push_tick=None, guess_tick=r["n"] - len(g) + i + 1, jump=float(np.nan_to_num(jump[i])))  # fmt: skip

  def _temps_loop(self, r):
    while not r["stop"].is_set():
      ctl = self.s.ctl
      if ctl is not None:
        try:
          r["temps"] = (np.asarray(ctl.hand.temps(), float), time.monotonic())
        except Exception:  # noqa: BLE001 - next time
          pass
      r["stop"].wait(TEMPS_EVERY_S)

  # ------------------------------------------------------------------ files
  # Nothing here runs git or touches the disk on the loop's thread: the page's request
  # prepares the recording, the loop only appends rows to a buffered file, and a writer
  # thread keeps the markers on disk and saves the recording at the end.
  def _prepare(self):
    """The recording's journal and meta (by the page's request, not the loop)."""
    s, ctl = self.s, self.s.ctl
    os.makedirs(OUT, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    name = f"{stamp}_wm_{s.mode}_{s.policy_name or 'scripts'}"
    path = os.path.join(OUT, name + ".npz")
    commit, dirty = git_state()
    try:
      import tm171

      axes = dict(reader=getattr(ctl.imu, "axes", "palm"), palm_from_imu=[list(tm171.to_palm(e)) for e in np.eye(3)])  # fmt: skip
    except Exception:  # noqa: BLE001
      axes = None
    meta = dict(
      when=time.strftime("%Y-%m-%d %H:%M:%S"), mode=s.mode, columns=COLUMNS, hz=HZ,
      joint_names=wlc.JOINT_NAMES, gains=list(s.gains), current_limit_ma=wlc.CURRENT_LIMIT_MA,
      guards=dict(max_tilt_deg=wlc.MAX_TILT, sat_ma=wlc.SAT_MA, sat_s=wlc.SAT_S),
      rig=os.path.basename(wlc.RIG), rig_md5=md5(wlc.RIG) if os.path.exists(wlc.RIG) else None,
      imu_axes=axes, imu_mount=os.environ.get("WL_IMU_MOUNT", "not recorded (WL_IMU_MOUNT)"),
      commit=commit, dirty=dirty, panel_log_t0="the panel log's t (same clock)",
      twin=None if s.sim is None else dict(
        kp=float(s.sim.kp.max()), cap_nm=float(s.sim.cap), flick_ms=TWIN_FLICK_MS,
        mu=float(s.sim.m.geom_friction[s.sim.m.geom("if_tip").id, 0]),
      ),
      noise_levels=NOISE_LEVELS, flick=dict(window_s=FLICK_WINDOW_S, twin_drop=FLICK_DROP),
      handled_pre_s=HANDLED_PRE_S, temps_every_s=TEMPS_EVERY_S,
    )  # fmt: skip
    part = path + ".part"
    with open(part + ".meta.json", "w") as f:
      json.dump(meta, f)
    r = dict(
      name=name, path=path, part=part, f=open(part, "wb", buffering=1 << 16), n=0,
      meta=meta, markers=[], policies=[], prev_end=None, gyro=deque(maxlen=int(3 * HZ)),
      temps=(np.full(16, np.nan), np.nan), stop=threading.Event(), kinds={}, live_rows=0,
      t0=None, last=None, dirty=threading.Event(), closing=None, saved=threading.Event(),
    )  # fmt: skip
    return r

  def _activate(self, r):
    """The loop's thread: from this tick on, rows."""
    r["t0"] = time.monotonic()
    self.rec, self.error = r, None
    self._marker("record_on")
    threading.Thread(target=self._temps_loop, args=(r,), daemon=True).start()
    threading.Thread(target=self._writer, args=(r,), daemon=True).start()
    self.s.event(f"wm: recording {r['name']}")

  def _discard(self, r):
    """A prepared recording that never started."""
    r["f"].close()
    for f in (r["part"], r["part"] + ".meta.json"):
      if os.path.exists(f):
        os.remove(f)

  def _writer(self, r):
    """Keeps the markers on disk while recording; then saves the recording."""
    while True:
      r["dirty"].wait(1.0)
      r["dirty"].clear()
      closing = r["closing"] is not None
      with self.lock:
        meta = dict(r["meta"], markers=list(r["markers"]), policies=list(r["policies"]))
      if closing:
        meta.update(rows=r["n"], recorder_tick_ms=self.cost_ms(), seconds=r["closing"] - r["t0"])  # fmt: skip
      with open(r["part"] + ".meta.json", "w") as f:
        json.dump(meta, f)
      if closing:
        break
      try:
        r["f"].flush()
      except ValueError:  # closed under us
        pass
    try:
      r["f"].close()
      p = finish(r["part"])
      self.last_file = p
      self.s.event(f"wm: saved {os.path.basename(p)} ({r['n']} ticks)")
    except Exception as e:  # noqa: BLE001
      self.s.event(
        f"wm: not saved ({type(e).__name__}: {e}); the journal stays: {r['part']}"
      )
    finally:
      r["saved"].set()

  def _close(self, wait):
    """No more rows (the loop's thread, or the session's at its end); the writer saves."""
    r, self.rec = self.rec, None
    if r is None:
      return
    r["stop"].set()
    with self.lock:
      r["markers"].append(dict(kind="record_off", tick=r["n"], t=None, note=""))
    r["closing"] = time.monotonic()
    r["dirty"].set()
    if wait:
      r["saved"].wait(120)

  def end_session(self):
    """Torque off: the program ends, the recording is saved (now: the session is over)."""
    self.program = None
    self.handled = False
    self.operator_until = 0.0
    if self._noisy is not None:
      old = self._noisy[0]
      old.__dict__.pop("net", None)
      self._noisy = None
    self.want = None
    pending, self._pending = self._pending, None
    if pending is not None:
      self._discard(pending)
    self._close(wait=True)

  def cost_ms(self):
    c = np.array(self.cost) * 1e3
    if not len(c):
      return None
    return dict(
      mean=round(float(c.mean()), 3),
      p99=round(float(np.percentile(c, 99)), 3),
      max=round(float(c.max()), 3),
    )

  # ------------------------------------------------------------------ what the card reads
  def state(self):
    s, r, p = self.s, self.rec, self.program
    pol = s.policy
    progs = programs(pol)
    out = dict(
      ok=True, mode=s.mode, session=s.state, walking=s.walking,
      velocity=isinstance(pol, VelocityPolicy), live=s.live, policy=s.policy_name,
      recording=r is not None or self.want == "on", handled=self.handled,
      programs=[dict(name=k, title=v[0], seconds=round(sum(x[1] for x in v[1]))) for k, v in progs.items()],
      program=None if p is None else dict(name=p.name, step=p.k + 1, steps=len(p.steps), label=p.label(), left_s=round(p.left_s, 1), total_s=round(p.total_s), waiting=time.monotonic() < self.operator_until),
      program_msg=self.program_msg, noise=self.sigma, noise_levels=NOISE_LEVELS,
      noise_allowed=s.mode != "real" or self.allow_noise, real_noise_max=REAL_NOISE_MAX,
      last_file=None if self.last_file is None else os.path.basename(self.last_file),
      cost_ms=self.cost_ms(), error=self.error,
    )  # fmt: skip
    if r is not None:
      with self.lock:
        marks = list(r["markers"])
      segs = 1 + sum(1 for m in marks if m["kind"] not in ("record_on", "walk"))
      out.update(
        file=os.path.basename(r["path"]), rows=r["n"], seconds=round(r["n"] / HZ, 1),
        policy_rows=r["kinds"].get(1, 0), live_rows=r["live_rows"], segments=segs,
        markers={k: sum(1 for m in marks if m["kind"] == k) for k in ("flick", "handled_on", "bad", "fall", "stop")},
        temps_max=None if not np.isfinite(r["temps"][0]).any() else round(float(np.nanmax(r["temps"][0]))),
      )  # fmt: skip
    return out


# ---------------------------------------------------------------------------- the file
def finish(part):
  """A journal (``.part`` and its ``.meta.json``) -> the recording's npz: one array per
  column (``t`` in float64, the rest float32), ``segment`` per row, ``meta`` (json)."""
  meta = json.load(open(part + ".meta.json"))
  raw = np.fromfile(part, dtype=np.float64)
  n = raw.size // WIDTH
  rows = raw[: n * WIDTH].reshape(n, WIDTH)
  arrays = {}
  for name, _ in COLUMNS:
    x = rows[:, SLICES[name]]
    arrays[name] = x.astype(np.float64 if name == "t" else np.float32)
  seg, keep, cause, bad = segments(rows, meta.get("markers", []))
  meta.update(
    rows=n,
    segments=int(seg.max()) + 1 if n else 0,
    bad_segments=sorted(bad),
    segment_cause=cause,
  )
  path = part[: -len(".part")]
  names = list(dict.fromkeys(p["name"] for p in meta.get("policies", [])))
  if names:  # named after the policies it holds (Record may come before the pick)
    stamp = os.path.basename(path)[:15]
    tail = names[0] + (f"_and_{len(names) - 1}_more" if len(names) > 1 else "")
    path = os.path.join(os.path.dirname(path), f"{stamp}_wm_{meta['mode']}_{tail}.npz")
  np.savez_compressed(path, segment=seg, keep=keep, meta=json.dumps(meta), **arrays)
  os.remove(part)
  os.remove(part + ".meta.json")
  return path


def segments(rows, markers):
  """Each row's segment (int, -1 dropped) and whether it is kept. Splits: every marker
  (a Flick cuts the FLICK_WINDOW_S before its press, the twin's FLICK_DROP rows at its push; "moving it" drops from HANDLED_PRE_S before it
  went on until it went off; "bad" drops the segment it ends), and every change of what
  drove the hand (kind, live, policy). Returns (segment, keep, cause of each segment,
  bad segment ids)."""
  n = len(rows)
  keep = np.ones(n, bool)
  split = np.zeros(n + 1, bool)
  why = {}
  kind = rows[:, SLICES["kind"]][:, 0] if n else np.zeros(0)
  live = rows[:, SLICES["live"]][:, 0] if n else np.zeros(0)
  pidx = rows[:, SLICES["policy_idx"]][:, 0] if n else np.zeros(0)
  change = np.r_[True, (kind[1:] != kind[:-1]) | (live[1:] != live[:-1]) | (pidx[1:] != pidx[:-1])] if n else np.zeros(0, bool)  # fmt: skip
  for i in np.flatnonzero(change):
    split[i] = True
    why.setdefault(int(i), "drive")
  bad_ticks, on = [], None
  for m in markers:
    k, i = m["kind"], int(m["tick"])
    if k == "flick":
      p = m.get("push_tick")
      if p is None:  # the hand: the window before the press, and the press's tick
        a, b = max(0, i - int(FLICK_WINDOW_S * HZ)), min(n, i + 1)
      else:  # the twin: its push's tick
        a, b = max(0, int(p) - 1), min(n, int(p) - 1 + FLICK_DROP)
      keep[a:b] = False
      split[a] = split[min(b, n)] = True
      why[min(b, n)] = "flick"
    elif k == "handled_on":
      on = int(m.get("drop_from", i))
    elif k == "handled_off" and on is not None:
      keep[on:i] = False
      split[on] = split[min(i, n)] = True
      why[min(i, n)] = "handled"
      on = None
    elif k == "bad":
      bad_ticks.append(i)
      split[min(i, n)] = True
      why[min(i, n)] = "bad"
    elif k in ("fall", "stop", "record_off"):
      split[min(i, n)] = True
      why.setdefault(min(i, n), k)
    elif k in ("walk", "policy"):
      split[min(i, n)] = True
      why.setdefault(min(i, n), "walk")
  if on is not None:
    keep[on:] = False
  # a split also wherever a dropped run starts or ends
  edge = np.flatnonzero(np.diff(np.r_[False, keep, False].astype(int)))
  split[edge[edge <= n]] = True
  starts = split[:n].copy()
  if n:
    starts[0] = True
  sid_of = np.cumsum(starts) - 1  # vectorized: no loop over the rows
  seg = np.where(keep, sid_of, -1).astype(np.int32)
  bad = set()
  cause = {int(sid_of[i]): why.get(int(i), "start" if i == 0 else "cut") for i in np.flatnonzero(starts)}  # fmt: skip
  # "bad": the segment ending at the press
  for i in bad_ticks:
    before = seg[: min(i, n)][keep[: min(i, n)]]
    if len(before):
      bad.add(int(before[-1]))
  # The end of a segment: why it ended (the next one's cause, a fall or a stop at the end)
  for m in markers:
    if m["kind"] in ("fall", "stop"):
      before = seg[: min(int(m["tick"]), n)]
      before = before[before >= 0]
      if len(before):
        cause[f"end_{int(before[-1])}"] = m["kind"]
  # renumber kept segments 0..K-1
  used = np.unique(seg[seg >= 0])
  remap = {int(o): i for i, o in enumerate(used)}
  seg = np.where(seg >= 0, np.searchsorted(used, seg), -1).astype(np.int32)
  cause2 = {}
  for k, v in cause.items():
    if isinstance(k, str):
      o = int(k.split("_")[1])
      if o in remap:
        cause2[f"end_{remap[o]}"] = v
    elif k in remap:
      cause2[str(remap[k])] = v
  return seg, keep, cause2, sorted(remap[b] for b in bad if b in remap)


# ---------------------------------------------------------------------------- transitions
STATE = (
  ("q", 16),
  ("dq", 16),
  ("gravity", 3),
  ("gyro", 3),
  ("lin_vel", 3),
  ("height", 1),
)
MEASURED_ON_THE_HAND = np.r_[
  np.ones(38, bool), np.zeros(4, bool)
]  # no linear velocity, no height


def transitions(path, kinds=(1,), live_only=True, min_len=40, as_real=False):
  """A recording -> episodes of the world model's transitions, one per kept segment of
  ``kinds`` (1: a velocity policy walking), ``min_len`` transitions or more.

  Each episode: ``state`` [L+1, 42] (the policy's own frames, then the read after the last
  tick), ``action`` [L, 16] (its raw output), ``kick`` [L, 6], ``contact`` [L+1, 5],
  ``command`` [L, 3], ``clock`` [L, 2], ``terminated`` (a fall ended it), and the masks:
  ``state_mask`` [42] (False where nothing measured it: on the hand linear velocity and
  height), ``contact_known``, ``kick_known`` (on the hand neither: kicks are cut out at
  the Flicks, unmarked bumps are not known). Unknown values are NaN (kicks: 0).
  ``as_real``: a twin recording masked as the hand would be (to measure what the masks
  cost)."""
  d = np.load(path, allow_pickle=False)
  meta = json.loads(str(d["meta"]))
  twin = meta["mode"] == "twin" and not as_real
  seg, keep = d["segment"], d["keep"]
  kind, live, exact = d["kind"][:, 0], d["live"][:, 0], d["exact"][:, 0]
  ok = keep & np.isin(kind, kinds) & ((live > 0) | (not live_only))
  out = []
  for sid in np.unique(seg[ok]):
    idx = np.flatnonzero(ok & (seg == sid))
    if len(idx) < 2:
      continue
    # contiguous rows only (a segment is contiguous by construction; be sure)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1)
    for run in runs:
      if twin and run[0] == 0:
        run = run[1:]  # the twin's truth for a row is read after the one before it
      L = len(run)
      if L < min_len:
        continue
      s = np.concatenate([d[name][run] for name, _ in STATE[:4]], axis=1)
      last = np.concatenate([d["q_end"][run[-1]], d["dq_end"][run[-1]], d["gravity_end"][run[-1]], d["gyro_end"][run[-1]]])  # fmt: skip
      s = np.vstack([s, last])
      extra = np.full((L + 1, 4), np.nan, np.float32)
      contact = np.full((L + 1, 5), np.nan, np.float32)
      kick = np.zeros((L, 6), np.float32)
      if twin:
        # the twin's truth is read after each tick: row k-1's is the state at tick k
        prev = np.r_[run[0] - 1, run]
        good = prev >= 0
        lv = np.full((L + 1, 3), np.nan, np.float32)
        h = np.full((L + 1, 1), np.nan, np.float32)
        lv[good], h[good] = d["lin_vel"][prev[good]], d["height"][prev[good]]
        contact[good] = d["contact"][prev[good]]
        extra = np.concatenate([lv, h], axis=1)
        kick = d["kick"][run].astype(np.float32)
      s = np.concatenate([s, extra], axis=1).astype(np.float32)
      mask = np.ones(42, bool) if twin else MEASURED_ON_THE_HAND.copy()
      if twin and not np.isfinite(s[:, 38:]).all():
        mask[38:] = False
      end = meta.get("segment_cause", {}).get(f"end_{int(sid)}")
      out.append(dict(
        state=s, action=d["action"][run].astype(np.float32), kick=kick, contact=contact,
        command=d["command"][run], clock=d["clock"][run], exact=exact[run],
        terminated=end == "fall", segment=int(sid), rows=(int(run[0]), int(run[-1]) + 1),
        live=bool(live[run].all()), state_mask=mask, contact_known=bool(twin),
        kick_known=bool(twin), source=meta["mode"] if not as_real else "twin_as_real",
        policy=meta["policies"][int(d["policy_idx"][run[0], 0])]["name"] if d["policy_idx"][run[0], 0] >= 0 else None,
      ))  # fmt: skip
  return out


# ---------------------------------------------------------------------------- headless
def main() -> int:
  ap = argparse.ArgumentParser(
    description="A program on the twin or the fake motors, recorded for the world model."
  )
  mode = ap.add_mutually_exclusive_group(required=False)
  mode.add_argument("--twin", action="store_true")
  mode.add_argument("--fake", action="store_true")
  ap.add_argument("--policy")
  ap.add_argument("--program", default="coverage")
  ap.add_argument("--repeat", type=int, default=1)
  ap.add_argument("--noise", type=float, default=0.0)
  ap.add_argument("--flicks", type=float, default=0.0, help="the twin: a Flick every this many s while walking (0 none)")  # fmt: skip
  ap.add_argument(
    "--shadow", action="store_true", help="the policy in the shadow (default live)"
  )
  ap.add_argument(
    "--no-record",
    action="store_true",
    help="play the program without recording (to time the loop)",
  )
  ap.add_argument("--kp", type=float, default=1.6, help="the twin's servo stiffness, N*m/rad (the panel's: 1.6)")  # fmt: skip
  ap.add_argument("--cap-ma", type=float, default=350.0, help="the twin's current cap, mA (the panel's: 350)")  # fmt: skip
  ap.add_argument("--recover", help="a journal (.part) left by a crash: write its npz")
  a = ap.parse_args()
  if a.recover:
    print(finish(a.recover))
    return 0
  if not (a.twin or a.fake):
    raise SystemExit(
      "--twin or --fake (the real hand goes through the page, with Mathias there)"
    )
  sys.path.insert(0, HERE)
  import server

  if a.twin and (a.kp, a.cap_ma) != (1.6, 350.0):
    import twin

    plain = twin.devices
    twin.devices = lambda: plain(
      kp=a.kp, cap=a.cap_ma * 0.000517
    )  # datasheet: N*m a mA

  pols = server.find_policies()
  name = a.policy
  if name not in pols and name and os.path.exists(name):
    pols[os.path.basename(name)[:-4]] = name
    name = os.path.basename(name)[:-4]
  if name not in pols:
    raise SystemExit(f"no policy {a.policy} in {wlc.POLICIES}")
  s = server.Session("twin" if a.twin else "fake", (1200, 0, 600), pols)

  def wait(cond, timeout, what):
    t0 = time.monotonic()
    while not cond():
      if time.monotonic() - t0 > timeout or s.state == "off" and what != "off":
        raise SystemExit(
          f"timed out waiting for {what} (state {s.state}); events: {[e[2] for e in s.events][-5:]}"
        )
      time.sleep(0.05)

  s.start()
  wait(lambda: s.state == "on", 60, "on")
  if not a.no_record:
    s.wm.ask_record(True)
  pol = server.load_policy(pols[name])
  if pol.start == "stand":
    s.ask("clip", "stand_up")
    wait(lambda: s.status()["where"] == "stand" and s.clip is None, 60, "the stand")
  ok, msg = s.set_policy(name, not a.shadow)
  print(msg)
  if a.noise:
    print(s.wm.set_noise(a.noise)["msg"])
  print(s.wm.start_program(a.program, a.repeat)["msg"])
  next_flick = time.monotonic() + (a.flicks or 1e9)
  t0 = time.monotonic()
  while s.wm.program is not None or s.walk_pending:
    time.sleep(0.05)
    if s.state != "on":
      break
    if a.flicks and not a.no_record and s.walking and time.monotonic() > next_flick:
      s.wm.mark("flick")
      next_flick = time.monotonic() + a.flicks
    if time.monotonic() - t0 > 3600:
      break
  wait(lambda: not s.walking or s.state != "on", 20, "the walk's end")
  if s.state == "on":
    s.set_policy(None, False)
    s.wm.ask_record(False)
    time.sleep(0.3)
    s.ask("end")  # lies down if standing, then torque off
  s.thread.join(90)
  for e in s.events:
    print(time.strftime("%H:%M:%S", time.localtime(e[1])), e[2])
  print("saved:", s.wm.last_file)
  return 0


if __name__ == "__main__":
  sys.exit(main())
