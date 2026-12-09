"""Watch a gait clip library key by key: all keys side by side in one MuJoCo window.

  uv run python scripts/watch_clips.py                 # gait_smooth2, the six keys
  uv run python scripts/watch_clips.py --clip gait_smooth --keys forward turn_left

A library (e.g. gait_smooth2, the clip both keyboard policies trained on) is a shuffled
sequence of gait cycles, each labelled with the command it walks. For each key this
collects that key's cycles in library order and chains them: each cycle is moved and
turned so that it starts where the previous one ended, so the hand keeps walking. The
playback is kinematic (the recorded palm pose and joints, frame by frame, at 50 Hz real
time), i.e. exactly the reference the policies imitated.

One window holds one hand per key on a grid (one GL context: several native viewers at
once stalled on this desktop). The window renders on the NVIDIA GPU through PRIME render
offload (this laptop's display runs on the Intel iGPU); ``--igpu`` keeps the Intel one.
Space pauses, Backspace restarts every hand.
"""

from __future__ import annotations

import faulthandler
import os
import signal
import sys

faulthandler.register(signal.SIGUSR1, all_threads=True)  # kill -USR1 <pid>: dump stacks

# Must be set before libGL loads (before mujoco.viewer / glfw).
if "--igpu" not in sys.argv:
  os.environ.setdefault("__NV_PRIME_RENDER_OFFLOAD", "1")
  os.environ.setdefault("__GLX_VENDOR_LIBRARY_NAME", "nvidia")

import argparse  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402
from mjlab.entity import Entity  # noqa: E402

from walking_leap import clips, robot  # noqa: E402

KEYS = ("forward", "back", "left", "right", "turn_left", "turn_right")
LABEL = {
  "forward": "W forward",
  "back": "S back",
  "left": "A left",
  "right": "D right",
  "turn_left": "Q turn left",
  "turn_right": "E turn right",
}
SPACING = 0.6  # m between hands on the grid
# (column, row) of each key: forward on the right of the top row so it walks off into
# free floor; back below it, walking towards the middle.
PLACE = {
  "turn_left": (0, 0),
  "turn_right": (1, 0),
  "forward": (2, 0),
  "left": (0, 1),
  "right": (1, 1),
  "back": (2, 1),
}


def key_of(command: np.ndarray) -> str | None:
  fwd, left, turn = command
  if turn > 1e-6:
    return "turn_left"
  if turn < -1e-6:
    return "turn_right"
  if fwd > 1e-6:
    return "forward"
  if fwd < -1e-6:
    return "back"
  if left > 1e-6:
    return "left"
  if left < -1e-6:
    return "right"
  return None


def yaw_of(q: np.ndarray) -> float:
  w, x, y, z = q
  return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rotz(q: np.ndarray, angle: float) -> np.ndarray:
  """Quaternion (w, x, y, z) rotated by ``angle`` about the world z axis."""
  c, s = math.cos(angle / 2), math.sin(angle / 2)
  w, x, y, z = q
  return np.array([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w])


def load(source: str) -> np.lib.npyio.NpzFile:
  """A clip by name (``assets/clips/<name>.npz``) or by path to an .npz."""
  path = Path(source) if source.endswith(".npz") else clips.CLIPS_DIR / f"{source}.npz"
  return np.load(path)


def main_key(source: str) -> str:
  """The key most of a file's moving frames are labelled with."""
  labels = [k for k in (key_of(c) for c in load(source)["command"]) if k is not None]
  return max(set(labels), key=labels.count)


def chained(source: str, key: str) -> dict:
  """``key``'s cycles in ``source`` chained end to start: qpos rows (palm xyz, quat,
  16 joints), the planner's mean command label, the number of cycles, and the
  velocity the clip actually achieves (forward, left mm/s; turn deg/s), per cycle in
  the heading at the cycle's first frame."""
  d = load(source)
  cmd, joints = d["command"], d["joint_pos"]
  pos, quat = d["body_pos_w"][:, 0].astype(float), d["body_quat_w"][:, 0].astype(float)
  labels = [key_of(c) for c in cmd]
  segments, start = [], 0
  for i in range(1, len(cmd) + 1):
    if (
      i == len(cmd) or labels[i] != labels[start] or not np.allclose(cmd[i], cmd[start])
    ):
      if labels[start] == key:
        segments.append((start, i))
      start = i
  rows, xy, heading = [], np.zeros(2), 0.0
  moved = np.zeros(3)
  for a, b in segments:
    ya = yaw_of(quat[a])
    turn = heading - ya
    c, s = math.cos(turn), math.sin(turn)
    for f in range(a, b):
      rel = pos[f, :2] - pos[a, :2]
      p = xy + np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1]])
      rows.append(
        np.concatenate([[p[0], p[1], pos[f, 2]], rotz(quat[f], turn), joints[f]])
      )
    xy, heading = rows[-1][:2].copy(), yaw_of(rows[-1][3:7])
    d_xy = pos[b - 1, :2] - pos[a, :2]
    moved += [
      math.cos(ya) * d_xy[0] + math.sin(ya) * d_xy[1],
      -math.sin(ya) * d_xy[0] + math.cos(ya) * d_xy[1],
      math.remainder(yaw_of(quat[b - 1]) - ya, 2 * math.pi),
    ]
  seconds = len(rows) / clips.FPS
  return {
    "qpos": np.array(rows),
    "command": cmd[[a for a, _ in segments]].mean(0),
    "cycles": len(segments),
    "achieved": np.array([1e3 * moved[0], 1e3 * moved[1], math.degrees(moved[2])])
    / seconds,
  }


def scene(names: list[str]) -> mujoco.MjModel:
  """One LEAP hand per name (prefix ``<name>/``) on a floor, as scripted_gaits.build."""
  cfg = robot.get_leap_hand_cfg(
    as_built=True,
    folded_thumb=True,
    feet=False,
    effort_limit=robot.API_EFFORT_LIMIT,
    stiffness=robot.MEASURED_STIFFNESS,
    torsion=robot.TORSION,
  )
  spec = mujoco.MjSpec()
  spec.add_texture(
    name="sky",
    type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
    rgb1=(0.85, 0.9, 0.95),
    rgb2=(0.55, 0.65, 0.75),
    width=256,
    height=256,
  )
  spec.add_texture(
    name="grid",
    type=mujoco.mjtTexture.mjTEXTURE_2D,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
    rgb1=(0.82, 0.82, 0.8),
    rgb2=(0.72, 0.72, 0.7),
    mark=mujoco.mjtMark.mjMARK_EDGE,
    markrgb=(0.6, 0.6, 0.6),
    width=300,
    height=300,
  )
  floor = spec.add_material(name="floor", texrepeat=(40, 40), texuniform=True)
  floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
  spec.worldbody.add_geom(
    name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.01), material="floor"
  )
  sun = spec.worldbody.add_light(pos=(0.8, -0.8, 2.0), dir=(-0.3, 0.3, -1.0))
  sun.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
  for name in names:
    hand = Entity(cfg).spec
    for k in list(hand.keys):
      hand.delete(k)
    spec.attach(hand, prefix=f"{name}/", frame=spec.worldbody.add_frame())
  m = spec.compile()
  m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT  # kinematic playback only
  m.vis.headlight.ambient[:] = 0.4
  m.vis.headlight.diffuse[:] = 0.6
  return m


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--clip", default="gait_smooth2")
  parser.add_argument("--keys", nargs="+", default=list(KEYS), choices=KEYS)
  parser.add_argument(
    "--files",
    nargs="+",
    metavar="LABEL=PATH",
    help="one hand per .npz file (each file's main key), one row each; replaces --keys",
  )
  parser.add_argument("--igpu", action="store_true", help="render on the Intel iGPU")
  args = parser.parse_args()

  if args.files:  # (prefix, label, source, key, offset)
    entries = []
    for i, spec in enumerate(args.files):
      label, path = spec.split("=", 1)
      entries.append((f"h{i}", label, path, main_key(path), (0.0, -i * SPACING)))
  else:
    entries = [
      (
        key,
        LABEL[key],
        args.clip,
        key,
        (PLACE[key][0] * SPACING, -PLACE[key][1] * SPACING),
      )
      for key in args.keys
    ]
  model = scene([e[0] for e in entries])
  data = mujoco.MjData(model)
  hands = []
  for prefix, label, source, key, offset in entries:
    clip = chained(source, key)
    qpos = clip["qpos"].copy()
    qpos[:, :2] += offset
    turn = key.startswith("turn")
    axis = 2 if turn else (1 if key in ("left", "right") else 0)
    scale = 1.0 if turn else 1e3
    planned = (
      math.degrees(clip["command"][2]) if turn else scale * clip["command"][axis]
    )
    unit = "deg/s" if turn else "mm/s"
    text = (
      f"{label}  planned {planned:+.1f}, clip {clip['achieved'][axis]:+.1f} {unit}"
      f"  ({clip['cycles']} cycles)"
    )
    hands.append(
      {
        "qpos": qpos,
        "adr": model.jnt_qposadr[model.joint(f"{prefix}/floating_base").id],
        "frame": 0,
        "text": text,
        "palm": model.body(f"{prefix}/palm").id,
        "offset": np.array(offset),
      }
    )
    print(f"{text}: {len(qpos) / clips.FPS:.1f} s loop", flush=True)
  centre = np.mean([h["offset"] for h in hands], axis=0)
  title = "files" if args.files else args.clip

  paused, restart = [False], [False]

  def callback(keycode: int) -> None:
    if keycode == 32:  # space
      paused[0] = not paused[0]
    elif keycode == 259:  # backspace
      restart[0] = True

  with mujoco.viewer.launch_passive(
    model, data, key_callback=callback, show_left_ui=False, show_right_ui=False
  ) as viewer:
    viewer.cam.lookat[:] = [centre[0] + 0.25, centre[1], 0.05]
    viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 90, -50, 1.8
    # set_texts locks the viewer itself: call it outside ``viewer.lock()`` (inside, it
    # deadlocks the window).
    viewer.set_texts(
      (
        None,
        mujoco.mjtGridPos.mjGRID_TOPLEFT,
        f"{title}: Space pause, Backspace restart",
        "",
      )
    )
    t = time.perf_counter()
    beat, frames = t, 0
    while viewer.is_running():
      frames += 1
      if time.perf_counter() - beat > 2.0:
        rate = frames / (time.perf_counter() - beat)
        print(f"alive: {rate:.0f} frames/s", flush=True)
        beat, frames = time.perf_counter(), 0
      if restart[0]:
        for h in hands:
          h["frame"] = 0
        restart[0] = False
      for h in hands:
        data.qpos[h["adr"] : h["adr"] + 23] = h["qpos"][h["frame"]]
        if not paused[0]:
          h["frame"] = (h["frame"] + 1) % len(h["qpos"])
      mujoco.mj_kinematics(model, data)
      with viewer.lock():
        scn = viewer.user_scn
        scn.ngeom = 0
        for h in hands:
          g = scn.geoms[scn.ngeom]
          mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_LABEL,
            np.zeros(3),
            data.xpos[h["palm"]] + np.array([0.0, 0.0, 0.13]),
            np.eye(3).flatten(),
            np.array([1.0, 1.0, 1.0, 1.0]),
          )
          g.label = h["text"]
          scn.ngeom += 1
      viewer.sync()
      t += 1.0 / clips.FPS
      time.sleep(max(0.0, t - time.perf_counter()))


if __name__ == "__main__":
  main()
