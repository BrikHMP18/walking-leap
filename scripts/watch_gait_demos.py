"""Open aggressive forward and the two measured 95-degree turns in native MuJoCo.

  uv run python scripts/watch_gait_demos.py --data-dir outputs/gait_demos
  uv run python scripts/watch_gait_demos.py --data-dir outputs/gait_demos --headless

CPU reference replay only. Space pauses, Enter resets the selected window.
Three independent native GL viewers require three processes; the parent stays alive
until they close and cleans up only its own children on interruption.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import scripted_gaits
from _gait_windows import tile_windows
from gait_clips import play
from generate_gait_demos import healthy

from walking_leap import clips, gait

REFERENCES = {
  "forward": ("gait_aggressive_v0_forward.npz", "AGGRESSIVE V0 | FORWARD"),
  "turn_left": ("gait_fast_v0_turn_left.npz", "FAST V0 | LEFT TURN"),
  "turn_right": ("gait_fast_v0_turn_right.npz", "FAST V0 | RIGHT TURN"),
}


def write_json(path: Path, value: dict) -> None:
  """Publish a complete status/ready record for the parent or a reader."""
  temporary = path.with_suffix(path.suffix + ".tmp")
  temporary.write_text(json.dumps(value))
  temporary.replace(path)


def load_targets(data_dir: Path, command: str) -> tuple[np.ndarray, int]:
  """Load validated targets at 50 Hz, checking finite values and 5 rad/s slew."""
  report = json.loads((data_dir / "validation.json").read_text())
  if not report.get("passed"):
    raise ValueError("Reference validation did not pass; regenerate the demos first")
  name = REFERENCES[command][0]
  path = data_dir / name
  if hashlib.sha256(path.read_bytes()).hexdigest() != report["clips"][name]["sha256"]:
    raise ValueError("Reference differs from its validation report; regenerate demos")
  with np.load(path) as data:
    targets, labels = data["joint_targets"], data["command"]
    if (
      data["fps"][0] != clips.FPS
      or targets.ndim != 2
      or targets.shape[1] != 16
      or len(targets) < 2
    ):
      raise ValueError("Expected 16-joint targets at 50 Hz")
    if not np.isfinite(targets).all() or not np.isfinite(labels).all():
      raise ValueError("Non-finite reference")
    if (
      np.abs(np.diff(targets, axis=0)).max() / gait.KEYFRAME_S
      > gait.FAST_GAIT_TARGET_RATE + 1e-4
    ):
      raise ValueError("Reference exceeds the driver's target slew")
    active = np.flatnonzero(np.any(labels != 0, axis=1))
    if not len(active):
      raise ValueError("Reference contains no motion command")
    return targets, int(active[0])


def playback_frame(elapsed_s: float, period_s: float) -> tuple[int, bool]:
  """Last requested 50 Hz frame and completion; renderer lag must never wrap it."""
  last = math.ceil(period_s / gait.KEYFRAME_S) - 1
  return min(int(elapsed_s / gait.KEYFRAME_S), last), elapsed_s >= period_s


def worker(args: argparse.Namespace) -> None:
  """Replay rate-limited targets through CPU physics in one native viewer."""
  targets, active_start = load_targets(args.data_dir, args.command)
  model = scripted_gaits.build()
  data = mujoco.MjData(model)
  palm = model.body("palm").id
  state = {"paused": False, "reset": False}

  def reset() -> float:
    mujoco.mj_resetDataKeyframe(model, data, model.key("init_state").id)
    data.qpos[7:], data.ctrl[:] = targets[0], targets[0]
    mujoco.mj_forward(model, data)
    for _ in range(round(0.5 / model.opt.timestep)):
      mujoco.mj_step(model, data)
    rotation = data.xmat[palm].reshape(3, 3)
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))

  def callback(key: int) -> None:
    if key == 32:
      state["paused"] = not state["paused"]
    if key in (257, 13):
      state["reset"] = True

  reset()
  with mujoco.viewer.launch_passive(
    model, data, key_callback=callback, show_left_ui=False, show_right_ui=False
  ) as viewer:
    viewer.cam.lookat[:] = [0.02, 0, 0.06]
    viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 0, -58, 0.62
    write_json(args.run_dir / f"{args.command}.ready.json", {"pid": os.getpid()})
    start_file = args.run_dir / "start.txt"
    while viewer.is_running() and not start_file.exists():
      viewer.sync()
      time.sleep(0.01)
    if not viewer.is_running():
      return
    start = float(start_file.read_text())
    last_wall, elapsed, cycle, last_status = start, 0.0, 0, 0.0
    completed, needs_reset = 0, True
    frame, yaw_total, yaw_reference, last_yaw = 0, 0.0, None, 0.0
    while viewer.is_running():
      now = time.monotonic()
      if now < start:
        time.sleep(min(0.01, start - now))
        continue
      if not state["paused"]:
        elapsed += max(0.0, now - last_wall)
      last_wall = now
      if state["reset"]:
        elapsed, cycle, completed, needs_reset = 0.0, 0, 0, True
        state["reset"] = False
      requested, at_end = playback_frame(elapsed, args.period)
      with viewer.lock():
        if needs_reset:
          last_yaw = reset()
          frame, yaw_total, yaw_reference, needs_reset = 0, 0.0, None, False
        while frame <= requested:
          if frame == active_start:
            yaw_reference = yaw_total
          data.ctrl[:] = targets[min(frame, len(targets) - 1)]
          for _ in range(round(gait.KEYFRAME_S / model.opt.timestep)):
            mujoco.mj_step(model, data)
          rotation = data.xmat[palm].reshape(3, 3)
          yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
          yaw_total += (yaw - last_yaw + np.pi) % (2 * np.pi) - np.pi
          last_yaw, frame = yaw, frame + 1
        viewer.cam.lookat[:] = 0.9 * viewer.cam.lookat + 0.1 * (
          data.xpos[palm] - [0, 0, 0.055]
        )
      warnings = {
        mujoco.mjtWarning(i).name: int(w.number)
        for i, w in enumerate(data.warning)
        if w.number
      }
      finite = bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
      turn = float(
        np.degrees(yaw_total - (yaw_reference if yaw_reference is not None else 0.0))
      )
      status = {
        "pid": os.getpid(),
        "cycle": cycle,
        "frame": frame,
        "sim_time": data.time,
        "turn_deg": turn,
        "finite": finite,
        "warnings": warnings,
      }
      if at_end or now - last_status >= 0.5:
        write_json(args.run_dir / f"{args.command}.status.json", status)
        last_status = now
      if not finite or warnings:
        raise RuntimeError(f"Invalid viewer physics: {status}")
      label = REFERENCES[args.command][1]
      viewer.set_texts(
        [
          (
            mujoco.mjtFontScale.mjFONTSCALE_150.value,
            mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
            f"{label} | {turn:+.1f} deg",
            "CPU PHYSICS | Space: pause | Enter: reset",
          )
        ]
      )
      viewer.sync()
      if at_end:
        completed += 1
        if args.loops and completed >= args.loops:
          break
        cycle += 1
        elapsed, last_wall, needs_reset = 0.0, time.monotonic(), True
      time.sleep(max(0.0, 1.0 / args.fps - (time.monotonic() - now)))
    write_json(
      args.run_dir / f"{args.command}.finished.json",
      {
        "pid": os.getpid(),
        "completed_loops": completed,
        "reason": "limit"
        if args.loops and completed >= args.loops
        else "window_closed",
      },
    )


def launch(args: argparse.Namespace) -> None:
  """Run only owned child viewers, with a common start and loop period."""
  commands = [args.command] if args.command else list(REFERENCES)
  loaded = {key: load_targets(args.data_dir, key) for key in commands}
  targets = {key: values[0] for key, values in loaded.items()}
  if args.headless:
    for key, values in targets.items():
      result = play(
        clips.RealHand().model,
        values,
        active=np.arange(len(values)) >= loaded[key][1],
        target_rate=gait.FAST_GAIT_TARGET_RATE,
      )
      print(key, json.dumps(result), flush=True)
      if not healthy(result):
        raise RuntimeError(f"Headless replay failed: {key}")
    return
  parent = args.data_dir / "live"
  parent.mkdir(parents=True, exist_ok=True)
  run_dir = Path(tempfile.mkdtemp(prefix="view_", dir=parent))
  period = (
    max(len(values) * gait.KEYFRAME_S for values in targets.values()) + args.hold_s
  )
  processes = {}
  try:
    for key in commands:
      command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--command",
        key,
        "--data-dir",
        str(args.data_dir.resolve()),
        "--run-dir",
        str(run_dir.resolve()),
        "--period",
        str(period),
        "--loops",
        str(args.loops),
        "--fps",
        str(args.fps),
      ]
      with (run_dir / f"{key}.log").open("w") as log:
        processes[key] = subprocess.Popen(
          command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    deadline = time.monotonic() + 30.0
    while not all((run_dir / f"{key}.ready.json").exists() for key in commands):
      if (
        any(p.poll() is not None for p in processes.values())
        or time.monotonic() > deadline
      ):
        raise RuntimeError(f"Viewers did not start; inspect {run_dir}")
      time.sleep(0.05)
    records = (
      tile_windows(
        {key: p.pid for key, p in processes.items()},
        args.window_width,
        args.window_height,
      )
      if not args.no_tile
      else []
    )
    temporary = run_dir / "start.tmp"
    temporary.write_text(str(time.monotonic() + 0.4))
    temporary.replace(run_dir / "start.txt")
    manifest = {"run_dir": str(run_dir), "period_s": period, "windows": records}
    write_json(run_dir / "manifest.json", manifest)
    print(json.dumps(manifest), flush=True)
    while any(p.poll() is None for p in processes.values()):
      if any(p.poll() not in (None, 0) for p in processes.values()):
        raise RuntimeError(f"Viewer failed; inspect {run_dir}")
      time.sleep(0.2)
    if any(p.returncode != 0 for p in processes.values()):
      raise RuntimeError(f"Viewer failed; inspect {run_dir}")
  finally:
    for process in processes.values():
      if process.poll() is None:
        process.terminate()
    for process in processes.values():
      try:
        process.wait(timeout=5)
      except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--data-dir", type=Path, default=Path("outputs/gait_demos"))
  parser.add_argument("--command", choices=list(REFERENCES))
  parser.add_argument("--headless", action="store_true")
  parser.add_argument("--loops", type=int, default=0, help="0: repeat until closed")
  parser.add_argument("--fps", type=float, default=30.0)
  parser.add_argument("--hold-s", type=float, default=1.0)
  parser.add_argument("--window-width", type=int, default=830)
  parser.add_argument("--window-height", type=int, default=900)
  parser.add_argument("--no-tile", action="store_true")
  parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
  parser.add_argument("--run-dir", type=Path, help=argparse.SUPPRESS)
  parser.add_argument("--period", type=float, help=argparse.SUPPRESS)
  args = parser.parse_args()
  if (
    args.loops < 0
    or args.fps <= 0
    or args.hold_s < 0
    or min(args.window_width, args.window_height) < 1
  ):
    parser.error("invalid loop count, timing or window size")
  if args.worker:
    if (
      args.command is None
      or args.run_dir is None
      or args.period is None
      or args.period <= 0
    ):
      parser.error("worker requires command, run-dir and a positive period")
    worker(args)
  else:

    def interrupt(_signum: int, _frame: object) -> None:
      raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
      launch(args)
    except KeyboardInterrupt:
      pass


if __name__ == "__main__":
  main()
