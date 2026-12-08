"""Render the videos of presentation.html's first slide into docs/media/slides/.

- ``clip_<key>.mp4``: the scripted crawl's clip for each key (forward, back, left, right,
  turn_left, turn_right): two cycles of ``gait_smooth2.npz`` posed on the as-built hand,
  no physics, the camera still so that the hand's own motion shows.
- ``teacher_walk.mp4``: the walking teacher (Gait-v5) tracking that clip in MuJoCo, four
  hands (the task's play config: nominal hands, no pushes).
- ``teacher_getup.mp4``: the get-up teacher (Getup-v0), four hands starting fallen.
- ``student_forward.mp4``: the student released as ``brik_keyboard_v1`` (Student-v5,
  model_2997) standing 1 s, then W held 7 s (the command and the gait clock as on the
  hand, as scripts/eval_keys.py drives them), on a table-coloured floor.

The policies run in mjlab (GPU if available); every frame is drawn with plain MuJoCo on
the as-built hand of render_media.py. Needs the three runs in outputs/hf/runs (Hugging
Face). Run from the repository root:

  uv run python scripts/render_slide_media.py [--only clips teachers student]
"""

import argparse
import math
from pathlib import Path

import mediapy
import mjlab.tasks  # noqa: F401  (registers the walking_leap tasks)
import mujoco
import numpy as np
import torch
from eval_velocity import Policy, load_policy
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from render_media import build_model, options

from walking_leap.clips import (
  CLIPS_DIR,
  GAIT_KEYS,
  gait_command_velocities,
  gait_cycle_periods,
)

ROOT = Path(__file__).parents[1]
OUT = ROOT / "docs" / "media" / "slides"
RUNS = ROOT / "outputs" / "hf" / "runs"
CLIP = "gait_smooth2"
WALK = (
  "Walking-Leap-Motion-Gait-Flat-v5",
  RUNS / "2026-11-27_08-31-39_Walking-Leap-Motion-Gait-Flat-v5_s42" / "model_8996.pt",
)
GETUP = (
  "Walking-Leap-Motion-Gait-Flat-Getup-v0",
  RUNS / "2026-11-27_01-04-30_Walking-Leap-Motion-Gait-Flat-Getup-v0_s42",
)
STUDENT = (
  "Walking-Leap-Motion-Gait-Flat-Student-v5",
  RUNS
  / "2026-11-27_11-12-30_Walking-Leap-Motion-Gait-Flat-Student-v5_s42"
  / "model_2997.pt",
)
FPS = 25  # every other 50 Hz control step: real time
TABLE_RGBA = (0.80, 0.64, 0.46, 1.0)
ARROW_RGBA = np.array([0.94, 0.38, 0.38, 1.0], dtype=np.float32)


def heading(quat: np.ndarray) -> float:
  """Yaw of a (w, x, y, z) quaternion, radians."""
  w, x, y, z = quat
  return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def last_checkpoint(path: Path) -> Path:
  if path.suffix == ".pt":
    return path
  return max(path.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))


def render(
  m: mujoco.MjModel,
  qpos: np.ndarray,
  size: tuple[int, int],
  side: float = 115.0,
  elevation: float = -22.0,
  distance: float = 0.42,
  follow: bool = True,
  aim: np.ndarray | None = None,
  arrows: tuple = (),
) -> np.ndarray:
  """Frames of one hand's qpos sequence (T, nq). The camera looks from the hand's side
  (``side`` degrees from its first heading; 90: walking to the right) and, with
  ``follow``, trails the palm, re-aimed when an episode reset moves the hand; else it
  looks at ``aim`` (default: the palm's mean). ``arrows``: (from, to) points drawn red
  in every frame."""
  d = mujoco.MjData(m)
  cam = mujoco.MjvCamera()
  cam.elevation, cam.distance = elevation, distance
  frames = []
  look = qpos[:, :3].mean(axis=0) if aim is None else aim
  with mujoco.Renderer(m, height=size[0], width=size[1]) as r:
    for t, q in enumerate(qpos):
      if t == 0 or np.linalg.norm(q[:2] - qpos[t - 1, :2]) > 0.03:  # start or reset
        cam.azimuth = math.degrees(heading(q[3:7])) + side
        if follow:
          look = q[:3].copy()
      if follow:
        look = 0.92 * look + 0.08 * q[:3]
      cam.lookat[:] = look - [0.0, 0.0, 0.05]
      d.qpos[:] = q
      mujoco.mj_forward(m, d)
      r.update_scene(d, cam, options())
      for a, b in arrows:
        g = r.scene.geoms[r.scene.ngeom]
        mujoco.mjv_initGeom(
          g,
          mujoco.mjtGeom.mjGEOM_ARROW,
          np.zeros(3),
          np.zeros(3),
          np.zeros(9),
          ARROW_RGBA,
        )
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.013, a, b)
        r.scene.ngeom += 1
      frames.append(r.render())
  return np.stack(frames)


def tile(videos: list[np.ndarray], cols: int) -> np.ndarray:
  """Videos of equal shape (T, H, W, 3) side by side, ``cols`` a row."""
  rows = [
    np.concatenate(videos[i : i + cols], axis=2) for i in range(0, len(videos), cols)
  ]
  return np.concatenate(rows, axis=1)


def write(name: str, frames: np.ndarray, out: Path = OUT) -> None:
  out.mkdir(parents=True, exist_ok=True)
  path = out / name
  mediapy.write_video(path, frames, fps=FPS, crf=26)
  print(
    f"wrote {path.relative_to(ROOT)}: {len(frames)} frames {frames.shape[2]}x{frames.shape[1]}"
  )


def clips(m: mujoco.MjModel, clip: str = CLIP) -> None:
  """Two cycles of each key's longest stretch in the clip."""
  data = np.load(CLIPS_DIR / f"{clip}.npz")
  fps = int(data["fps"][0])
  cmd = data["command"]
  periods = gait_cycle_periods(clip)
  out = OUT if clip == CLIP else ROOT / "outputs" / "clips" / clip / "media"
  for key, axis, sign in GAIT_KEYS:
    if key not in periods:
      continue
    on = (np.sign(cmd[:, axis]) == sign) & (np.count_nonzero(cmd, axis=1) == 1)
    edges = np.diff(np.concatenate([[0], on.astype(int), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    i = int(np.argmax(ends - starts))
    frames = np.arange(
      starts[i], min(ends[i], starts[i] + round(2 * periods[key] * fps))
    )
    qpos = np.concatenate(
      [
        data["body_pos_w"][frames, 0],
        data["body_quat_w"][frames, 0],
        data["joint_pos"][frames],
      ],
      axis=1,
    )[:: 50 // FPS]
    centre = data["body_pos_w"][frames[0]].mean(axis=0)
    video = render(
      m,
      qpos,
      (200, 320),
      side=0.0,  # from behind and above: forward is up, left is left
      elevation=-58.0,
      distance=0.6,
      follow=False,
      aim=centre + [0.0, 0.0, 0.05],
      arrows=key_arrows(axis, sign, centre, heading(qpos[0, 3:7])),
    )
    write(f"clip_{key}.mp4", video, out=out)


def key_arrows(axis: int, sign: int, centre: np.ndarray, yaw: float) -> list:
  """Red arrows on the floor around the hand: the key's direction (axis 0: forward /
  back, 1: left / right), or for a turn (axis 2) three arcs around it."""
  fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
  left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
  c = np.array([centre[0], centre[1], 0.004])
  if axis < 2:
    u = sign * (fwd if axis == 0 else left)
    reach = {(0, 1): 0.17, (0, -1): 0.11}.get((axis, sign), 0.09)  # past the fingertips
    return [(c + reach * u, c + (reach + 0.09) * u)]
  arrows = []
  for k in range(3):
    a0 = yaw + 2 * math.pi * k / 3
    a1 = a0 + sign * math.radians(40)
    p = [c + 0.15 * np.array([math.cos(a), math.sin(a), 0.0]) for a in (a0, a1)]
    arrows.append((p[0], p[1]))
  return arrows


def rollout(
  task: str,
  checkpoint: Path,
  hands: int,
  seconds: float,
  device: str,
  keys=None,
  tweak=None,
):
  """qpos (T, hands, nq) of a policy in the task's play config, every other step;
  ``tweak`` edits the config first."""
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs, cfg.seed = hands, 0
  if tweak is not None:
    tweak(cfg)
  if keys is not None:
    keys.install(cfg)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))
  actor = load_policy(env, Policy(task, task, checkpoint), device)
  sim = env.unwrapped.sim
  obs, qpos = env.get_observations(), []
  steps = round(seconds / env.unwrapped.step_dt)
  with torch.inference_mode():
    for k in range(steps):
      if keys is not None:
        keys.at(k * env.unwrapped.step_dt)
      obs, *_ = env.step(actor(obs))
      if k % (50 // FPS) == 0:
        qpos.append(sim.data.qpos.cpu().numpy().copy())
  env.close()
  return np.stack(qpos)


class HeldKey:
  """The panel's use of a keyboard student: no command for ``stand_s``, then ``key``
  held; the gait clock runs from the press at the key's own cycle period
  (real/policy.py), (0, 1) while standing or fallen."""

  def __init__(self, key: str, stand_s: float, device: str):
    self.velocity = torch.tensor(gait_command_velocities(CLIP)[key], device=device)
    self.period, self.stand_s = gait_cycle_periods(CLIP)[key], stand_s
    self.command = torch.zeros(3, device=device)
    self.phase = 0.0

  def at(self, t: float) -> None:
    self.command = self.velocity if t >= self.stand_s else self.command * 0

  def install(self, cfg) -> None:
    cfg.commands["motion"].fallen_start_prob = 0.0
    terms = cfg.observations["student"].terms

    def command(env):
      fallen = env.command_manager.get_term("motion").fallen
      return self.command.expand(env.num_envs, 3) * (~fallen)[:, None]

    def clock(env):
      angle = 2 * math.pi * self.phase
      if torch.any(self.command):
        self.phase = (self.phase + env.step_dt / self.period) % 1.0
      fallen = env.command_manager.get_term("motion").fallen[:, None]
      c = torch.tensor([math.sin(angle), math.cos(angle)], device=env.device)
      still = torch.tensor([0.0, 1.0], device=env.device)
      return torch.where(fallen, still, c.expand(env.num_envs, 2))

    terms["command"].func, terms["command"].params = command, {}
    terms["clock"].func, terms["clock"].params = clock, {}


def anywhere_in_the_clip(cfg) -> None:
  """Each hand starts at a random time of the clip (play starts all at its start)."""
  cfg.commands["motion"].sampling_mode = "uniform"


def teachers(m: mujoco.MjModel, device: str) -> None:
  for name, (task, run), tweak, distance in (
    ("walk", WALK, anywhere_in_the_clip, 0.44),
    ("getup", GETUP, None, 0.5),
  ):
    qpos = rollout(task, last_checkpoint(run), 4, 6.0, device, tweak=tweak)
    videos = [
      render(m, qpos[:, i], (256, 256), side=100.0, distance=distance) for i in range(4)
    ]
    write(f"teacher_{name}.mp4", tile(videos, 2))


def student(device: str) -> None:
  task, checkpoint = STUDENT
  qpos = rollout(task, checkpoint, 1, 8.0, device, keys=HeldKey("forward", 1.0, device))
  m = build_model(as_built=True, feet=False)  # its floor recoloured as a table
  floor = [i for i in range(m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE]
  for g in floor:
    mat = m.geom_matid[g]
    if mat >= 0:
      m.mat_texid[mat] = -1
      m.mat_rgba[mat] = TABLE_RGBA
    m.geom_rgba[g] = TABLE_RGBA
  q = qpos[:, 0]
  yaw = heading(q[0, 3:7])
  aim = q[:, :3].mean(axis=0) - 0.01 * np.array([math.cos(yaw), math.sin(yaw), 0.0])
  video = render(
    m, q, (448, 448), side=100.0, elevation=-18.0, distance=0.6, follow=False, aim=aim
  )
  write("student_forward.mp4", video)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument(
    "--only", nargs="+", choices=("clips", "teachers", "student"), default=None
  )
  parser.add_argument(
    "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
  )
  parser.add_argument("--clip", default=CLIP, help="reference for --only clips")
  args = parser.parse_args()
  todo = args.only or ("clips", "teachers", "student")
  m = build_model(as_built=True, feet=False)
  if "clips" in todo:
    clips(m, args.clip)
  if "teachers" in todo:
    teachers(m, args.device)
  if "student" in todo:
    student(args.device)


if __name__ == "__main__":
  main()
