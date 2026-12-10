"""Still images of the six keys, and views of the hand, for the report's Fig. 1.

For each key (forward, back, left, right, turn left, turn right): two cycles of that key's longest
stretch in ``gait_smooth2`` (the reference clip every benchmark policy was trained
on), posed on the as-built hand with no physics. One image shows the last pose
opaque, earlier poses as translucent ghosts, the palm's path as a line and the key's
direction as red arrows on the floor (as the slide videos of render_slide_media.py).

The scene is a cream "studio" (sky, floor and light chosen for print), with the hand as
built (fingertip socks, palm IMU), as in render_media.py's as_built.png.

  uv run python scripts/render_overview_tiles.py --out <dir>   # writes tile_<key>.png
  uv run python scripts/render_overview_tiles.py --out <dir> --hand-views  # hand_*.png
"""

import argparse
import math
from pathlib import Path

import mujoco
import numpy as np
from mjlab.entity import Entity
from PIL import Image
from render_media import camera, nominal_data, options
from render_slide_media import CLIP, heading

from walking_leap import robot
from walking_leap.clips import CLIPS_DIR, GAIT_KEYS, gait_cycle_periods
from walking_leap.env_cfg import walking_leap_flat_env_cfg

KEYS = ("forward", "back", "left", "right", "turn_left", "turn_right")
HAND_VIEWS = (("side", 135.0, -20.0), ("front", 90.0, -5.0), ("top", 150.0, -60.0))


def build_scene() -> mujoco.MjModel:
  """render_media.build_model's scene in cream: the as-built hand, a cream gradient sky,
  a cream floor with a faint checker, and a soft key light."""
  spec = Entity(
    robot.get_leap_hand_cfg(
      as_built=True, folded_thumb=True, effort_limit=robot.API_EFFORT_LIMIT
    )
  ).spec
  spec.add_texture(
    name="sky",
    type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
    rgb1=(0.99, 0.97, 0.93),
    rgb2=(0.93, 0.89, 0.82),
    width=256,
    height=256,
  )
  spec.add_texture(
    name="grid",
    type=mujoco.mjtTexture.mjTEXTURE_2D,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
    rgb1=(0.96, 0.93, 0.87),
    rgb2=(0.92, 0.89, 0.82),
    mark=mujoco.mjtMark.mjMARK_EDGE,
    markrgb=(0.86, 0.82, 0.74),
    width=300,
    height=300,
  )
  floor = spec.add_material(name="floor", texrepeat=(20, 20), texuniform=True)
  floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
  spec.worldbody.add_geom(
    name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.01), material="floor"
  )
  spec.worldbody.add_light(
    pos=(0.3, -0.3, 1.0),
    dir=(-0.3, 0.3, -1.0),
    castshadow=True,
    diffuse=(0.50, 0.49, 0.47),
  )
  m = spec.compile()
  walking_leap_flat_env_cfg().sim.mujoco.apply(m)
  m.vis.headlight.ambient[:] = (0.40, 0.39, 0.37)
  m.vis.headlight.diffuse[:] = (0.22, 0.22, 0.21)
  m.vis.quality.shadowsize = 8192
  return m


PATH_RGBA = np.array([0.31, 0.42, 0.56, 1.0], dtype=np.float32)


def stretch(clip: str, key: str, cycles: float = 2.0) -> tuple[np.ndarray, int, int]:
  """qpos (T, nq) of ``cycles`` cycles of the key's longest stretch, its axis, sign."""
  data = np.load(CLIPS_DIR / f"{clip}.npz")
  fps = int(data["fps"][0])
  cmd = data["command"]
  periods = gait_cycle_periods(clip)
  axis, sign = next((a, s) for k, a, s in GAIT_KEYS if k == key)
  on = (np.sign(cmd[:, axis]) == sign) & (np.count_nonzero(cmd, axis=1) == 1)
  edges = np.diff(np.concatenate([[0], on.astype(int), [0]]))
  starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
  i = int(np.argmax(ends - starts))
  frames = np.arange(
    starts[i], min(ends[i], starts[i] + round(cycles * periods[key] * fps))
  )
  qpos = np.concatenate(
    [
      data["body_pos_w"][frames, 0],
      data["body_quat_w"][frames, 0],
      data["joint_pos"][frames],
    ],
    axis=1,
  )
  return qpos, axis, sign


# As render_slide_media's arrows in a darker red, a little thicker and further from the
# hand, so they read at the size of a figure tile.
ARROW_RGBA = np.array([0.74, 0.20, 0.20, 1.0], dtype=np.float32)


def key_arrows(axis: int, sign: int, centre: np.ndarray, yaw: float) -> list:
  """Red arrows on the floor around the hand: the key's direction (axis 0: forward /
  back, 1: left / right), or for a turn (axis 2) three arcs around it."""
  fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
  left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
  c = np.array([centre[0], centre[1], 0.004])
  if axis < 2:
    u = sign * (fwd if axis == 0 else left)
    reach = {(0, 1): 0.19, (0, -1): 0.10}.get((axis, sign), 0.13)  # clear of the hand
    return [(c + reach * u, c + (reach + (0.13 if axis == 0 else 0.10)) * u)]
  arrows = []
  for k in range(3):
    a0 = yaw + 2 * math.pi * k / 3
    a1 = a0 + sign * math.radians(40)
    p = [c + 0.19 * np.array([math.cos(a), math.sin(a), 0.0]) for a in (a0, a1)]
    arrows.append((p[0], p[1]))
  return arrows


def add_connector(scene, kind, width, a, b, rgba) -> None:
  g = scene.geoms[scene.ngeom]
  mujoco.mjv_initGeom(g, kind, np.zeros(3), np.zeros(3), np.zeros(9), rgba)
  mujoco.mjv_connector(g, kind, width, a, b)
  scene.ngeom += 1


def tile(
  m: mujoco.MjModel,
  qpos: np.ndarray,
  axis: int,
  sign: int,
  size: tuple[int, int],
  ghosts: int = 2,
  ghost_alpha: float = 0.22,
  side: float = 40.0,
  elevation: float = -32.0,
  distance: float = 0.42,
  lift: float = 0.02,
) -> np.ndarray:
  centre = qpos[:, :3].mean(axis=0)
  cam = mujoco.MjvCamera()
  # From behind and to one side (``side`` degrees), so forward is up and away.
  cam.azimuth = math.degrees(heading(qpos[0, 3:7])) + side
  cam.elevation, cam.distance = elevation, distance
  cam.lookat[:] = centre + [0.0, 0.0, lift]
  opt = options()
  pert = mujoco.MjvPerturb()
  d = mujoco.MjData(m)
  ghost = mujoco.MjData(m)
  with mujoco.Renderer(m, height=size[0], width=size[1]) as r:
    d.qpos[:] = qpos[-1]
    mujoco.mj_forward(m, d)
    r.update_scene(d, cam, opt)
    scene = r.scene
    for t in np.linspace(0, len(qpos) - 1, ghosts + 1)[:-1].round().astype(int):
      ghost.qpos[:] = qpos[t]
      mujoco.mj_forward(m, ghost)
      n0 = scene.ngeom
      mujoco.mjv_addGeoms(m, ghost, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
      for g in range(n0, scene.ngeom):
        scene.geoms[g].rgba[3] = ghost_alpha
    path = qpos[:, :3].copy()
    path[:, 2] = 0.003
    for a, b in zip(path[:-1:2], path[2::2], strict=False):
      add_connector(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0025, a, b, PATH_RGBA)
    for a, b in key_arrows(axis, sign, centre, heading(qpos[0, 3:7])):
      add_connector(scene, mujoco.mjtGeom.mjGEOM_ARROW, 0.016, a, b, ARROW_RGBA)
    return r.render()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--clip", default=CLIP)
  parser.add_argument("--height", type=int, default=600)
  parser.add_argument("--width", type=int, default=800)
  parser.add_argument("--keys", nargs="+", default=list(KEYS), choices=KEYS)
  parser.add_argument("--hand-views", action="store_true", help="hand_{side,front,top}")
  parser.add_argument("--ghosts", type=int, default=2)
  parser.add_argument("--alpha", type=float, default=0.22)
  parser.add_argument("--side", type=float, default=40.0)
  parser.add_argument("--elevation", type=float, default=-32.0)
  parser.add_argument("--distance", type=float, default=0.42)
  parser.add_argument("--lift", type=float, default=0.02, help="aim above the palm (m)")
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  m = build_scene()
  m.vis.global_.offwidth = max(m.vis.global_.offwidth, args.width)
  m.vis.global_.offheight = max(m.vis.global_.offheight, args.height)
  if args.hand_views:  # the initial pose after settling 1 s on the feet
    d = nominal_data(m)
    for _ in range(500):
      mujoco.mj_step(m, d)
    with mujoco.Renderer(m, height=args.height, width=args.width) as r:
      for name, az, el in HAND_VIEWS:
        r.update_scene(d, camera(d, az, el), options())
        Image.fromarray(r.render()).save(args.out / f"hand_{name}.png")
        print(f"wrote {args.out / f'hand_{name}.png'}")
    return
  for key in args.keys:
    qpos, axis, sign = stretch(args.clip, key)
    img = tile(
      m,
      qpos,
      axis,
      sign,
      (args.height, args.width),
      args.ghosts,
      args.alpha,
      args.side,
      args.elevation,
      args.distance,
      args.lift,
    )
    path = args.out / f"tile_{key}.png"
    Image.fromarray(img).save(path)
    turned = math.degrees(heading(qpos[-1, 3:7]) - heading(qpos[0, 3:7]))
    moved = 1e3 * np.linalg.norm(qpos[-1, :2] - qpos[0, :2])
    print(
      f"wrote {path}: {len(qpos)} frames, moved {moved:.0f} mm, turned {turned:+.0f} deg"
    )


if __name__ == "__main__":
  main()
