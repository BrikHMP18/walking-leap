"""A still image of an exported velocity policy walking in the simulator, in the cream
scene of the report's figures (render_overview_tiles.build_scene).

The policy (.npz, as scripts/steer_npz.py) holds one key on the nominal hand for
``--seconds``; the hand's pose at the end is rendered with no physics, from the side
and a little above, so the height of the palm and the fold of the fingers show.

  uv run python scripts/render_policy_pose.py <policy.npz> --out <image.png>
"""

import argparse
import math
from pathlib import Path

import mjlab.tasks  # noqa: F401  (registers the walking_leap tasks)
import mujoco
import numpy as np
import torch
from eval_paired import CLIP, NpzPolicy
from mjlab.envs import ManagerBasedRlEnv
from PIL import Image
from render_media import options
from render_overview_tiles import build_scene
from render_slide_media import heading
from steer_npz import KeyboardPolicy

from walking_leap.motion_cfg import walking_leap_wm_env_cfg
from walking_leap.wm.commands import KEYS


def rollout(path: Path, key: str, seconds: float, device: str) -> np.ndarray:
  """qpos (7 + joints) of the hand after holding ``key`` for ``seconds``."""
  cfg = walking_leap_wm_env_cfg(play=True, clip=CLIP)
  cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg, device=device)
  env.reset()
  policy = KeyboardPolicy(env, NpzPolicy(path, device), device)
  policy.key = KEYS.index(key)
  for _ in range(round(seconds / policy.hand.dt)):
    env.step(policy())
  robot = env.scene["robot"].data
  pos = (robot.root_link_pos_w - env.scene.env_origins)[0]
  qpos = torch.cat([pos, robot.root_link_quat_w[0], robot.joint_pos[0]])
  env.close()
  return qpos.cpu().numpy().astype(float)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("policy", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--key", default="forward", choices=KEYS)
  parser.add_argument("--seconds", type=float, default=6.0)
  parser.add_argument("--height", type=int, default=600)
  parser.add_argument("--width", type=int, default=1000)
  parser.add_argument(
    "--side", type=float, default=70.0, help="camera, deg from behind"
  )
  parser.add_argument("--elevation", type=float, default=-16.0)
  parser.add_argument("--distance", type=float, default=0.36)
  parser.add_argument(
    "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
  )
  args = parser.parse_args()
  qpos = rollout(args.policy, args.key, args.seconds, args.device)
  m = build_scene()
  m.vis.global_.offwidth = max(m.vis.global_.offwidth, args.width)
  m.vis.global_.offheight = max(m.vis.global_.offheight, args.height)
  d = mujoco.MjData(m)
  assert len(qpos) == m.nq, f"qpos has {len(qpos)} numbers, the scene {m.nq}"
  d.qpos[:] = qpos
  mujoco.mj_forward(m, d)
  cam = mujoco.MjvCamera()
  cam.azimuth = math.degrees(heading(qpos[3:7])) + args.side
  cam.elevation, cam.distance = args.elevation, args.distance
  cam.lookat[:] = [qpos[0], qpos[1], 0.045]
  with mujoco.Renderer(m, height=args.height, width=args.width) as r:
    r.update_scene(d, cam, options())
    Image.fromarray(r.render()).save(args.out)
  print(
    f"wrote {args.out}: palm height {1e3 * qpos[2]:.0f} mm after {args.seconds:g} s"
  )


if __name__ == "__main__":
  main()
