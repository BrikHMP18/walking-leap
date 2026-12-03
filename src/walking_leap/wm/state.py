"""The hand's state, the actor's sensors, the reward and the fall, in torch.

One implementation serves the simulator (``read_state`` on an mjlab env) and the world
model's imagined rollouts, so the policy sees the same numbers in both. The state has no
position or heading in the world (the dynamics do not depend on them): the palm's "down"
in its own frame, its height, its velocities in its own frame, and the joints with the
servo's setpoint. Frames: palm frame +x forward, +y thumb side, +z dorsal; the heading
frame is the palm's yaw only. Units: m, rad, s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

N_JOINTS = 16
# Layout of the state vector.
Q = slice(0, 16)  # joint positions (rad)
QD = slice(16, 32)  # joint velocities (rad/s)
SP = slice(32, 48)  # the servo setpoint (rad), moves at most SLEW_RATE
G = slice(48, 51)  # gravity direction in the palm frame (unit vector, "down")
Z = slice(51, 52)  # palm height above the ground (m)
V = slice(52, 55)  # palm linear velocity, palm frame (m/s)
W = slice(55, 58)  # palm angular velocity, palm frame (rad/s)
STATE_DIM = 58

# The actor's frame, per control step: the student's terms, in its order.
FRAME_TERMS = (
  ("command", 3),  # forward m/s, left m/s, turn rad/s
  ("clock", 2),  # (sin, cos) of the gait phase
  ("base_ang_vel", 3),  # the palm IMU's gyro
  ("projected_gravity", 3),  # the IMU's "down"
  ("joint_pos", 16),  # encoders minus the stance
  ("joint_vel", 16),
  ("actions", 16),  # the last output
)
FRAME_DIM = sum(n for _, n in FRAME_TERMS)  # 59
HISTORY = 5  # control steps (0.1 s), as the students
# Sensor noise (half-widths of a uniform), as the gait task's robust actor: gyro, gravity,
# encoders, encoder speeds. The command, the clock and the last action are exact.
NOISE_HALF_WIDTH = (0.0, 0.05, 0.03, 0.01, 0.3, 0.0)
_NOISE_TERMS = (
  "command|clock",
  "base_ang_vel",
  "projected_gravity",
  "joint_pos",
  "joint_vel",
  "actions",
)
SLEW_RATE = 5.0  # rad/s, the real driver's setpoint limit (SlewJointPositionAction)


def frame_slices() -> dict[str, slice]:
  out, start = {}, 0
  for name, n in FRAME_TERMS:
    out[name] = slice(start, start + n)
    start += n
  return out


FRAME = frame_slices()


def noise_vector() -> torch.Tensor:
  """Half-width of the sensor noise of each of the FRAME_DIM entries."""
  half = torch.zeros(FRAME_DIM)
  for name, width in zip(
    (
      "command",
      "base_ang_vel",
      "projected_gravity",
      "joint_pos",
      "joint_vel",
      "actions",
    ),
    NOISE_HALF_WIDTH,
    strict=True,
  ):
    half[FRAME[name]] = width
  return half


@dataclass
class Hand:
  """The hand's constants as the action term applies them (all on one device)."""

  default: torch.Tensor  # [16] stance joint positions (rad)
  scale: torch.Tensor  # [16] rad per unit of action
  lo: torch.Tensor  # [16] action target limits (rad)
  hi: torch.Tensor
  soft_lo: torch.Tensor  # [16] soft joint limits (rad)
  soft_hi: torch.Tensor
  dt: float  # control step (s)

  @staticmethod
  def from_env(env: ManagerBasedRlEnv) -> Hand:
    term = env.action_manager.get_term("joint_pos")
    robot = env.scene["robot"]
    limits = robot.data.soft_joint_pos_limits[0]
    clip = term._clip.reshape(-1, N_JOINTS, 2)[0]
    default = torch.as_tensor(term._offset).reshape(-1, N_JOINTS)[0].clone()
    scale = torch.as_tensor(term._scale, dtype=default.dtype, device=default.device)
    scale = (
      scale.reshape(-1)[0].expand(N_JOINTS).clone()
      if scale.numel() == 1
      else scale.reshape(-1, N_JOINTS)[0].clone()
    )
    return Hand(
      default=default,
      scale=scale,
      lo=clip[:, 0].clone(),
      hi=clip[:, 1].clone(),
      soft_lo=limits[:, 0].clone(),
      soft_hi=limits[:, 1].clone(),
      dt=float(env.step_dt),
    )

  def to(self, device: str) -> Hand:
    return Hand(
      **{
        k: (v.to(device) if torch.is_tensor(v) else v) for k, v in self.__dict__.items()
      }
    )

  def target(self, action: torch.Tensor) -> torch.Tensor:
    """The joint target an action asks for (rad), inside the limits."""
    return torch.clamp(self.default + self.scale * action, self.lo, self.hi)

  def next_setpoint(self, setpoint: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """The servo setpoint after a control step: it moves towards the target, at most
    SLEW_RATE (exact: the simulator moves it at that rate every physics substep)."""
    step = SLEW_RATE * self.dt
    return setpoint + torch.clamp(self.target(action) - setpoint, -step, step)


def read_state(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The state of every env now, shape [B, STATE_DIM]."""
  data = env.scene["robot"].data
  term = env.action_manager.get_term("joint_pos")
  # After a reset the setpoint is the joints' position (the driver's rule).
  setpoint = torch.where(term._fresh[:, None], data.joint_pos, term.setpoint)
  height = data.root_link_pos_w[:, 2:3] - env.scene.env_origins[:, 2:3]
  return torch.cat(
    [
      data.joint_pos,
      data.joint_vel,
      setpoint,
      data.projected_gravity_b,
      height,
      data.root_link_lin_vel_b,
      data.root_link_ang_vel_b,
    ],
    dim=-1,
  )


def tilt(state: torch.Tensor) -> torch.Tensor:
  """The palm's angle from upright (rad)."""
  return torch.acos(torch.clamp(-state[..., G][..., 2], -1.0, 1.0))


def heading_velocity(state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Palm velocity in the heading frame (yaw removed): ([B, 2] forward and left, m/s)
  and the turn rate about the vertical (rad/s), from the state alone.

  With R = Rz(yaw) Ry(p) Rx(r) the body "up" is u = (-sin p, sin r cos p, cos r cos p),
  so the tilt part Ry(p) Rx(r) follows from gravity, and the turn rate is u . w."""
  g = state[..., G]
  v, w = state[..., V], state[..., W]
  eps = 1e-6
  sin_p = torch.clamp(g[..., 0], -1.0 + eps, 1.0 - eps)
  cos_p = torch.sqrt(1.0 - sin_p**2)
  norm = torch.sqrt(g[..., 1] ** 2 + g[..., 2] ** 2 + eps)
  sin_r, cos_r = -g[..., 1] / norm, -g[..., 2] / norm
  y1 = cos_r * v[..., 1] - sin_r * v[..., 2]
  z1 = sin_r * v[..., 1] + cos_r * v[..., 2]
  x2 = cos_p * v[..., 0] + sin_p * z1
  return torch.stack([x2, y1], dim=-1), -(g * w).sum(-1)


def frame(
  state: torch.Tensor,
  last_action: torch.Tensor,
  command: torch.Tensor,
  clock: torch.Tensor,
  hand: Hand,
) -> torch.Tensor:
  """One control step of the actor's sensors, noise-free, shape [B, FRAME_DIM]."""
  return torch.cat(
    [
      command,
      clock,
      state[..., W],
      state[..., G],
      state[..., Q] - hand.default,
      state[..., QD],
      last_action,
    ],
    dim=-1,
  )


def add_noise(frames: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
  """Uniform sensor noise on frames [..., FRAME_DIM] (the sensors' terms only)."""
  half = noise_vector().to(frames.device) * scale
  return frames + (torch.rand_like(frames) * 2.0 - 1.0) * half


def actor_input(window: torch.Tensor) -> torch.Tensor:
  """[B, HISTORY, FRAME_DIM] (oldest first) -> [B, HISTORY * FRAME_DIM], term after term
  as mjlab flattens the student's history (and as real/policy.py builds it)."""
  return torch.cat([window[:, :, s].flatten(1) for s in FRAME.values()], dim=-1)


##
# Reward and fall.
##


@dataclass
class RewardCfg:
  """Weights are per second (multiplied by the control step), as mjlab's rewards."""

  lin_weight: float = 3.0  # the horizontal velocity, std KEYS_LIN_STD
  lin_std: float = 0.02  # m/s
  yaw_weight: float = 1.0
  yaw_std: float = 0.25  # rad/s
  upright_weight: float = 1.0
  upright_std: float = 0.25  # rad
  height_weight: float = 0.5
  height_min: float = 0.115  # m, the stance's palm height is 0.122-0.139
  height_std: float = 0.04
  action_rate_weight: float = -0.1
  joint_limit_weight: float = -10.0
  # On rollouts that follow the clip (the command is its plan): how close the joints and
  # the palm's tilt are to the clip's. Keeps the gait's shape, as distilling did.
  mimic_joint_weight: float = 1.5
  mimic_joint_std: float = 0.1  # rad (rms over the joints)
  mimic_gravity_weight: float = 0.5
  mimic_gravity_std: float = 0.15
  # The fall: the sim's termination and the world model's soft one.
  fall_tilt: float = 0.5  # rad
  fall_height: float = 0.09  # m
  soft_tilt: float = 0.05
  soft_height: float = 0.005

  def max_step_reward(self) -> float:
    positive = (
      self.lin_weight
      + self.yaw_weight
      + self.upright_weight
      + self.height_weight
      + self.mimic_joint_weight
      + self.mimic_gravity_weight
    )
    return positive * 0.02


def reward(
  state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  command: torch.Tensor,
  ref_q: torch.Tensor,
  ref_g: torch.Tensor,
  mimic: torch.Tensor,
  cfg: RewardCfg,
  hand: Hand,
) -> torch.Tensor:
  """The reward of arriving at ``state`` with ``action``, shape [B].

  ``ref_q`` [B, 16] / ``ref_g`` [B, 3]: the clip's joints and "down" now; they count
  only where ``mimic`` [B] is 1 (the rollout follows the clip)."""
  lin, yaw = heading_velocity(state)
  lin_err = ((lin - command[..., :2]) ** 2).sum(-1)
  yaw_err = (yaw - command[..., 2]) ** 2
  shortfall = torch.clamp(cfg.height_min - state[..., Z][..., 0], min=0.0)
  q = state[..., Q]
  over = torch.clamp(hand.soft_lo - q, min=0.0) + torch.clamp(q - hand.soft_hi, min=0.0)
  joint_ms = ((q - ref_q) ** 2).mean(-1)
  gravity_err = ((state[..., G] - ref_g) ** 2).sum(-1)
  total = (
    cfg.lin_weight * torch.exp(-lin_err / cfg.lin_std**2)
    + cfg.yaw_weight * torch.exp(-yaw_err / cfg.yaw_std**2)
    + cfg.upright_weight * torch.exp(-((tilt(state) / cfg.upright_std) ** 2))
    + cfg.height_weight * torch.exp(-((shortfall / cfg.height_std) ** 2))
    + mimic * cfg.mimic_joint_weight * torch.exp(-joint_ms / cfg.mimic_joint_std**2)
    + mimic
    * cfg.mimic_gravity_weight
    * torch.exp(-gravity_err / cfg.mimic_gravity_std**2)
    + cfg.action_rate_weight * ((action - last_action) ** 2).sum(-1)
    + cfg.joint_limit_weight * over.sum(-1)
  )
  return hand.dt * total


def fall_probability(state: torch.Tensor, cfg: RewardCfg) -> torch.Tensor:
  """The world model's soft termination, shape [B]: a sigmoid of the simulator's two
  fall rules (palm tilt past ``fall_tilt``, palm below ``fall_height``)."""
  by_tilt = torch.sigmoid((tilt(state) - cfg.fall_tilt) / cfg.soft_tilt)
  by_height = torch.sigmoid((cfg.fall_height - state[..., Z][..., 0]) / cfg.soft_height)
  return 1.0 - (1.0 - by_tilt) * (1.0 - by_height)


@dataclass
class Scales:
  """Nominal sizes used to weigh the world model's errors (Bryson's rule), per channel
  group; set from the first data (``calibrate``) so every group counts alike."""

  values: dict[str, float] = field(default_factory=dict)


def tilt_from_g(g: torch.Tensor) -> torch.Tensor:
  return torch.acos(torch.clamp(-g[..., 2], -1.0, 1.0))


assert math.isclose(sum(n for _, n in FRAME_TERMS), FRAME_DIM)
