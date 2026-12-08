"""Generate the aggressive forward and measured 95-degree fast turns (CPU only).

  uv run python scripts/generate_gait_demos.py --out outputs/gait_demos

All clips, diagnostics and reports go under --out, never assets/ or real/.
The nominal hand and 5 rad/s target slew are the existing fast-v0 ones.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
from gait_clips import play, random_hand

from walking_leap import clips, gait


@dataclass(frozen=True)
class DemoCfg:
  turn_degrees: float = 95.0
  turn_cycles: int = 18
  aggressive_cycles: int = 32
  duration_s: float = 16.0
  check_cycles: int = 4
  hands: int = 45
  seed: int = 0
  max_tilt_deg: float = 40.0
  min_height_m: float = 0.09
  max_saturation_s: float = 1.5
  max_penetration_m: float = 0.001

  def __post_init__(self) -> None:
    if (
      self.hands < 0
      or self.seed < 0
      or min(self.turn_cycles, self.aggressive_cycles, self.check_cycles) < 1
    ):
      raise ValueError("hands must be non-negative and cycle counts positive")
    bounds = (
      self.turn_degrees,
      self.duration_s,
      self.max_tilt_deg,
      self.min_height_m,
      self.max_saturation_s,
      self.max_penetration_m,
    )
    if not np.isfinite(bounds).all() or min(bounds) <= 0:
      raise ValueError("durations, angles and physical bounds must be positive")


def heading(quaternions: np.ndarray) -> np.ndarray:
  """Unwrapped palm yaw about world +z, rad; quaternions are (w, x, y, z)."""
  w, x, y, z = quaternions.T
  return np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def check_motion(motion: clips.Motion, start: int, cfg: DemoCfg) -> dict:
  """Measured signed yaw (degrees), palm height (m), tilt (degrees) and duration."""
  q = motion.qpos
  yaw = heading(q[:, 3:7])
  w, x, y, z = q[:, 3:7].T
  tilt = np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
  result = {
    "frames": len(q),
    "duration_s": len(q) * gait.KEYFRAME_S,
    "turn_deg": float(np.degrees(yaw[-1] - yaw[start])),
    "max_tilt_deg": float(tilt.max()),
    "min_height_m": float(q[:, 2].min()),
  }
  if (
    not np.isfinite(q).all()
    or result["max_tilt_deg"] >= cfg.max_tilt_deg
    or result["min_height_m"] <= cfg.min_height_m
  ):
    raise RuntimeError(f"Invalid nominal reference: {result}")
  return result


def quality(model: mujoco.MjModel, targets: np.ndarray, settle_s: float = 0.5) -> dict:
  """Substep contact gaps (s), penetration (m), power (W), saturation streak (s).

  Plain CPU MuJoCo is intentional: these counters resolve contact events at the
  physics timestep, rather than at the 50 Hz observation rate or through Warp.
  """
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, model.key("init_state").id)
  data.qpos[7:], data.ctrl[:] = targets[0], targets[0]
  mujoco.mj_forward(model, data)
  for _ in range(round(settle_s / model.opt.timestep)):
    mujoco.mj_step(model, data)
  floor = model.geom("floor").id
  air = max_air = power = max_cap = depth = 0.0
  airborne = count = 0
  cap = np.zeros(model.nu)
  for target in targets:
    data.ctrl[:] = target
    for _ in range(round(gait.KEYFRAME_S / model.opt.timestep)):
      mujoco.mj_step(model, data)
      count += 1
      contacts = [c for c in data.contact[: data.ncon] if floor in (c.geom1, c.geom2)]
      if contacts:
        air = 0.0
        depth = max(depth, max(-float(c.dist) for c in contacts))
      else:
        air += model.opt.timestep
        airborne += 1
        max_air = max(max_air, air)
      power += float(np.abs(data.actuator_force * data.qvel[6:]).sum())
      at_cap = np.abs(data.actuator_force) >= 0.94 * model.actuator_forcerange[:, 1]
      cap = np.where(at_cap, cap + model.opt.timestep, 0.0)
      max_cap = max(max_cap, float(cap.max()))
      if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
        raise RuntimeError("Non-finite state in substep diagnostics")
  warnings = {
    mujoco.mjtWarning(i).name: int(w.number)
    for i, w in enumerate(data.warning)
    if w.number
  }
  return {
    "max_airborne_s": max_air,
    "airborne_fraction": airborne / count,
    "mean_abs_mechanical_power_W": power / count,
    "max_continuous_saturation_s": max_cap,
    "max_ground_penetration_m": depth,
    "warnings": warnings,
  }


def healthy(result: dict) -> bool:
  """No fall, palm contact or MuJoCo warning in a replay measurement."""
  return not result["fell"] and result["palm_touch_pct"] == 0 and not result["warnings"]


def generate(out: Path, cfg: DemoCfg) -> dict:
  """Regenerate all selected demos and a validation report, with nominal physics."""
  out.mkdir(parents=True, exist_ok=True)
  hand = clips.RealHand()
  report = {
    "config": asdict(cfg),
    "passed": False,
    "aggressive_crawler": gait.AGGRESSIVE_GAIT_CRAWLER,
    "fast_crawler": gait.FAST_GAIT_CRAWLER,
    "target_rate_rad_s": gait.FAST_GAIT_TARGET_RATE,
    "baseline_sha256": hashlib.sha256(
      (clips.CLIPS_DIR / "gait_smooth2.npz").read_bytes()
    ).hexdigest(),
    "git_commit": subprocess.run(
      ["git", "rev-parse", "HEAD"],
      capture_output=True,
      text=True,
      cwd=Path(__file__).resolve().parents[1],
    ).stdout.strip(),
    "git_dirty": bool(
      subprocess.run(
        ["git", "status", "--porcelain", "--", "src", "scripts"],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
      ).stdout.strip()
    ),
    "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "clips": {},
  }
  pending = []
  try:
    for command in ("forward", "turn_left", "turn_right"):
      targets, velocity, phase = gait.fast_targets(
        hand.model, [command] * cfg.turn_cycles
      )
      motion = clips.replay(command, hand, q=targets)
      if any(w.number for w in hand.data.warning):
        raise RuntimeError(f"MuJoCo warning while replaying {command}")
      start = int(np.flatnonzero(np.any(velocity != 0, axis=1))[0])
      end = len(targets)
      if command != "forward":
        sign = 1 if command == "turn_left" else -1
        yaw = heading(motion.qpos[:, 3:7])
        angle = sign * np.degrees(yaw - yaw[start])
        hits = np.flatnonzero(
          (angle >= cfg.turn_degrees) & (np.arange(len(angle)) >= start)
        )
        if not len(hits):
          raise RuntimeError(
            f"{command} did not reach {cfg.turn_degrees} measured degrees"
          )
        end = int(hits[0]) + 1
      motion = clips.Motion(
        command, motion.qpos[:end], motion.lifted[:end], motion.ik_error[:end]
      )
      result = check_motion(motion, start, cfg)
      result["replay"] = play(
        hand.model,
        targets[:end],
        active=np.any(velocity[:end] != 0, axis=1),
        target_rate=gait.FAST_GAIT_TARGET_RATE,
      )
      if not healthy(result["replay"]):
        raise RuntimeError(f"Invalid replay of {command}: {result}")
      name = f"gait_fast_v0_{command}.npz"
      report["clips"][name] = result
      pending.append((name, motion, targets[:end], velocity[:end], phase[:end]))
      print(name, json.dumps(result), flush=True)

    targets, velocity, phase = gait.aggressive_targets(
      hand.model, cfg.aggressive_cycles
    )
    end = round(cfg.duration_s / gait.KEYFRAME_S)
    if end > len(targets):
      raise ValueError(
        "duration exceeds generated targets; increase --aggressive-cycles"
      )
    targets, velocity, phase = targets[:end], velocity[:end], phase[:end]
    start = int(np.flatnonzero(np.any(velocity != 0, axis=1))[0])
    if start >= end - 1:
      raise ValueError("duration must include movement after startup")
    motion = clips.replay("gait_aggressive_v0_forward", hand, q=targets)
    if any(w.number for w in hand.data.warning):
      raise RuntimeError("MuJoCo warning during aggressive replay")
    result = check_motion(motion, start, cfg)
    result["replay"] = play(
      hand.model,
      targets,
      active=np.any(velocity != 0, axis=1),
      target_rate=gait.FAST_GAIT_TARGET_RATE,
    )
    result["quality"] = quality(hand.model, targets)
    if (
      not healthy(result["replay"])
      or result["quality"]["warnings"]
      or result["quality"]["max_continuous_saturation_s"] >= cfg.max_saturation_s
      or result["quality"]["max_ground_penetration_m"] >= cfg.max_penetration_m
    ):
      raise RuntimeError(f"Aggressive reference failed physical checks: {result}")
    name = "gait_aggressive_v0_forward.npz"
    report["clips"][name] = result
    pending.append((name, motion, targets, velocity, phase))

    short, labels, _ = gait.aggressive_targets(hand.model, cfg.check_cycles)
    active = np.any(labels != 0, axis=1)
    nominal = play(
      hand.model, short, active=active, target_rate=gait.FAST_GAIT_TARGET_RATE
    )
    runs = [
      play(
        random_hand(hand.model, np.random.default_rng(cfg.seed + 1 + i)),
        short,
        active=active,
        target_rate=gait.FAST_GAIT_TARGET_RATE,
      )
      for i in range(cfg.hands)
    ]
    report["aggressive_short"] = {
      "nominal": nominal,
      "random": runs,
      "standing": sum(not r["fell"] for r in runs),
    }
    if not all(healthy(r) for r in [nominal, *runs]):
      raise RuntimeError("Aggressive short model-variation check failed")
    for name, motion, targets, velocity, phase in pending:
      clips.save(
        motion,
        hand,
        out / name,
        extra={"joint_targets": targets, "command": velocity, "phase": phase},
      )
      report["clips"][name]["sha256"] = hashlib.sha256(
        (out / name).read_bytes()
      ).hexdigest()
    report["passed"] = True
    print(
      f"validated {len(pending)} clips; short check {cfg.hands}/{cfg.hands} model variants",
      flush=True,
    )
  except Exception as error:
    report["error"] = str(error)
    raise
  finally:
    (out / "validation.json").write_text(json.dumps(report, indent=2))
  return report


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--out", type=Path, default=Path("outputs/gait_demos"))
  for name, field in DemoCfg.__dataclass_fields__.items():
    default = field.default
    parser.add_argument(
      f"--{name.replace('_', '-')}", type=type(default), default=default
    )
  args = vars(parser.parse_args())
  out = args.pop("out")
  generate(out, DemoCfg(**args))


if __name__ == "__main__":
  main()
