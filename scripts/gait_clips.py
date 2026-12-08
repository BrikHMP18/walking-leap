"""Reference clips from the scripted crawl, tested on random simulated hands.

The crawl of scripted_gaits.py (``Crawler``, the thumb sliding along) becomes motion
clips for imitation, one per command: forward, back, left, right, turn left, turn
right, and stand (the targets held). Every cycle is planned from where the previous
one ends, so cycles chain in any order. The targets are played open loop at 50 Hz on
the real hand's model, as ``clips.replay`` plays the real clips; the palm follows
from physics. Before any clip is used for training, the same targets are played on
random simulated hands (ranges from docs/next_training.md), as the real crawl was.

  uv run python scripts/gait_clips.py               # write the clips, test 45 hands
  uv run python scripts/gait_clips.py --hands 10 --cycles 2
  uv run python scripts/gait_clips.py --fast --write-library
      preserve smooth2; validate fast v0 and write its separate reference

Writes outputs/clips/gait_<command>.npz (a first cycle in place that leaves the
stance, then ``--cycles`` of the command) and gait_mix.npz (a random sequence of
commands), all git-ignored, and prints the test.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import scripted_gaits as gaits

from walking_leap import clips, gait

ROOT = Path(__file__).parents[1]
COMMANDS = gait.GAIT_COMMANDS


def random_hand(model: mujoco.MjModel, rng: np.random.Generator) -> mujoco.MjModel:
  """The real hand's model with the ranges of docs/next_training.md: stiffness x0.7-1.1,
  torque cap x0.8-1.2, fingertip sliding friction 0.5-1.0 and torsion 0.001-0.005 m,
  other contacts' torsion 0.01-0.03 m, palm centre of mass +-8 mm. The floor's
  torsion is lowered to 0.001 m so that the fingertips' own value counts (MuJoCo
  takes the larger of the two geoms')."""
  m = copy.deepcopy(model)
  m.actuator_gainprm[:, 4] *= rng.uniform(0.7, 1.1, m.nu)  # position gain, V/rad
  m.actuator_forcerange *= rng.uniform(0.8, 1.2, (m.nu, 1))
  floor = m.geom("floor").id
  m.geom_friction[floor, 1] = 0.001
  for g in range(m.ngeom):
    if not m.geom_contype[g] or g == floor:
      continue
    if (m.geom(g).name or "").endswith("_tip"):
      m.geom_friction[g, 0] = rng.uniform(0.5, 1.0)
      m.geom_friction[g, 1] = rng.uniform(0.001, 0.005)
    else:
      m.geom_friction[g, 1] = rng.uniform(0.01, 0.03)
  m.body_ipos[m.body("palm").id] += rng.uniform(-0.008, 0.008, 3)
  return m


def play(
  model: mujoco.MjModel,
  keys: np.ndarray,
  settle_s: float = 0.5,
  active: np.ndarray | None = None,
  target_rate: float | None = None,
) -> dict:
  """Play the targets open loop from the folded-thumb stance (as ``clips.replay``);
  whether the hand stays up, how far it goes (start heading frame) and turns."""
  d = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, d, model.key("init_state").id)
  d.qpos[7:] = keys[0]
  d.ctrl[:] = keys[0]
  mujoco.mj_forward(model, d)
  for _ in range(round(settle_s / model.opt.timestep)):
    mujoco.mj_step(model, d)
  palm = model.body("palm").id
  start = d.xpos[palm][:2].copy()
  heading = d.xmat[palm].reshape(3, 3)[:2, 0]
  yaw0 = float(np.arctan2(heading[1], heading[0]))
  steps = round(gaits.KEYFRAME_S / model.opt.timestep)
  fell, palm_touch, n = False, 0, 0
  active_xy, active_yaw = [], []
  max_tilt, min_height, saturated = 0.0, float("inf"), 0.0
  setpoint = keys[0].copy()
  for frame, target in enumerate(keys):
    if target_rate is None:
      setpoint = target
    else:
      limit = target_rate * gaits.KEYFRAME_S
      setpoint = setpoint + np.clip(target - setpoint, -limit, limit)
    d.ctrl[:] = setpoint
    for _ in range(steps):
      mujoco.mj_step(model, d)
      n += 1
      palm_touch += "palm/other" in gaits.touching(model, d)
    upright = d.xmat[palm].reshape(3, 3)[2, 2]
    max_tilt = max(max_tilt, float(np.arccos(np.clip(upright, -1.0, 1.0))))
    min_height = min(min_height, float(d.xpos[palm, 2]))
    saturated += float(
      np.mean(np.abs(d.actuator_force) >= 0.94 * model.actuator_forcerange[:, 1])
    )
    if active is None or active[frame]:
      active_xy.append(d.xpos[palm, :2].copy())
      rot = d.xmat[palm].reshape(3, 3)
      active_yaw.append(float(np.arctan2(rot[1, 0], rot[0, 0])))
    if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
      raise RuntimeError("Non-finite MuJoCo state during gait replay")
    if upright < np.cos(np.radians(45.0)) or d.xpos[palm][2] < 0.06:
      fell = True
      break
  heading = d.xmat[palm].reshape(3, 3)[:2, 0]
  turned = np.degrees(np.arctan2(heading[1], heading[0]) - yaw0)
  c, s = np.cos(yaw0), np.sin(yaw0)
  moved = np.array([[c, s], [-s, c]]) @ (d.xpos[palm][:2] - start)
  if len(active_yaw) >= 2:
    yaw = np.unwrap(active_yaw)
    c, s = np.cos(yaw[0]), np.sin(yaw[0])
    delta = np.array([[c, s], [-s, c]]) @ (active_xy[-1] - active_xy[0])
    duration = (len(yaw) - 1) * gaits.KEYFRAME_S
    linear = 1e3 * delta / duration
    angular = float(np.degrees(yaw[-1] - yaw[0]) / duration)
  else:
    linear, angular = np.zeros(2), 0.0
  warnings = {
    mujoco.mjtWarning(i).name: int(w.number)
    for i, w in enumerate(d.warning)
    if w.number
  }
  return dict(
    fell=fell,
    forward_mm=1e3 * moved[0],
    left_mm=1e3 * moved[1],
    turned_deg=float((turned + 180.0) % 360.0 - 180.0),
    palm_touch_pct=100.0 * palm_touch / n,
    forward_mm_s=float(linear[0]),
    left_mm_s=float(linear[1]),
    yaw_deg_s=angular,
    max_tilt_deg=float(np.degrees(max_tilt)),
    min_height_m=min_height,
    saturation_fraction=saturated / (frame + 1),
    warnings=warnings,
  )


def validate_fast(args: argparse.Namespace) -> None:
  """Compare fast v0 with frozen smooth2 under identical model and slew limits."""
  out = args.out / "gait_fast_v0"
  out.mkdir(parents=True, exist_ok=True)
  baseline = clips.CLIPS_DIR / "gait_smooth2.npz"
  backup = out / baseline.name
  if not backup.exists():
    backup.write_bytes(baseline.read_bytes())
  if backup.read_bytes() != baseline.read_bytes():
    raise RuntimeError("Saved baseline differs; choose another --out to preserve it")
  hand = clips.RealHand()
  hands = [
    random_hand(hand.model, np.random.default_rng(args.seed + 1 + i))
    for i in range(args.hands)
  ]
  primary = [k for k in gait.FAST_GAIT_COMMANDS if k != "stand"]
  rng = np.random.default_rng(args.seed)
  sequences = {k: [k] * args.cycles for k in primary}
  sequences["mix"] = [str(rng.choice(primary + ["stand"])) for _ in range(args.mix)]
  report = {
    "baseline_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest(),
    "seed": args.seed,
    "cycles": args.cycles,
    "random_hands": args.hands,
    "target_rate_rad_s": gait.FAST_GAIT_TARGET_RATE,
    "crawler": gait.FAST_GAIT_CRAWLER,
    "commands": gait.FAST_GAIT_COMMANDS,
    "sequences": sequences,
    "results": {},
  }
  valid = True
  for key, commands in sequences.items():
    profiles = {}
    for profile in ("smooth2", "fast_v0"):
      if profile == "fast_v0":
        targets, velocity, phase = gait.fast_targets(hand.model, commands)
        motion = clips.replay(f"gait_fast_v0_{key}", hand, q=targets)
        clips.save(
          motion,
          hand,
          out / f"gait_fast_v0_{key}.npz",
          extra={"command": velocity, "phase": phase, "joint_targets": targets},
        )
      else:
        crawler = gait.Crawler(hand.model, thumb_drag=True, smooth=gait.SMOOTH_IK)
        targets, velocity, _ = gait.plan(
          crawler, commands, with_phase=True, table=gait.FAST_TURN_COMMANDS
        )
      active = np.any(velocity != 0, axis=1)
      nominal = play(
        hand.model, targets, active=active, target_rate=gait.FAST_GAIT_TARGET_RATE
      )
      runs = [
        play(m, targets, active=active, target_rate=gait.FAST_GAIT_TARGET_RATE)
        for m in hands
      ]
      profiles[profile] = {"nominal": nominal, "random": runs}
      print(
        f"{key:11s} {profile:8s} forward {nominal['forward_mm_s']:+6.1f} mm/s, "
        f"turn {nominal['yaw_deg_s']:+5.1f} deg/s, "
        f"tilt {nominal['max_tilt_deg']:.1f} deg, "
        f"standing {sum(not r['fell'] for r in runs)}/{len(runs)}, "
        f"warnings {sum(bool(r['warnings']) for r in [nominal, *runs])}",
        flush=True,
      )
      if profile == "fast_v0":
        valid &= all(
          not r["fell"] and not r["warnings"] and r["palm_touch_pct"] == 0
          for r in [nominal, *runs]
        )
    if key in primary:
      metric = "forward_mm_s" if key == "forward" else "yaw_deg_s"
      sign = -1 if key == "turn_right" else 1
      valid &= (
        sign * profiles["fast_v0"]["nominal"][metric]
        > sign * profiles["smooth2"]["nominal"][metric]
        > 0
      )
    report["results"][key] = profiles
  report["passed"] = bool(valid)
  (out / "validation.json").write_text(json.dumps(report, indent=2))
  if not valid:
    raise RuntimeError(
      f"Fast gait validation failed; inspect {out / 'validation.json'}"
    )
  if args.write_library:
    clips.fast_gait_motion(hand)
  print(f"validated fast v0; report: {out / 'validation.json'}", flush=True)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--hands", type=int, default=45)
  parser.add_argument("--cycles", type=int, default=3)
  parser.add_argument("--mix", type=int, default=12, help="commands in gait_mix")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "clips")
  parser.add_argument(
    "--smooth", action="store_true", help="plan with gait.SMOOTH_IK (gait_smooth.npz)"
  )
  parser.add_argument(
    "--fast-turns", action="store_true", help="gait.FAST_TURN_COMMANDS (gait_smooth2)"
  )
  parser.add_argument(
    "--fast", action="store_true", help="separate fast-v0 forward and turns"
  )
  parser.add_argument(
    "--write-library", action="store_true", help="with --fast: write gait_fast_v0.npz"
  )
  args = parser.parse_args()
  if args.hands < 0 or args.cycles < 1 or args.mix < 1:
    parser.error("--hands must be non-negative; --cycles and --mix must be positive")
  if args.write_library and not args.fast:
    parser.error("--write-library requires --fast")
  if args.fast and (args.smooth or args.fast_turns):
    parser.error("--fast is a separate profile; omit --smooth and --fast-turns")
  if args.fast:
    validate_fast(args)
    return

  hand = clips.RealHand()
  smooth = gait.SMOOTH_IK if args.smooth else 0.0
  crawler = gait.Crawler(gaits.build(), thumb_drag=True, smooth=smooth)
  rng = np.random.default_rng(args.seed)
  sequences = {name: [name] * args.cycles for name in COMMANDS}
  mix = [str(rng.choice(list(COMMANDS))) for _ in range(args.mix)]
  sequences["mix"] = mix
  print("mix:", ", ".join(mix))
  hands = [
    random_hand(hand.model, np.random.default_rng(args.seed + 1 + i))
    for i in range(args.hands)
  ]

  print(
    f"{'clip':11s} {'s':>5s} | nominal: fwd mm, left mm, turn deg | "
    f"{args.hands} random hands: standing, fwd mm, left mm, turn deg | fastest joint"
  )
  for name, commands in sequences.items():
    table = gait.FAST_TURN_COMMANDS if args.fast_turns else None
    keys, velocity, phase = gait.plan(crawler, commands, with_phase=True, table=table)
    motion = clips.replay(f"gait_{name}", hand, q=keys)
    # The planned velocity too: a velocity student reads it as its command.
    clips.save(
      motion,
      hand,
      args.out / f"gait_{name}.npz",
      extra={"command": velocity, "phase": phase},
    )
    nominal = play(hand.model, keys)
    runs = [play(m, keys) for m in hands]
    up = [r for r in runs if not r["fell"]]

    def span(key, runs=up):
      values = [r[key] for r in runs]
      return f"{min(values):+.0f}..{max(values):+.0f}" if values else "-"

    print(
      f"{name:11s} {len(keys) * gaits.KEYFRAME_S:5.1f} | "
      f"{'FELL ' if nominal['fell'] else ''}{nominal['forward_mm']:+5.0f} "
      f"{nominal['left_mm']:+5.0f} {nominal['turned_deg']:+5.0f} | "
      f"{len(up):2d}/{len(runs)} {span('forward_mm'):>10s} {span('left_mm'):>10s} "
      f"{span('turned_deg'):>9s} | {np.abs(np.diff(keys, axis=0)).max() * 50:4.1f} rad/s"
    )
  print(f"wrote {args.out}/gait_*.npz")


if __name__ == "__main__":
  main()
