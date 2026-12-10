"""Where does each benchmark policy earn or lose reward, and how does it act?

Roll the deterministic policy of a checkpoint out in the training simulator (same
setup as ``critic_diag.py``: nominal hand, half the hands on the clip, half on random
keyboard commands, no timeouts) and report, per second: every term of the training
reward (``wm.state.reward``), split by clip half and keyboard half; and action
statistics: the share of joint targets within 3 % of the tanh bound (TD3, SAC and the
Fast recipes), the mean step-to-step change of the action and the amplitude of the
action over time (std per joint over the rollout, mean over joints and hands).

  uv run python scripts/policy_terms_diag.py --algo td3 \
    --ckpt outputs/critic_diag/ckpt/td3_model_66337.pt --out outputs/policy_terms
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import torch

_spec = importlib.util.spec_from_file_location(
  "critic_diag", Path(__file__).with_name("critic_diag.py")
)
critic_diag = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(critic_diag)


def terms(state, action, last, command, ref_q, ref_g, mimic, cfg, hand) -> dict:
  """The terms of ``wm.state.reward`` (per second, before the fall rule), each [B]."""
  from walking_leap.wm import state as st

  lin, yaw = st.heading_velocity(state)
  lin_err = ((lin - command[..., :2]) ** 2).sum(-1)
  yaw_err = (yaw - command[..., 2]) ** 2
  shortfall = torch.clamp(cfg.height_min - state[..., st.Z][..., 0], min=0.0)
  q = state[..., st.Q]
  over = torch.clamp(hand.soft_lo - q, min=0.0) + torch.clamp(q - hand.soft_hi, min=0.0)
  joint_ms = ((q - ref_q) ** 2).mean(-1)
  gravity_err = ((state[..., st.G] - ref_g) ** 2).sum(-1)
  return {
    "velocity": cfg.lin_weight * torch.exp(-lin_err / cfg.lin_std**2),
    "turn_rate": cfg.yaw_weight * torch.exp(-yaw_err / cfg.yaw_std**2),
    "upright": cfg.upright_weight * torch.exp(-((st.tilt(state) / cfg.upright_std) ** 2)),
    "height": cfg.height_weight * torch.exp(-((shortfall / cfg.height_std) ** 2)),
    "clip_joints": mimic * cfg.mimic_joint_weight
    * torch.exp(-joint_ms / cfg.mimic_joint_std**2),
    "clip_gravity": mimic * cfg.mimic_gravity_weight
    * torch.exp(-gravity_err / cfg.mimic_gravity_std**2),
    "action_rate": cfg.action_rate_weight * ((action - last) ** 2).sum(-1),
    "joint_limit": cfg.joint_limit_weight * over.sum(-1),
  }


@torch.no_grad()
def main() -> None:
  p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  p.add_argument("--algo", required=True,
                 choices=("td3", "sac", "fasttd3", "fastsac", "ppo", "supermimic"))
  p.add_argument("--ckpt", type=Path, required=True)
  p.add_argument("--envs", type=int, default=1024)
  p.add_argument("--steps", type=int, default=700)
  p.add_argument("--skip", type=int, default=100)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--out", type=Path, default=Path("outputs/policy_terms"))
  p.add_argument("--device", default="cuda:0")
  a = p.parse_args()
  a.out.mkdir(parents=True, exist_ok=True)
  torch.manual_seed(a.seed)
  from walking_leap.wm import state as st

  tr, cfg, ckpt = critic_diag.build(a.algo, a.ckpt, a.envs, a.device, a.out)
  bound = getattr(tr.actor, "bound", None)
  if bound is None:
    bound = getattr(tr.actor, "scale", None)
  sums: dict[str, torch.Tensor] = {}
  acts, sat, dact, falls = [], [], [], 0.0
  n_mimic = tr.n_mimic
  for t in range(a.steps):
    tr._push_frame()
    last = tr.last_action
    act = tr.actor(tr.ring)
    _, _, terminated, truncated, _ = tr.env.step(act)
    done = terminated | truncated
    new_frames = tr.motion.time_steps.clone()
    jumped = (new_frames != tr.frame_idx + 1) & ~done
    broken = done | jumped
    tr.keys.reset(torch.nonzero(done[n_mimic:]).squeeze(-1))
    tr.state = st.read_state(tr.env)
    tr.command, tr.clock, tr.ref_q, tr.ref_g, tr.mimic = tr._goals()
    tr.frame_idx = new_frames
    tr.ep_step = torch.where(broken, torch.zeros_like(tr.ep_step), tr.ep_step + 1)
    tr.last_action = torch.where(broken[:, None], torch.zeros_like(act), act)
    tr._first = broken
    if t < a.skip:
      continue
    falls += float(terminated.float().sum())
    ok = (~terminated).float()
    tm = terms(tr.state, act, last, tr.command, tr.ref_q, tr.ref_g, tr.mimic,
               cfg.reward, tr.hand)
    for k, v in tm.items():
      sums[k] = sums.get(k, 0) + v * ok
    acts.append(act.clone())
    dact.append((act - last).abs().mean(-1))
    if bound is not None:
      sat.append(((act.abs() / bound) > 0.97).float().mean(-1))
  T = a.steps - a.skip
  res = {"algo": a.algo, "iteration": int(ckpt.get("iteration", -1)), "envs": a.envs,
         "steps": a.steps, "skip": a.skip, "falls_per_hand": falls / a.envs}
  for half, sl in (("clip_half", slice(0, n_mimic)), ("keyboard_half", slice(n_mimic, None)),
                   ("all", slice(None))):
    d = {k: float((v[sl] / T).mean()) for k, v in sums.items()}
    d["total"] = sum(d.values())
    res[half] = d
  A = torch.stack(acts)  # [T, n, 16]
  res["action_amplitude_rad"] = float(A.std(0).mean())
  res["action_step_change_rad"] = float(torch.stack(dact).mean())
  res["saturated_share"] = float(torch.stack(sat).mean()) if sat else None
  path = a.out / f"{a.algo}_{res['iteration']}.json"
  path.write_text(json.dumps(res, indent=1))
  print(json.dumps(res, indent=1))


if __name__ == "__main__":
  main()
