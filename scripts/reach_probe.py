"""Does the policy ask for joint targets the servo cannot reach in one step, and what
does the critic say about them?

The servo setpoint moves at most SLEW_RATE * dt (0.1 rad) per control step, so two
actions whose targets are both beyond that window on the same side give the same next
state: the true action value is flat there (apart from the small action-rate penalty).
For a checkpoint this rolls the deterministic policy out (as ``critic_diag.py``) and
reports: the share of joint-steps whose target is beyond the reachable window; and,
for TD3, SAC and the Fast recipes, the critic's change when the action is replaced by
the reachable action with the same effect, and the size and direction of dQ/da on
unreachable against reachable joints.

  uv run python scripts/reach_probe.py --algo td3 --ckpt outputs/critic_diag/ckpt/td3_model_66337.pt
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import torch
import torch.nn.functional as F

_spec = importlib.util.spec_from_file_location(
  "critic_diag", Path(__file__).with_name("critic_diag.py")
)
critic_diag = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(critic_diag)


def q_value(algo, tr, feats, last, act):
  if algo == "td3":
    return tr.q.Q1(feats, act).reshape(-1)
  if algo == "sac":
    q1, q2 = tr.q(feats, act)
    return torch.min(q1, q2).reshape(-1)
  logits = tr.q(torch.cat([feats, last], dim=-1), act)
  vals = torch.stack([tr.q.get_value(F.softmax(x, dim=-1)) for x in logits])
  return vals.min(0).values if algo == "fasttd3" else vals.mean(0)


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  p.add_argument("--algo", required=True,
                 choices=("td3", "sac", "fasttd3", "fastsac", "ppo", "supermimic"))
  p.add_argument("--ckpt", type=Path, required=True)
  p.add_argument("--envs", type=int, default=1024)
  p.add_argument("--steps", type=int, default=400)
  p.add_argument("--skip", type=int, default=100)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--out", type=Path, default=Path("outputs/reach_probe"))
  p.add_argument("--device", default="cuda:0")
  a = p.parse_args()
  a.out.mkdir(parents=True, exist_ok=True)
  torch.manual_seed(a.seed)
  from walking_leap.wm import state as st
  from walking_leap.wm.model import Critic

  with torch.no_grad():
    tr, cfg, ckpt = critic_diag.build(a.algo, a.ckpt, a.envs, a.device, a.out)
  hand = tr.hand
  step = st.SLEW_RATE * hand.dt
  has_q = a.algo in ("td3", "sac", "fasttd3", "fastsac")
  acc = {k: [] for k in ("beyond", "excess", "dq", "qstd", "g_out", "g_in", "outward")}
  for t in range(a.steps):
    with torch.no_grad():
      tr._push_frame()
      last = tr.last_action
      act = tr.actor(tr.ring)
      sp = tr.state[..., st.SP]
      gap = hand.target(act) - sp
      beyond = gap.abs() > step * 1.001
      feats = Critic.features(tr.state, tr.command, tr.clock, tr.mimic)
    if t >= a.skip:
      acc["beyond"].append(beyond.float().mean())
      acc["excess"].append((gap.abs() / step)[beyond].mean() if beyond.any() else gap.new_zeros(()))
      if has_q:
        reach_t = sp + torch.clamp(gap, -step, step)
        reach = (reach_t - hand.default) / hand.scale  # same next setpoint as ``act``
        x = act.clone().requires_grad_(True)
        q = q_value(a.algo, tr, feats, last, x)
        (g,) = torch.autograd.grad(q.sum(), x)
        with torch.no_grad():
          q_reach = q_value(a.algo, tr, feats, last, reach)
          acc["dq"].append((q.detach() - q_reach).abs().mean())
          acc["qstd"].append(q.detach().std())
          ga = g.abs() * hand.scale  # per rad
          acc["g_out"].append(ga[beyond].mean() if beyond.any() else ga.new_zeros(()))
          acc["g_in"].append(ga[~beyond].mean() if (~beyond).any() else ga.new_zeros(()))
          # does the critic's slope push an unreachable target further from the setpoint?
          acc["outward"].append(((g * gap) > 0)[beyond].float().mean()
                                if beyond.any() else ga.new_zeros(()))
    with torch.no_grad():
      _, _, terminated, truncated, _ = tr.env.step(act)
      done = terminated | truncated
      new_frames = tr.motion.time_steps.clone()
      jumped = (new_frames != tr.frame_idx + 1) & ~done
      broken = done | jumped
      tr.keys.reset(torch.nonzero(done[tr.n_mimic:]).squeeze(-1))
      tr.state = st.read_state(tr.env)
      tr.command, tr.clock, tr.ref_q, tr.ref_g, tr.mimic = tr._goals()
      tr.frame_idx = new_frames
      tr.ep_step = torch.where(broken, torch.zeros_like(tr.ep_step), tr.ep_step + 1)
      tr.last_action = torch.where(broken[:, None], torch.zeros_like(act), act)
      tr._first = broken
  res = {"algo": a.algo, "iteration": int(ckpt.get("iteration", -1)),
         "reach_rad_per_step": step,
         "beyond_reach_share": float(torch.stack(acc["beyond"]).mean()),
         "beyond_reach_excess_x": float(torch.stack(acc["excess"]).mean())}
  if has_q:
    res.update({
      "q_change_vs_reachable_action": float(torch.stack(acc["dq"]).mean()),
      "q_std_across_hands": float(torch.stack(acc["qstd"]).mean()),
      "abs_dq_da_unreachable_per_rad": float(torch.stack(acc["g_out"]).mean()),
      "abs_dq_da_reachable_per_rad": float(torch.stack(acc["g_in"]).mean()),
      "slope_pushes_outward_share": float(torch.stack(acc["outward"]).mean()),
    })
  (a.out / f"{a.algo}_{res['iteration']}.json").write_text(json.dumps(res, indent=1))
  print(json.dumps(res))


if __name__ == "__main__":
  main()
