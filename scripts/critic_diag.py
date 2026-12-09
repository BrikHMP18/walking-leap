"""Critic diagnostic for the benchmark runs: does each run's value estimate match the
return its own policy actually gets in the simulator?

For a checkpoint, roll its policy out in the training simulator (nominal hand, half
the hands on the clip and half on random keyboard commands, sensor noise as in
training) with the action rule the critic was trained for: deterministic for TD3,
FastTD3 and SuperMimic, sampled for SAC, FastSAC (with the entropy bonus in the return)
and PPO. At every step record the critic's prediction for the state and action taken
(TD3: Q1, the value its actor ascends; SAC: min of the twins; FastTD3: the smaller of
the two expected values; FastSAC: their mean; PPO and SuperMimic: V of the state) and
the reward the training code uses (``wm.state.reward``, zero on a fall). The
discounted return from each step is computed backwards over the rollout, with the
run's own discount. Timeouts are switched off, as training does not bootstrap across
them; starts whose return would cross a jump of the clip are dropped (training leaves
those transitions out too). With 700 steps and starts in [100, 300) the unseen tail
weighs at most gamma^400 (0.018 at 0.99).

Output: one JSON per checkpoint with the bias (critic minus return), the correlation
across (hand, start) samples and across hands, and the same split by clip half and by
command.

  uv run python scripts/critic_diag.py --algo td3 \
    --ckpt outputs/critic_diag/ckpt/td3_model_66337.pt --out outputs/critic_diag
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

import torch


def build(algo: str, ckpt_path: Path, envs: int, device: str, out: Path):
  import walking_leap.motion_cfg as mc

  mc.WM_EPISODE_S = 1e6  # no timeouts in the diagnostic rollouts
  from walking_leap.wm import state as st
  from walking_leap.wm.commands import KeyCommandsCfg

  ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
  saved = ckpt["cfg"]
  if algo in ("td3", "sac", "fasttd3", "fastsac"):
    from walking_leap.mf.offpolicy import OffPolicyCfg as Cfg
    from walking_leap.mf.offpolicy import OffPolicyTrainer as Tr
  elif algo == "ppo":
    from walking_leap.mf.ppo import PPOCfg as Cfg
    from walking_leap.mf.ppo import PPOTrainer as Tr
  else:
    from walking_leap.wm.trainer import TrainCfg as Cfg
    from walking_leap.wm.trainer import Trainer as Tr
  names = {f.name for f in dataclasses.fields(Cfg)}
  kw = {k: v for k, v in saved.items() if k in names and k not in ("reward", "keys")}
  kw["reward"] = st.RewardCfg(**saved["reward"])
  kw["keys"] = KeyCommandsCfg(**saved["keys"])
  kw["num_envs"] = envs
  kw["buffer_len"] = 2
  cfg = Cfg(**kw)
  tr = Tr(cfg, device, out)
  if algo in ("td3", "sac", "fasttd3", "fastsac"):
    tr.actor.load_state_dict(ckpt["actor"])
    tr.q.load_state_dict(ckpt["q"])
    if ckpt.get("log_alpha") is not None:
      tr.log_alpha = ckpt["log_alpha"].to(device).reshape(-1)[0]
  elif algo == "ppo":
    tr.actor.load_state_dict(ckpt["actor"])
    tr.critic.load_state_dict(ckpt["critic"])
    tr.log_std.data.copy_(ckpt["log_std"].to(device))
  else:
    tr.load(ckpt_path)
  tr.iteration = 10**9  # normalizers frozen (they are not updated here anyway)
  return tr, cfg, ckpt


@torch.no_grad()
def rollout(algo: str, tr, cfg, steps: int) -> dict[str, torch.Tensor]:
  import torch.nn.functional as F

  from walking_leap.wm import state as st
  from walking_leap.wm.model import Critic

  n = cfg.num_envs
  rec = {k: [] for k in ("pred", "reward", "term", "jump", "logp", "cmd", "mimic")}
  std = tr.log_std.exp() if algo == "ppo" else None
  for _ in range(steps):
    tr._push_frame()
    feats = Critic.features(tr.state, tr.command, tr.clock, tr.mimic)
    last = tr.last_action
    logp = torch.zeros(n, device=tr.device)
    if algo in ("td3", "fasttd3", "supermimic"):
      act = clean = tr.actor(tr.ring)
    elif algo == "sac":
      act, lp = tr.actor.sample(tr.ring)
      clean, logp = tr.actor(tr.ring), lp.reshape(-1)
    elif algo == "fastsac":
      act, lp = tr.actor.sample_scaled(tr.ring)
      clean, logp = tr.actor(tr.ring), lp.reshape(-1)
    else:  # ppo
      clean = tr.actor(tr.ring)
      act = clean + std * torch.randn_like(clean)
    if algo == "td3":
      pred = tr.q.Q1(feats, act).reshape(-1)
    elif algo == "sac":
      q1, q2 = tr.q(feats, act)
      pred = torch.min(q1, q2).reshape(-1)
    elif algo in ("fasttd3", "fastsac"):
      logits = tr.q(torch.cat([feats, last], dim=-1), act)
      vals = torch.stack([tr.q.get_value(F.softmax(x, dim=-1)) for x in logits])
      pred = vals.min(0).values if algo == "fasttd3" else vals.mean(0)
    else:
      pred = tr.critic(feats).reshape(-1)
    rec["cmd"].append(tr.command.clone())
    rec["mimic"].append(tr.mimic.clone())
    _, _, terminated, truncated, _ = tr.env.step(act)
    done = terminated | truncated
    new_frames = tr.motion.time_steps.clone()
    jumped = (new_frames != tr.frame_idx + 1) & ~done
    broken = done | jumped
    tr.keys.reset(torch.nonzero(done[tr.n_mimic :]).squeeze(-1))
    tr.state = st.read_state(tr.env)
    tr.command, tr.clock, tr.ref_q, tr.ref_g, tr.mimic = tr._goals()
    tr.frame_idx = new_frames
    tr.ep_step = torch.where(broken, torch.zeros_like(tr.ep_step), tr.ep_step + 1)
    tr.last_action = torch.where(broken[:, None], torch.zeros_like(clean), clean)
    tr._first = broken
    r = st.reward(
      tr.state, act, last, tr.command, tr.ref_q, tr.ref_g, tr.mimic, cfg.reward, tr.hand
    )
    rec["pred"].append(pred)
    rec["reward"].append(torch.where(terminated, torch.zeros_like(r), r))
    rec["term"].append(terminated.clone())
    rec["jump"].append((jumped | (truncated & ~terminated)).clone())
    rec["logp"].append(logp)
  return {k: torch.stack(v) for k, v in rec.items()}  # [T, n, ...]


def key_of(cmd: torch.Tensor) -> list[str]:
  """A label per command [N, 3] (vx, vy, wz): stand, or its dominant axis/direction."""
  scale = torch.tensor([0.0276, 0.0146, 0.578], device=cmd.device)  # clip-label sizes
  rel = cmd / scale
  names = (("forward", "back"), ("left", "right"), ("turn_left", "turn_right"))
  out = []
  for row, r in zip(rel.tolist(), rel.abs().tolist(), strict=True):
    if max(r) < 0.2:
      out.append("stand")
      continue
    i = max(range(3), key=lambda j: r[j])
    out.append(names[i][0] if row[i] > 0 else names[i][1])
  return out


def pearson(a: torch.Tensor, b: torch.Tensor) -> float:
  a, b = a - a.mean(), b - b.mean()
  return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def analyse(algo: str, rec: dict, gamma: float, alpha: float, t0: int, t1: int) -> dict:
  T, n = rec["reward"].shape
  soft = algo in ("sac", "fastsac")
  ret = torch.zeros(T + 1, n, device=rec["reward"].device)
  logp_next = torch.zeros(n, device=ret.device)
  bad = torch.zeros(T + 1, n, dtype=torch.bool, device=ret.device)
  for t in range(T - 1, -1, -1):
    alive = (~rec["term"][t]).float()
    bonus = -alpha * logp_next if soft else 0.0
    ret[t] = rec["reward"][t] + gamma * alive * (ret[t + 1] + bonus)
    bad[t] = rec["jump"][t] | (bad[t + 1] & ~rec["term"][t])
    logp_next = rec["logp"][t]
  G, P = ret[t0:t1], rec["pred"][t0:t1]
  ok = ~bad[t0:t1]
  mimic = rec["mimic"][t0:t1] > 0.5
  out = {
    "gamma": gamma,
    "alpha": alpha,
    "samples": int(ok.sum()),
    "valid_share": float(ok.float().mean()),
  }

  def stats(mask: torch.Tensor) -> dict:
    g, p = G[mask], P[mask]
    if g.numel() < 10:
      return {"n": int(g.numel())}
    return {
      "n": int(g.numel()),
      "return_mean": float(g.mean()),
      "return_std": float(g.std()),
      "pred_mean": float(p.mean()),
      "bias": float((p - g).mean()),
      "rel_bias": float((p - g).mean() / g.abs().mean()),
      "rmse": float(((p - g) ** 2).mean().sqrt()),
      "corr": pearson(p, g),
    }

  out["all"] = stats(ok)
  out["clip_half"] = stats(ok & mimic)
  out["keyboard_half"] = stats(ok & ~mimic)
  # Across hands: each hand's mean prediction and mean return over its valid starts.
  w = ok.float()
  cnt = w.sum(0)
  keep = cnt > 20
  out["corr_across_hands"] = pearson(
    ((P * w).sum(0) / cnt.clamp(min=1))[keep], ((G * w).sum(0) / cnt.clamp(min=1))[keep]
  )
  labels = key_of(rec["cmd"][t0:t1].reshape(-1, 3))
  lab = torch.tensor(
    [hash(x) % 1000003 for x in labels], device=G.device
  ).reshape(G.shape)
  by_key = {}
  for k in ("stand", "forward", "back", "left", "right", "turn_left", "turn_right"):
    by_key[k] = stats(ok & ~mimic & (lab == hash(k) % 1000003))
  out["keyboard_by_key"] = by_key
  return out


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  p.add_argument("--algo", required=True,
                 choices=("td3", "sac", "fasttd3", "fastsac", "ppo", "supermimic"))
  p.add_argument("--ckpt", type=Path, required=True)
  p.add_argument("--envs", type=int, default=1024)
  p.add_argument("--steps", type=int, default=700)
  p.add_argument("--t0", type=int, default=100)
  p.add_argument("--t1", type=int, default=300)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--out", type=Path, default=Path("outputs/critic_diag"))
  p.add_argument("--device", default="cuda:0")
  a = p.parse_args()
  a.out.mkdir(parents=True, exist_ok=True)
  torch.manual_seed(a.seed)
  tr, cfg, ckpt = build(a.algo, a.ckpt, a.envs, a.device, a.out)
  gamma = {"fasttd3": "ftd3_gamma", "fastsac": "fsac_gamma"}.get(a.algo, "gamma")
  gamma = getattr(cfg, gamma)
  alpha = 0.0
  if a.algo in ("sac", "fastsac"):
    alpha = float(torch.as_tensor(tr.log_alpha).exp())
  rec = rollout(a.algo, tr, cfg, a.steps)
  res = analyse(a.algo, rec, gamma, alpha, a.t0, a.t1)
  res.update({
    "algo": a.algo,
    "checkpoint": str(a.ckpt),
    "iteration": int(ckpt.get("iteration", -1)),
    "envs": a.envs,
    "steps": a.steps,
    "starts": [a.t0, a.t1],
    "tail_weight": gamma ** (a.steps - a.t1),
    "falls_per_hand": float(rec["term"].float().sum(0).mean()),
    "reward_per_s": float(rec["reward"].mean() / tr.hand.dt),
  })
  path = a.out / f"{a.algo}_{res['iteration']}.json"
  path.write_text(json.dumps(res, indent=1))
  s = res["all"]
  print(
    f"{a.algo}: valid {res['valid_share']:.2f}  return {s['return_mean']:.3f}  "
    f"pred {s['pred_mean']:.3f}  bias {s['bias']:+.3f} ({100 * s['rel_bias']:+.0f} %)  "
    f"corr {s['corr']:.2f}  across hands {res['corr_across_hands']:.2f}  -> {path}"
  )
  if math.isnan(s.get("corr", 0.0)):
    raise SystemExit("nan correlation")


if __name__ == "__main__":
  main()
