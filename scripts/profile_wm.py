"""Where SuperMimic's GPU time goes on the hand, and how fast its world model is against
the simulator (the paper's Sec. 4.2 / Fig. 5a mechanism: imagined rollouts more than 10x
faster than MuJoCo Warp at 2k-16k parallel environments).

One process per batch size (``--envs``). With SuperMimic's trained checkpoint loaded:

- ``sim_collect``: hand-steps per second of ``Trainer.collect`` (what training pays per
  simulator step: actor, MuJoCo Warp step with its 10 physics substeps, replay insert,
  reward, stats);
- ``sim_step``: hand-steps per second of ``env.step`` alone (fixed actions);
- ``wm_step``: world-model steps per second (``Dynamics`` forward, no gradient, TF32 as
  in training);
- ``imagine_step``: imagined steps per second with the actor, the reward and the input
  frame, no gradient;
- ``imagine_bptt``: imagined steps per second of ``improve_policy`` with ``pi_batch`` =
  ``--envs`` (32-step rollout with backpropagation, without the critic fit).

With ``--breakdown`` (training settings: 4096 hands, policy batch 4096): seconds per
SuperMimic iteration split into collect (2 simulator steps), world-model fit, policy
update through the model, critic fit; and per PPO iteration into rollout (24 steps) and
update, from the two benchmark checkpoints.

  uv run python scripts/profile_wm.py --envs 4096 --wm-ckpt <model_21000.pt> --out x.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import torch


def make_cfg(cls, saved: dict, envs: int, **over):
  from walking_leap.wm import state as st
  from walking_leap.wm.commands import KeyCommandsCfg

  names = {f.name for f in dataclasses.fields(cls)}
  kw = {k: v for k, v in saved.items() if k in names and k not in ("reward", "keys")}
  kw["reward"] = st.RewardCfg(**saved["reward"])
  kw["keys"] = KeyCommandsCfg(**saved["keys"])
  kw["num_envs"] = envs
  kw.update(over)
  return cls(**kw)


def timed(fn, reps: int) -> float:
  torch.cuda.synchronize()
  t = time.perf_counter()
  for _ in range(reps):
    fn()
  torch.cuda.synchronize()
  return (time.perf_counter() - t) / reps


def throughput(tr, n: int, k: int) -> dict[str, float]:
  from walking_leap.wm import state as st

  out = {}
  tr.collect(10)  # warm-up (kernels, caches)
  out["sim_collect"] = n / timed(lambda: tr.collect(1), k)
  a = torch.zeros(n, st.N_JOINTS, device=tr.device)
  tr.env.step(a)
  out["sim_step"] = n / timed(lambda: tr.env.step(a), k)
  tr._reset_play()
  tr.collect(5)
  s0 = tr.state.clone()
  act = tr.actor(tr.ring).detach()
  with torch.no_grad():
    s = [s0]

    def wm_once():
      s[0] = tr.dyn(s[0], act, tr.hand)

    wm_once()
    out["wm_step"] = n / timed(wm_once, k)
    win = [st.add_noise(tr.ring.clone())]
    s[0] = s0.clone()

    def imagine_once():
      a2 = tr.actor(win[0])
      s[0] = tr.dyn(s[0], a2, tr.hand)
      st.reward(s[0], a2, a2, tr.command, tr.ref_q, tr.ref_g, tr.mimic, tr.cfg.reward,
                tr.hand)
      new = st.add_noise(st.frame(s[0], a2, tr.command, tr.clock, tr.hand))
      win[0] = torch.cat([win[0][:, 1:], new[:, None]], dim=1)

    imagine_once()
    out["imagine_step"] = n / timed(imagine_once, k)
  # improve_policy without the critic fit: 32 imagined steps with backpropagation.
  real_fit = tr._fit_critic
  tr._fit_critic = lambda *a, **kw: {}
  tr.cfg.pi_batch = n
  tr.improve_policy()
  sec = timed(tr.improve_policy, max(3, k // 10))
  out["imagine_bptt"] = n * tr.cfg.horizon / sec
  tr._fit_critic = real_fit
  return out


def breakdown_wm(tr, reps: int) -> dict[str, float]:
  t_fit = []
  real_fit = tr._fit_critic

  def fit(*a, **kw):
    torch.cuda.synchronize()
    t = time.perf_counter()
    r = real_fit(*a, **kw)
    torch.cuda.synchronize()
    t_fit.append(time.perf_counter() - t)
    return r

  tr._fit_critic = fit
  for _ in range(3):  # warm-up
    tr.collect(tr.cfg.collect_steps)
    tr.fit_world_model()
    tr.improve_policy()
  t_fit.clear()
  out = {
    "collect": timed(lambda: tr.collect(tr.cfg.collect_steps), reps),
    "fit_world_model": timed(tr.fit_world_model, reps),
  }
  t_fit.clear()
  pol = timed(tr.improve_policy, reps)
  out["critic_fit"] = sum(t_fit) / len(t_fit)
  out["policy_through_model"] = pol - out["critic_fit"]
  out["iteration"] = sum(out.values())
  tr._fit_critic = real_fit
  return out


def breakdown_ppo(ckpt_path: Path, device: str, out_dir: Path, reps: int) -> dict:
  from walking_leap.mf.ppo import PPOCfg, PPOTrainer

  ck = torch.load(ckpt_path, map_location=device, weights_only=False)
  cfg = make_cfg(PPOCfg, ck["cfg"], ck["cfg"]["num_envs"])
  tr = PPOTrainer(cfg, device, out_dir)
  tr.actor.load_state_dict(ck["actor"])
  tr.critic.load_state_dict(ck["critic"])
  tr.log_std.data.copy_(ck["log_std"].to(device))
  tr.env_steps = 10**12  # normalizers frozen, as late in training
  data, _ = tr.rollout()
  tr.update(data)
  box = {}

  def roll():
    box["d"], _ = tr.rollout()

  t_roll = timed(roll, reps)
  t_upd = timed(lambda: tr.update(box["d"]), reps)
  return {
    "envs": cfg.num_envs,
    "steps_per_env": cfg.steps_per_env,
    "rollout": t_roll,
    "update": t_upd,
    "iteration": t_roll + t_upd,
  }


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  p.add_argument("--envs", type=int, default=4096)
  p.add_argument("--wm-ckpt", type=Path, required=True)
  p.add_argument("--ppo-ckpt", type=Path, default=None)
  p.add_argument("--steps", type=int, default=100)
  p.add_argument("--breakdown", action="store_true")
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--device", default="cuda:0")
  a = p.parse_args()
  from walking_leap.wm.trainer import TrainCfg, Trainer

  ck = torch.load(a.wm_ckpt, map_location=a.device, weights_only=False)
  cfg = make_cfg(TrainCfg, ck["cfg"], a.envs)
  run_dir = a.out.parent / "profile_run"
  run_dir.mkdir(parents=True, exist_ok=True)
  tr = Trainer(cfg, a.device, run_dir)
  tr.load(a.wm_ckpt)
  tr.collect(cfg.warmup_steps, replay_clip=True)  # fills the replay for the fits
  tr.collect(60)
  res = {
    "envs": a.envs,
    "gpu": torch.cuda.get_device_name(),
    "physics_substeps": round(tr.hand.dt / tr.env.physics_dt)
    if hasattr(tr.env, "physics_dt")
    else None,
  }
  if a.breakdown:
    res["wm_iteration_s"] = breakdown_wm(tr, 20)
    if a.ppo_ckpt is not None:
      res["ppo_iteration_s"] = breakdown_ppo(a.ppo_ckpt, a.device, run_dir, 5)
  else:
    res["steps_per_s"] = throughput(tr, a.envs, a.steps)
  a.out.write_text(json.dumps(res, indent=1))
  print(json.dumps(res), flush=True)


if __name__ == "__main__":
  main()
