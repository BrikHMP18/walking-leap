"""TD3 and SAC on the world-model task: the same simulator, commands, reward, actor input
and replay buffer as ``wm.trainer.Trainer``; the actor's gradient comes from a learned
critic one step deep instead of from the world model.

Each iteration plays ``collect_steps`` simulator steps (``Trainer.collect``: the same
warm-up, sensor noise, clip half and keyboard half) and takes ``updates_per_iter``
gradient steps on transitions sampled from the replay. A transition (t -> t+1) is built
from the stored steps: the actor's input windows at t and t+1 (with fresh sensor noise),
the critic features at t and t+1, the action the simulator ran at t, and the reward
``wm.state.reward`` of arriving at t+1 (the function SuperMimic's imagined rollouts use:
the command and the clip goals at t+1, the change from the policy's last action). A
step that ended in a fall is terminal (reward 0, no bootstrap); steps across a timeout
or a jump of the clip are left out. Training stops after ``max_minutes`` of wall-clock
time, counted from the start of the warm-up as SuperMimic's ``Time/elapsed_min``.

The update rules follow the reference implementations kept in ``third_party/``:
TD3 = sfujim/TD3 ``TD3.train``; SAC = denisyarats/pytorch_sac ``SACAgent.update``
(``tests/test_mf.py`` checks both against the originals on the same networks and data).
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from walking_leap.mf.nets import (
  GaussianActor,
  SquashedActor,
  TwinQ,
  action_bound,
  export_policy,
  soft_update,
)
from walking_leap.wm import state as st
from walking_leap.wm.buffer import Replay
from walking_leap.wm.commands import key_table
from walking_leap.wm.model import Critic
from walking_leap.wm.trainer import TrainCfg, Trainer


@dataclass
class OffPolicyCfg(TrainCfg):
  algo: str = "td3"  # "td3" or "sac"
  max_minutes: float = 360.0  # 6 H100 hours, the same for every method (Dec 9)
  eval_every_min: float = 10.9  # v0 evaluated every 1000 of its 20,000 iterations
  batch: int = 16384
  updates_per_iter: int = (
    4  # critic steps per iteration (2 simulator steps x 4096 hands)
  )
  q_hidden: tuple[int, ...] = (512, 512, 256)
  action_limit: float = 4.0  # tanh bound, action units (1 rad); see nets.action_bound
  # TD3 (sfujim/TD3 defaults; noises in action units, exploration = SuperMimic's 0.1).
  td3_lr: float = 3e-4
  tau: float = 0.005
  policy_noise: float = 0.2
  noise_clip: float = 0.5
  policy_freq: int = 2
  # SAC (denisyarats/pytorch_sac defaults).
  sac_lr: float = 1e-4
  init_temperature: float = 0.1
  alpha_lr: float = 1e-4
  critic_target_update_frequency: int = 2
  actor_update_frequency: int = 1


class TransitionReplay(Replay):
  """``wm.buffer.Replay`` plus, per stored step, whether it ended in a fall."""

  def __init__(self, envs: int, length: int, device: str) -> None:
    super().__init__(envs, length, device)
    self.term = torch.zeros(envs, length, dtype=torch.bool, device=device)

  def insert(self, clip_frame: torch.Tensor, ep_step: torch.Tensor, **fields) -> None:
    self.term[:, self.ptr] = False
    super().insert(clip_frame, ep_step, **fields)

  def mark_terminal(self, terminated: torch.Tensor) -> None:
    """The step stored last ended in a fall where ``terminated``."""
    self.term[:, (self.ptr - 1) % self.length] = terminated

  def window(self, env: torch.Tensor, age: torch.Tensor, hand: st.Hand) -> torch.Tensor:
    """The actor's clean input window [B, HISTORY, FRAME_DIM] ending at (env, age), as
    ``Replay.starts`` builds it (frames of the same episode only)."""
    cur = self._slot(age)
    back = torch.minimum(self.ep_step[env, cur], age)
    off = torch.minimum(
      torch.arange(st.HISTORY - 1, -1, -1, device=self.device)[None], back[:, None]
    )
    slots = self._slot(age[:, None] - off)
    e = env[:, None]
    return st.frame(
      self.data["state"][e, slots],
      self.data["last_action"][e, slots],
      self.data["command"][e, slots],
      self.data["clock"][e, slots],
      hand,
    )

  def transitions(self, batch: int, trainer: Trainer) -> dict[str, torch.Tensor]:
    """``batch`` transitions (t -> t+1) with their reward; see the module docstring."""
    n, dev = self.filled, self.device
    want = 2 * batch
    env = torch.randint(self.envs, (want,), device=dev)
    age = torch.randint(0, n - 1, (want,), device=dev)
    s0, s1 = self._slot(age), self._slot(age + 1)
    term = self.term[env, s0]
    ok = (self.ep_step[env, s1] == self.ep_step[env, s0] + 1) | term
    good = ok.nonzero().squeeze(-1)
    pick = good[torch.randint(len(good), (batch,), device=dev)]
    env, age, s0, s1, term = env[pick], age[pick], s0[pick], s1[pick], term[pick]
    hand, d = trainer.hand, self.data
    mimic = (env < trainer.n_mimic).float()
    state0, state1 = d["state"][env, s0], d["state"][env, s1]
    _, _, ref_q, ref_g = trainer.clip.at(self.clip_frame[env, s1])
    action = d["action"][env, s0]
    reward = st.reward(
      state1,
      action,
      d["last_action"][env, s0],
      d["command"][env, s1],
      ref_q,
      ref_g,
      mimic,
      trainer.cfg.reward,
      hand,
    )
    return {
      "window0": self.window(env, age, hand),
      "window1": self.window(env, age + 1, hand),
      "feats0": Critic.features(
        state0, d["command"][env, s0], d["clock"][env, s0], mimic
      ),
      "feats1": Critic.features(
        state1, d["command"][env, s1], d["clock"][env, s1], mimic
      ),
      "action": action,
      "reward": torch.where(term, torch.zeros_like(reward), reward)[:, None],
      "not_done": (~term).float()[:, None],
    }


##
# The update rules, written against generic networks so that tests/test_mf.py can run
# them on the reference implementations' own networks and data.
##


def td3_update(
  it: int,
  actor,
  actor_target,
  critic,
  critic_target,
  actor_opt,
  critic_opt,
  obs_actor,
  obs_critic,
  action,
  next_obs_actor,
  next_obs_critic,
  reward,
  not_done,
  max_action,
  discount: float,
  tau: float,
  policy_noise: float,
  noise_clip: float,
  policy_freq: int,
) -> dict[str, float]:
  """One call of sfujim/TD3 ``TD3.train`` (``it`` = its ``total_it`` after the
  increment). The actor reads ``obs_actor``, the critic ``obs_critic``."""
  with torch.no_grad():
    noise = (torch.randn_like(action) * policy_noise).clamp(-noise_clip, noise_clip)
    next_action = actor_target(next_obs_actor) + noise
    next_action = torch.maximum(torch.minimum(next_action, max_action), -max_action)
    target_q1, target_q2 = critic_target(next_obs_critic, next_action)
    target_q = reward + not_done * discount * torch.min(target_q1, target_q2)
  current_q1, current_q2 = critic(obs_critic, action)
  critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
  critic_opt.zero_grad()
  critic_loss.backward()
  critic_opt.step()
  out = {"Loss/critic": critic_loss.item(), "Q/mean": current_q1.mean().item()}
  if it % policy_freq == 0:
    actor_loss = -critic.Q1(obs_critic, actor(obs_actor)).mean()
    actor_opt.zero_grad()
    actor_loss.backward()
    actor_opt.step()
    soft_update(critic, critic_target, tau)
    soft_update(actor, actor_target, tau)
    out["Loss/actor"] = actor_loss.item()
  return out


def sac_update(
  step: int,
  sample_next,
  sample_now,
  critic,
  critic_target,
  log_alpha,
  actor_opt,
  critic_opt,
  alpha_opt,
  obs_critic,
  action,
  next_obs_critic,
  reward,
  not_done,
  discount: float,
  tau: float,
  target_entropy: float,
  actor_update_frequency: int,
  critic_target_update_frequency: int,
) -> dict[str, float]:
  """One call of pytorch_sac ``SACAgent.update`` (``step`` = its ``step``).
  ``sample_next()`` / ``sample_now()`` give (action, log-prob) at t+1 / t with the
  reparameterization trick (the actor's inputs are bound in them)."""
  alpha = log_alpha.exp()
  next_action, log_prob = sample_next()
  target_q1, target_q2 = critic_target(next_obs_critic, next_action)
  target_v = torch.min(target_q1, target_q2) - alpha.detach() * log_prob
  target_q = (reward + not_done * discount * target_v).detach()
  current_q1, current_q2 = critic(obs_critic, action)
  critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
  critic_opt.zero_grad()
  critic_loss.backward()
  critic_opt.step()
  out = {"Loss/critic": critic_loss.item(), "Q/mean": current_q1.mean().item()}
  if step % actor_update_frequency == 0:
    action_now, log_prob = sample_now()
    actor_q1, actor_q2 = critic(obs_critic, action_now)
    actor_loss = (alpha.detach() * log_prob - torch.min(actor_q1, actor_q2)).mean()
    actor_opt.zero_grad()
    actor_loss.backward()
    actor_opt.step()
    alpha_opt.zero_grad()
    alpha_loss = (log_alpha.exp() * (-log_prob - target_entropy).detach()).mean()
    alpha_loss.backward()
    alpha_opt.step()
    out.update(
      {
        "Loss/actor": actor_loss.item(),
        "Policy/entropy": -log_prob.mean().item(),
        "Policy/alpha": log_alpha.exp().item(),
      }
    )
  if step % critic_target_update_frequency == 0:
    soft_update(critic, critic_target, tau)
  return out


class OffPolicyTrainer(Trainer):
  """``Trainer`` with its world model and imagined rollouts replaced by TD3 or SAC."""

  cfg: OffPolicyCfg

  def __init__(self, cfg: OffPolicyCfg, device: str, run_dir: Path, wandb_run=None):
    super().__init__(cfg, device, run_dir, wandb_run)
    self.replay = TransitionReplay(cfg.num_envs, cfg.buffer_len, device)
    self.bound = action_bound(self.hand, cfg.action_limit).to(device)
    if cfg.algo == "td3":
      self.actor = SquashedActor(cfg.actor_hidden, self.bound).to(device)
      lr = cfg.td3_lr
    elif cfg.algo == "sac":
      self.actor = GaussianActor(cfg.actor_hidden, self.bound).to(device)
      lr = cfg.sac_lr
    else:
      raise ValueError(f"unknown algo {cfg.algo}")
    self.q = TwinQ(cfg.q_hidden, self.bound).to(device)
    self.q_target = copy.deepcopy(self.q)
    self.actor_target = copy.deepcopy(self.actor)
    self.opt_pi = torch.optim.Adam(self.actor.parameters(), lr=lr)
    self.opt_q = torch.optim.Adam(self.q.parameters(), lr=lr)
    self.log_alpha = torch.tensor(
      float(np.log(cfg.init_temperature)), device=device, requires_grad=True
    )
    self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.alpha_lr)
    self.target_entropy = -float(st.N_JOINTS)
    self.grad_steps = 0
    self.env_steps = 0
    # The world model's networks are not used; free their optimizers.
    self.opt_wm = self.opt_v = None

  ##
  # Acting (Trainer.collect calls these).
  ##

  def _act(self, ring: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if self.cfg.algo == "sac":
      executed, _ = self.actor.sample(ring)
      return self.actor(ring), executed
    clean = self.actor(ring)
    noisy = clean + torch.randn_like(clean) * self.cfg.action_noise
    return clean, torch.maximum(torch.minimum(noisy, self.bound), -self.bound)

  def _after_step(self, terminated, truncated, broken) -> None:
    self.replay.mark_terminal(terminated)
    self.env_steps += 1

  ##
  # Learning.
  ##

  def update(self) -> dict[str, float]:
    cfg = self.cfg
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for _ in range(cfg.updates_per_iter):
      b = self.replay.transitions(cfg.batch, self)
      if self.iteration < cfg.freeze_norm_after:
        self.q.inputs.update(b["feats0"])
      w0, w1 = st.add_noise(b["window0"]), st.add_noise(b["window1"])
      self.grad_steps += 1
      if cfg.algo == "td3":
        out = td3_update(
          self.grad_steps,
          self.actor,
          self.actor_target,
          self.q,
          self.q_target,
          self.opt_pi,
          self.opt_q,
          w0,
          b["feats0"],
          b["action"],
          w1,
          b["feats1"],
          b["reward"],
          b["not_done"],
          self.bound,
          cfg.gamma,
          cfg.tau,
          cfg.policy_noise,
          cfg.noise_clip,
          cfg.policy_freq,
        )
      else:
        out = sac_update(
          self.grad_steps,
          lambda w=w1: self.actor.sample(w),
          lambda w=w0: self.actor.sample(w),
          self.q,
          self.q_target,
          self.log_alpha,
          self.opt_pi,
          self.opt_q,
          self.opt_alpha,
          b["feats0"],
          b["action"],
          b["feats1"],
          b["reward"],
          b["not_done"],
          cfg.gamma,
          cfg.tau,
          self.target_entropy,
          cfg.actor_update_frequency,
          cfg.critic_target_update_frequency,
        )
      out["Train/batch_reward"] = b["reward"].mean().item() / self.hand.dt
      for k, v in out.items():
        sums[k] = sums.get(k, 0.0) + v
        counts[k] = counts.get(k, 0) + 1
    return {k: sums[k] / counts[k] for k in sums}

  ##
  # Saving and the loop.
  ##

  def save(self) -> Path:
    path = self.run_dir / f"model_{self.iteration}.pt"
    torch.save(
      {
        "iteration": self.iteration,
        "cfg": asdict(self.cfg),
        "actor": self.actor.state_dict(),
        "actor_target": self.actor_target.state_dict(),
        "q": self.q.state_dict(),
        "q_target": self.q_target.state_dict(),
        "log_alpha": self.log_alpha.detach().cpu(),
        "grad_steps": self.grad_steps,
        "env_steps": self.env_steps,
      },
      path,
    )
    export_policy(
      self.actor,
      self.hand,
      key_table(self.cfg.clip),
      self.run_dir / f"policy_{self.iteration}.npz",
      self.bound,
      source=f'{{"algo": "{self.cfg.algo}", "iteration": {self.iteration}}}',
    )
    return path

  def train(self, on_save=None) -> None:
    cfg = self.cfg
    start = time.time()

    def minutes() -> float:
      return (time.time() - start) / 60.0

    print(f"warm-up: {cfg.warmup_steps} steps replaying the clip", flush=True)
    self.collect(cfg.warmup_steps, replay_clip=True)
    last_eval = 0.0
    while minutes() < cfg.max_minutes:
      stats = self.collect(cfg.collect_steps)
      up = self.update()
      self.iteration += 1
      if self.iteration % cfg.log_every == 0:
        metrics = {
          **{f"Sim/{k}": v for k, v in stats.items()},
          **up,
          "Steps/env_steps": float(self.env_steps * cfg.num_envs),
          "Steps/grad_steps": float(self.grad_steps),
          "Time/elapsed_min": minutes(),
        }
        self.log(metrics)
        print(
          f"[{cfg.algo}] it {self.iteration}  sim reward {stats['reward_mimic']:.2f}/"
          f"{stats['reward_random']:.2f}  critic {up['Loss/critic']:.4f}  "
          f"Q {up['Q/mean']:.2f}  falls {stats['falls']:.4f}  {minutes():.1f} min",
          flush=True,
        )
      if minutes() - last_eval >= cfg.eval_every_min:
        last_eval = minutes()
        self._evaluate_and_save(minutes(), on_save)
    self._evaluate_and_save(minutes(), on_save)

  def _evaluate_and_save(self, elapsed: float, on_save) -> None:
    ev = self.evaluate()
    ev["Time/elapsed_min"] = elapsed
    self.log(ev)
    print(
      "eval", {k: round(v, 2) for k, v in ev.items() if "falls" not in k}, flush=True
    )
    self.save()
    if on_save is not None:
      on_save()
