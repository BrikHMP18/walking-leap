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

FastTD3 and FastSAC (``algo`` "fasttd3", "fastsac") are the published recipes for
massively parallel simulation (younggyoseo/FastTD3; amazon-far/holosoma's fast_sac, the
"15 minutes" paper): C51 distributional twin critics, large batches, several updates per
vectorized env step (``collect_steps * num_updates`` per iteration), AdamW, gamma 0.97;
their values are in ``OffPolicyCfg`` with their source. Kept from the benchmark (fair
comparison): the task, reward, replay and its clip warm-up, the deployed actor
(256-128-64, tanh bound) and the evaluation. Not used: AMP and torch.compile (PPO and
SuperMimic run without them), FastSAC's left-right symmetry (one right hand), FastTD3's
longer replay (10,240 steps per env; here 500, as every off-policy method). Two fixes
over TD3 / SAC above: their critics also see the previous action, which the reward's
action-rate term charges, and FastTD3's exploration noise is relative to the bound.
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
  DistQ,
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
  algo: str = "td3"  # "td3", "sac", "fasttd3" or "fastsac"
  max_minutes: float = (
    240.0  # 4 H100 hours, the same for every method (Dec 9, cut from 6 h)
  )
  eval_every_min: float = 10.9  # v0 evaluated every 1000 of its 20,000 iterations
  batch: int = 16384
  updates_per_iter: int = (
    4  # critic steps per iteration (2 simulator steps x 4096 hands)
  )
  q_hidden: tuple[int, ...] = (512, 512, 256)
  action_limit: float = 4.0  # tanh bound, action units (1 rad); see nets.action_bound
  # TD3 (sfujim/TD3 defaults; noises in action units, exploration = SuperMimic's 0.1).
  td3_lr: float = 3e-4
  # Not in sfujim/TD3 (0 = off, the benchmark's setting): an actor learning rate of its
  # own, and a penalty on the actor's pre-tanh output (mean square, times this weight)
  # that pulls joint targets away from the bound, where the tanh passes no gradient.
  td3_actor_lr: float = 0.0
  td3_pre_tanh_penalty: float = 0.0
  # Not in sfujim/TD3 (0 = off): on the hands that follow the clip, pull the actor
  # towards the action that asks for the clip's next joints (mean square in units of
  # the bound, times this weight), as the behaviour-cloning term of TD3+BC.
  td3_clip_weight: float = 0.0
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
  # FastTD3: the repo's MuJoCo Playground defaults (third_party/FastTD3/fast_td3/
  # hyperparams.py: BaseArgs overridden by MuJoCoPlaygroundArgs, which the G1/T1 joystick
  # locomotion tasks use). Playground rather than IsaacLab: MuJoCo physics and 1-step
  # returns, as this replay's transitions (IsaacLab's velocity tasks use 8-step returns).
  # Noises are the repo's, in its [-1, 1] action units; they are scaled by the bound.
  ftd3_batch: int = 32768  # BaseArgs.batch_size
  ftd3_num_updates: int = 2  # BaseArgs.num_updates, per vectorized env step
  ftd3_policy_frequency: int = 2  # BaseArgs.policy_frequency
  ftd3_gamma: float = 0.97  # MuJoCoPlaygroundArgs.gamma
  ftd3_tau: float = 0.1  # BaseArgs.tau
  ftd3_lr: float = 3e-4  # BaseArgs.{actor,critic}_learning_rate (= *_end: no decay)
  ftd3_weight_decay: float = 0.1  # BaseArgs.weight_decay (AdamW, default betas)
  ftd3_policy_noise: float = 0.001  # BaseArgs.policy_noise (target smoothing)
  ftd3_noise_clip: float = 0.5  # BaseArgs.noise_clip
  ftd3_std_min: float = 0.001  # BaseArgs.std_min: per-env exploration std, U(min, max)
  ftd3_std_max: float = 0.4  # BaseArgs.std_max, resampled when the episode ends
  ftd3_num_atoms: int = 101  # BaseArgs.num_atoms
  ftd3_v_min: float = -10.0  # MuJoCoPlaygroundArgs.v_min (returns here: about -5..5)
  ftd3_v_max: float = 10.0  # MuJoCoPlaygroundArgs.v_max
  ftd3_critic_hidden: int = 1024  # BaseArgs.critic_hidden_dim: 1024-512-256, ReLU
  # Multi-step returns (FastTD3's ``num_steps``: 8 in its IsaacLab settings for 4096
  # environments, 1 in MuJoCo Playground). 1 = the benchmark's one-step transitions.
  ftd3_n_step: int = 1
  # FastSAC: holosoma's fast_sac preset (third_party/holosoma/src/holosoma/holosoma/
  # config_values/algo.py) and agent (agents/fast_sac/fast_sac_agent.py).
  fsac_batch: int = 8192  # batch_size
  fsac_num_updates: int = 8  # num_updates, per vectorized env step
  fsac_policy_frequency: int = 4  # policy_frequency
  fsac_gamma: float = 0.97  # gamma
  fsac_tau: float = 0.125  # tau
  fsac_lr: float = 3e-4  # actor, critic and alpha learning rates
  fsac_weight_decay: float = 0.001  # weight_decay (AdamW, betas (0.9, 0.95) in agent)
  fsac_alpha_init: float = 0.001  # alpha_init, use_autotune True
  fsac_target_entropy_ratio: float = 0.0  # target entropy = -16 * ratio = 0
  fsac_log_std_min: float = -5.0  # log_std_min
  fsac_log_std_max: float = 0.0  # log_std_max (std <= 1 before the tanh)
  fsac_num_atoms: int = 101  # num_atoms
  fsac_v_min: float = -20.0  # v_min (returns here: about -5..5)
  fsac_v_max: float = 20.0  # v_max
  fsac_critic_hidden: int = 768  # critic_hidden_dim: 768-384-192, LayerNorm, SiLU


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

  def transitions_n(
    self, batch: int, trainer: Trainer, steps: int, gamma: float
  ) -> dict[str, torch.Tensor]:
    """``batch`` multi-step transitions (t -> t+steps): ``reward`` is the discounted sum
    of the one-step rewards of ``transitions`` up to a fall or to ``steps`` steps,
    ``not_done`` is 0 where a fall ended it, and ``window1`` / ``feats1`` / ``last1``
    are those of t+steps (bootstrap with gamma**steps). Stretches that cross a timeout
    or a jump of the clip before ending are left out."""
    n, dev = self.filled, self.device
    want = 3 * batch
    env = torch.randint(self.envs, (want,), device=dev)
    age = torch.randint(0, n - steps, (want,), device=dev)
    k = torch.arange(steps + 1, device=dev)
    slots = self._slot(age[:, None] + k[None])  # [want, steps + 1]
    e = env[:, None]
    term = self.term[e, slots[:, :-1]]  # the step k ended in a fall
    cont = self.ep_step[e, slots[:, 1:]] == self.ep_step[e, slots[:, :-1]] + 1
    reached = torch.cat(
      [torch.ones_like(term[:, :1]), (~term[:, :-1]).cumprod(1).bool()], dim=1
    )  # step k is played (no fall before it)
    bad = (reached & ~term & ~cont).any(1)
    good = (~bad).nonzero().squeeze(-1)
    pick = good[torch.randint(len(good), (batch,), device=dev)]
    env, age, slots = env[pick], age[pick], slots[pick]
    term, reached = term[pick], reached[pick]
    e = env[:, None]
    hand, d = trainer.hand, self.data
    mimic = (env < trainer.n_mimic).float()
    s_now, s_next = slots[:, :-1], slots[:, 1:]
    _, _, ref_q, ref_g = trainer.clip.at(self.clip_frame[e, s_next])
    r = st.reward(
      d["state"][e, s_next],
      d["action"][e, s_now],
      d["last_action"][e, s_now],
      d["command"][e, s_next],
      ref_q,
      ref_g,
      mimic[:, None],
      trainer.cfg.reward,
      hand,
    )
    live = (reached & ~term).float()  # the step pays its reward
    disc = gamma ** torch.arange(steps, device=dev, dtype=r.dtype)
    reward = (r * live * disc[None]).sum(1)
    not_done = (~term.any(1)).float()
    s0, sn = slots[:, 0], slots[:, -1]
    return {
      "window0": self.window(env, age, hand),
      "window1": self.window(env, age + steps, hand),
      "feats0": Critic.features(
        d["state"][env, s0], d["command"][env, s0], d["clock"][env, s0], mimic
      ),
      "feats1": Critic.features(
        d["state"][env, sn], d["command"][env, sn], d["clock"][env, sn], mimic
      ),
      "action": d["action"][env, s0],
      "reward": reward[:, None],
      "not_done": not_done[:, None],
      "last0": d["last_action"][env, s0],
      "last1": d["last_action"][env, sn],
      "env": env,  # for tests
      "age": age,
    }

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
      # The previous actions the reward's action-rate term uses at t and at t+1 (the
      # FastTD3 / FastSAC critics read them; TD3 and SAC's TwinQ does not).
      "last0": d["last_action"][env, s0],
      "last1": d["last_action"][env, s1],
      # The action that asks for the clip's joints at t+1, and which samples follow the
      # clip (for the optional clip term of the TD3 actor; see OffPolicyCfg).
      "clip_action": (ref_q - hand.default) / hand.scale,
      "mimic": mimic[:, None],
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
  pre_tanh_penalty: float = 0.0,
  clip_weight: float = 0.0,
  clip_action=None,
  mimic=None,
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
    pi = actor(obs_actor)
    actor_loss = -critic.Q1(obs_critic, pi).mean()
    if pre_tanh_penalty > 0.0:  # not in sfujim/TD3; see OffPolicyCfg
      u = torch.atanh((pi / max_action).clamp(-1 + 1e-6, 1 - 1e-6))
      actor_loss = actor_loss + pre_tanh_penalty * (u**2).mean()
    if clip_weight > 0.0:  # not in sfujim/TD3; see OffPolicyCfg
      gap = (pi - clip_action.clamp(-max_action, max_action)) / max_action
      clip_term = (mimic * gap**2).mean()
      actor_loss = actor_loss + clip_weight * clip_term
      out["Policy/clip_gap"] = clip_term.item()
    actor_opt.zero_grad()
    actor_loss.backward()
    actor_opt.step()
    soft_update(critic, critic_target, tau)
    soft_update(actor, actor_target, tau)
    out["Loss/actor"] = actor_loss.item()
    with torch.no_grad():
      out["Policy/at_bound"] = ((pi.abs() / max_action) > 0.97).float().mean().item()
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


def _actor_step_now(i: int, step: int, num_updates: int, policy_frequency: int) -> bool:
  """The references' delayed actor update (FastTD3 train.py, holosoma
  fast_sac_agent.py): with several updates per env step, on the i-th where
  i % policy_frequency == 1; with one, every policy_frequency-th step."""
  if num_updates > 1:
    return i % policy_frequency == 1
  return step % policy_frequency == 0


def _cross_entropy(target: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
  """Per-sample categorical cross-entropy [..., B] of logits [..., B, A]."""
  return -(target * F.log_softmax(logits, dim=-1)).sum(-1)


def fasttd3_update(
  i: int,
  step: int,
  actor,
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
  bootstrap,
  discount,
  action_high,
  noise_scale,
  tau: float,
  policy_noise: float,
  noise_clip: float,
  policy_frequency: int,
  num_updates: int,
  pre_tanh_penalty: float = 0.0,
  clip_weight: float = 0.0,
  clip_action=None,
  mimic=None,
) -> dict[str, float]:
  """One update of FastTD3 (third_party/FastTD3/fast_td3/train.py ``update_main``,
  ``update_pol`` and the soft update, ``use_cdq`` True, no AMP): C51 twin critics; the
  target is the projected next-state distribution of the twin with the lower mean (the
  next action is the current actor's plus clipped noise; FastTD3 keeps no target
  actor); the actor ascends the smaller of the two expected values. ``i``: the index
  within the env step's ``num_updates``; ``step``: a running count. ``reward``,
  ``bootstrap``, ``discount``: [B]. Noises are in the reference's [-1, 1] units and
  multiplied by ``noise_scale`` (the bound; 1 on the reference's own networks)."""
  with torch.no_grad():
    noise = (torch.randn_like(action) * policy_noise).clamp(-noise_clip, noise_clip)
    next_action = actor(next_obs_actor) + noise * noise_scale
    next_action = torch.maximum(torch.minimum(next_action, action_high), -action_high)
    p1, p2 = critic_target.projection(
      next_obs_critic, next_action, reward, bootstrap, discount
    )
    v1, v2 = critic_target.get_value(p1), critic_target.get_value(p2)
    target = torch.where((v1 < v2)[:, None], p1, p2)
  q1, q2 = critic(obs_critic, action)
  critic_loss = _cross_entropy(target, q1).mean() + _cross_entropy(target, q2).mean()
  critic_opt.zero_grad(set_to_none=True)
  critic_loss.backward()
  critic_opt.step()
  with torch.no_grad():
    q_mean = critic.get_value(F.softmax(q1, dim=-1)).mean().item()
  out = {"Loss/critic": critic_loss.item(), "Q/mean": q_mean}
  if _actor_step_now(i, step, num_updates, policy_frequency):
    pi = actor(obs_actor)
    a1, a2 = critic(obs_critic, pi)
    value = torch.minimum(
      critic.get_value(F.softmax(a1, dim=-1)), critic.get_value(F.softmax(a2, dim=-1))
    )
    actor_loss = -value.mean()
    if pre_tanh_penalty > 0.0:  # not in FastTD3; see OffPolicyCfg.td3_pre_tanh_penalty
      u = torch.atanh((pi / action_high).clamp(-1 + 1e-6, 1 - 1e-6))
      actor_loss = actor_loss + pre_tanh_penalty * (u**2).mean()
    if clip_weight > 0.0:  # not in FastTD3; see OffPolicyCfg.td3_clip_weight
      gap = (pi - clip_action.clamp(-action_high, action_high)) / action_high
      clip_term = (mimic * gap**2).mean()
      actor_loss = actor_loss + clip_weight * clip_term
      out["Policy/clip_gap"] = clip_term.item()
    with torch.no_grad():
      out["Policy/at_bound"] = ((pi.abs() / action_high) > 0.97).float().mean().item()
    actor_opt.zero_grad(set_to_none=True)
    actor_loss.backward()
    actor_opt.step()
    out["Loss/actor"] = actor_loss.item()
  soft_update(critic, critic_target, tau)
  return out


def fastsac_update(
  i: int,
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
  bootstrap,
  discount,
  tau: float,
  target_entropy: float,
  policy_frequency: int,
  num_updates: int,
) -> dict[str, float]:
  """One update of FastSAC (holosoma agents/fast_sac/fast_sac_agent.py ``_update_main``,
  ``_update_pol`` and the soft update; no AMP, no gradient clipping): each C51 critic
  learns the projection of its own target twin at the next action, with the entropy
  bonus folded into the reward (r - discount * bootstrap * alpha * log p'); the
  temperature steps on every update from the next action's log p; the actor maximizes
  the mean of the two expected values minus alpha * log p. ``sample_next()`` /
  ``sample_now()``: (action, log p [B]) at t+1 / t. Tensors [B] as ``fasttd3_update``."""
  with torch.no_grad():
    next_action, next_logp = sample_next()
    next_logp = next_logp.reshape(-1)
    target = torch.stack(
      tuple(
        critic_target.projection(
          next_obs_critic,
          next_action,
          reward - discount * bootstrap * log_alpha.exp() * next_logp,
          bootstrap,
          discount,
        )
      )
    )
  logits = torch.stack(tuple(critic(obs_critic, action)))
  critic_loss = _cross_entropy(target, logits).mean(dim=1).sum(dim=0)
  critic_opt.zero_grad(set_to_none=True)
  critic_loss.backward()
  critic_opt.step()
  alpha_opt.zero_grad(set_to_none=True)
  alpha_loss = (-log_alpha.exp() * (next_logp + target_entropy)).mean()
  alpha_loss.backward()
  alpha_opt.step()
  with torch.no_grad():
    q_mean = critic.get_value(F.softmax(logits[0], dim=-1)).mean().item()
  out = {
    "Loss/critic": critic_loss.item(),
    "Q/mean": q_mean,
    "Policy/alpha": log_alpha.exp().item(),
  }
  if _actor_step_now(i, step, num_updates, policy_frequency):
    action_now, logp = sample_now()
    logp = logp.reshape(-1)
    # As holosoma: the critic's weights detached, so that the actor's loss leaves the
    # critic's gradients untouched (only the actions carry the gradient).
    params = {name: p.detach() for name, p in critic.named_parameters()}
    q = torch.func.functional_call(critic, params, (obs_critic, action_now))
    q = torch.stack(tuple(q))
    value = critic.get_value(F.softmax(q, dim=-1)).mean(dim=0)
    actor_loss = (log_alpha.exp().detach() * logp - value).mean()
    actor_opt.zero_grad(set_to_none=True)
    actor_loss.backward()
    actor_opt.step()
    out["Loss/actor"] = actor_loss.item()
    out["Policy/entropy"] = -logp.mean().item()
  soft_update(critic, critic_target, tau)
  return out


class OffPolicyTrainer(Trainer):
  """``Trainer`` with its world model and imagined rollouts replaced by TD3 or SAC."""

  cfg: OffPolicyCfg

  def __init__(self, cfg: OffPolicyCfg, device: str, run_dir: Path, wandb_run=None):
    super().__init__(cfg, device, run_dir, wandb_run)
    self.replay = TransitionReplay(cfg.num_envs, cfg.buffer_len, device)
    self.bound = action_bound(self.hand, cfg.action_limit).to(device)
    self.actor_target = None
    self.noise_scale = None
    if cfg.algo in ("td3", "sac"):
      if cfg.algo == "td3":
        self.actor = SquashedActor(cfg.actor_hidden, self.bound).to(device)
        lr = cfg.td3_lr
      else:
        self.actor = GaussianActor(cfg.actor_hidden, self.bound).to(device)
        lr = cfg.sac_lr
      self.q = TwinQ(cfg.q_hidden, self.bound).to(device)
      self.actor_target = copy.deepcopy(self.actor)
      pi_lr = cfg.td3_actor_lr if cfg.algo == "td3" and cfg.td3_actor_lr > 0 else lr
      self.opt_pi = torch.optim.Adam(self.actor.parameters(), lr=pi_lr)
      self.opt_q = torch.optim.Adam(self.q.parameters(), lr=lr)
      self.log_alpha = torch.tensor(
        float(np.log(cfg.init_temperature)), device=device, requires_grad=True
      )
      self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.alpha_lr)
      self.target_entropy = -float(st.N_JOINTS)
    elif cfg.algo == "fasttd3":
      # The deployed actor stays the benchmark's (256-128-64, tanh bound); only the
      # learning recipe is FastTD3's.
      self.actor = SquashedActor(cfg.actor_hidden, self.bound).to(device)
      self.q = DistQ(
        "fasttd3",
        cfg.ftd3_critic_hidden,
        cfg.ftd3_num_atoms,
        cfg.ftd3_v_min,
        cfg.ftd3_v_max,
        self.bound,
      ).to(device)
      kw = {"lr": cfg.ftd3_lr, "weight_decay": cfg.ftd3_weight_decay}
      self.opt_pi = torch.optim.AdamW(self.actor.parameters(), **kw)
      self.opt_q = torch.optim.AdamW(self.q.parameters(), **kw)
      self.log_alpha = self.opt_alpha = None
      self.noise_scale = self._draw_noise_scale(cfg.num_envs)
    elif cfg.algo == "fastsac":
      self.actor = GaussianActor(
        cfg.actor_hidden,
        self.bound,
        log_std_bounds=(cfg.fsac_log_std_min, cfg.fsac_log_std_max),
      ).to(device)
      self.q = DistQ(
        "fastsac",
        cfg.fsac_critic_hidden,
        cfg.fsac_num_atoms,
        cfg.fsac_v_min,
        cfg.fsac_v_max,
        self.bound,
      ).to(device)
      kw = {"lr": cfg.fsac_lr, "betas": (0.9, 0.95)}
      wd = cfg.fsac_weight_decay
      self.opt_pi = torch.optim.AdamW(self.actor.parameters(), weight_decay=wd, **kw)
      self.opt_q = torch.optim.AdamW(self.q.parameters(), weight_decay=wd, **kw)
      self.log_alpha = torch.tensor(
        [float(np.log(cfg.fsac_alpha_init))], device=device, requires_grad=True
      )
      # holosoma builds this AdamW without weight_decay: PyTorch's default, 0.01.
      self.opt_alpha = torch.optim.AdamW([self.log_alpha], **kw)
      self.target_entropy = -float(st.N_JOINTS) * cfg.fsac_target_entropy_ratio
    else:
      raise ValueError(f"unknown algo {cfg.algo}")
    self.q_target = copy.deepcopy(self.q)
    self.grad_steps = 0
    self.env_steps = 0
    # The world model's networks are not used; free their optimizers.
    self.opt_wm = self.opt_v = None

  ##
  # Acting (Trainer.collect calls these).
  ##

  def _draw_noise_scale(self, n: int) -> torch.Tensor:
    """FastTD3's per-env exploration std (fast_td3.Actor: U(std_min, std_max), in the
    reference's [-1, 1] action units) [n, 1]."""
    cfg = self.cfg
    u = torch.rand(n, 1, device=self.device)
    return cfg.ftd3_std_min + (cfg.ftd3_std_max - cfg.ftd3_std_min) * u

  def _act(self, ring: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if self.cfg.algo == "sac":
      executed, _ = self.actor.sample(ring)
      return self.actor(ring), executed
    if self.cfg.algo == "fastsac":
      executed, _ = self.actor.sample_scaled(ring)
      return self.actor(ring), executed
    clean = self.actor(ring)
    if self.cfg.algo == "fasttd3":  # relative to the bound, as in [-1, 1] units
      std = self.noise_scale * self.bound
    else:
      std = self.cfg.action_noise
    noisy = clean + torch.randn_like(clean) * std
    return clean, torch.maximum(torch.minimum(noisy, self.bound), -self.bound)

  def _after_step(self, terminated, truncated, broken) -> None:
    self.replay.mark_terminal(terminated)
    self.env_steps += 1
    if self.noise_scale is not None:  # FastTD3: a new std where an episode ended
      ended = (terminated | truncated)[:, None]
      fresh = self._draw_noise_scale(len(ended))
      self.noise_scale = torch.where(ended, fresh, self.noise_scale)

  ##
  # Learning.
  ##

  def update(self) -> dict[str, float]:
    if self.cfg.algo in ("fasttd3", "fastsac"):
      return self._update_fast()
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
          cfg.td3_pre_tanh_penalty,
          cfg.td3_clip_weight,
          b["clip_action"],
          b["mimic"],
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

  def _update_fast(self) -> dict[str, float]:
    """FastTD3 / FastSAC: ``num_updates`` per vectorized env step, so
    ``collect_steps * num_updates`` per iteration; the delayed actor counts within each
    env step's block, as in the references."""
    cfg = self.cfg
    td3 = cfg.algo == "fasttd3"
    n = cfg.ftd3_num_updates if td3 else cfg.fsac_num_updates
    batch = cfg.ftd3_batch if td3 else cfg.fsac_batch
    gamma = cfg.ftd3_gamma if td3 else cfg.fsac_gamma
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    n_step = cfg.ftd3_n_step if td3 else 1
    for k in range(cfg.collect_steps * n):
      if n_step > 1:
        b = self.replay.transitions_n(batch, self, n_step, gamma)
      else:
        b = self.replay.transitions(batch, self)
      x0 = torch.cat([b["feats0"], b["last0"]], dim=-1)
      x1 = torch.cat([b["feats1"], b["last1"]], dim=-1)
      if self.iteration < cfg.freeze_norm_after:
        self.q.inputs.update(x0)
      w0, w1 = st.add_noise(b["window0"]), st.add_noise(b["window1"])
      reward = b["reward"].squeeze(-1)
      bootstrap = b["not_done"].squeeze(-1)
      discount = torch.full_like(reward, gamma**n_step)
      self.grad_steps += 1
      if td3:
        out = fasttd3_update(
          k % n,
          self.grad_steps,
          self.actor,
          self.q,
          self.q_target,
          self.opt_pi,
          self.opt_q,
          w0,
          x0,
          b["action"],
          w1,
          x1,
          reward,
          bootstrap,
          discount,
          self.bound,
          self.bound,
          cfg.ftd3_tau,
          cfg.ftd3_policy_noise,
          cfg.ftd3_noise_clip,
          cfg.ftd3_policy_frequency,
          n,
          cfg.td3_pre_tanh_penalty,
          cfg.td3_clip_weight if "clip_action" in b else 0.0,
          b.get("clip_action"),
          b.get("mimic"),
        )
      else:
        out = fastsac_update(
          k % n,
          self.grad_steps,
          lambda w=w1: self.actor.sample_scaled(w),
          lambda w=w0: self.actor.sample_scaled(w),
          self.q,
          self.q_target,
          self.log_alpha,
          self.opt_pi,
          self.opt_q,
          self.opt_alpha,
          x0,
          b["action"],
          x1,
          reward,
          bootstrap,
          discount,
          cfg.fsac_tau,
          self.target_entropy,
          cfg.fsac_policy_frequency,
          n,
        )
      out["Train/batch_reward"] = reward.mean().item() / self.hand.dt
      for key, v in out.items():
        sums[key] = sums.get(key, 0.0) + v
        counts[key] = counts.get(key, 0) + 1
    return {key: sums[key] / counts[key] for key in sums}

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
        "actor_target": None
        if self.actor_target is None
        else self.actor_target.state_dict(),
        "q": self.q.state_dict(),
        "q_target": self.q_target.state_dict(),
        "log_alpha": None if self.log_alpha is None else self.log_alpha.detach().cpu(),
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
