"""PPO on the world-model task: the same simulator, commands, reward, actor input and
critic features as ``wm.trainer.Trainer``; the actor's gradient comes from sampled
actions weighted by their advantage.

The algorithm and its settings are those of the repository's RSL-RL teachers
(``agent_cfg.walking_leap_ppo_runner_cfg``: 24 steps per hand and iteration, GAE
gamma 0.99 / lambda 0.95, clip 0.2, clipped value loss with weight 1.0, entropy 0.005,
5 epochs of 4 minibatches, Adam 1e-3 adapted to a KL of 0.01, gradient norm 1.0, a
state-independent Gaussian with initial std 1.0, actor and critic 256-128-64 ELU),
written here because the reward and the inputs come from ``wm.state`` rather than from
an mjlab task. The clipped surrogate is the one of nikhilbarhate99/PPO-PyTorch (checked
in ``tests/test_mf.py``). Steps that end in a fall are terminal with reward 0; at a
timeout or a jump of the clip the value of the step's state is added to its reward, as
RSL-RL does for timeouts. Training stops after ``max_minutes`` of wall-clock time.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from walking_leap.mf.nets import export_policy
from walking_leap.wm import state as st
from walking_leap.wm.commands import key_table
from walking_leap.wm.model import Critic
from walking_leap.wm.trainer import TrainCfg, Trainer


@dataclass
class PPOCfg(TrainCfg):
  max_minutes: float = (
    240.0  # 4 H100 hours, the same for every method (Dec 9, cut from 6 h)
  )
  eval_every_min: float = 10.9
  steps_per_env: int = 24
  epochs: int = 5
  minibatches: int = 4
  lr: float = 1e-3
  desired_kl: float = 0.01
  clip_param: float = 0.2
  value_coef: float = 1.0
  entropy_coef: float = 0.005
  max_grad_norm: float = 1.0
  init_std: float = 1.0
  # The input normalizers stop updating after this many simulator steps per hand: the
  # world model's 1000 iterations x 2 steps.
  freeze_norm_after_steps: int = 2000


def ppo_surrogate(
  logp: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor, clip: float
) -> torch.Tensor:
  """The clipped surrogate loss, -min(r A, clip(r, 1-e, 1+e) A), per sample (the
  policy term of PPO-PyTorch's ``PPO.update``)."""
  ratios = torch.exp(logp - old_logp)
  surr1 = ratios * adv
  surr2 = torch.clamp(ratios, 1 - clip, 1 + clip) * adv
  return -torch.min(surr1, surr2)


class PPOTrainer(Trainer):
  cfg: PPOCfg

  def __init__(self, cfg: PPOCfg, device: str, run_dir: Path, wandb_run=None):
    super().__init__(cfg, device, run_dir, wandb_run)
    self.log_std = torch.nn.Parameter(
      torch.full((st.N_JOINTS,), float(torch.tensor(cfg.init_std).log()), device=device)
    )
    self.params = [*self.actor.parameters(), self.log_std, *self.critic.parameters()]
    self.opt = torch.optim.Adam(self.params, lr=cfg.lr)
    self.lr = cfg.lr
    self.env_steps = 0  # per hand
    self.grad_steps = 0
    # Unused here: the world model, its optimizer and the replay.
    self.opt_wm = self.opt_pi = self.opt_v = None
    self.replay = None

  def _frozen(self) -> bool:
    return self.env_steps >= self.cfg.freeze_norm_after_steps

  @torch.no_grad()
  def rollout(self) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    cfg, n, T = self.cfg, self.cfg.num_envs, self.cfg.steps_per_env
    buf = {
      "window": [],
      "feats": [],
      "action": [],
      "logp": [],
      "value": [],
      "mu": [],
      "reward": [],
      "done": [],
    }
    stats = {
      k: 0.0 for k in ("reward_mimic", "reward_random", "lin_err", "yaw_err", "falls")
    }
    m = self.n_mimic
    std = self.log_std.exp().expand(n, -1)
    for _ in range(T):
      self._push_frame()
      feats = Critic.features(self.state, self.command, self.clock, self.mimic)
      if not self._frozen():
        self.actor.inputs.update(st.actor_input(self.ring))
        self.critic.inputs.update(feats)
      mu = self.actor(self.ring)
      action = mu + std * torch.randn_like(mu)
      logp = torch.distributions.Normal(mu, std).log_prob(action).sum(-1)
      value = self.critic(feats).squeeze(-1)
      last_clean = self.last_action
      _, _, terminated, truncated, _ = self.env.step(action)
      done = terminated | truncated
      new_frames = self.motion.time_steps.clone()
      jumped = (new_frames != self.frame_idx + 1) & ~done
      broken = done | jumped
      self.keys.reset(torch.nonzero(done[m:]).squeeze(-1))
      self.state = st.read_state(self.env)
      self.command, self.clock, self.ref_q, self.ref_g, self.mimic = self._goals()
      self.frame_idx = new_frames
      self.ep_step = torch.where(
        broken, torch.zeros_like(self.ep_step), self.ep_step + 1
      )
      self.last_action = torch.where(broken[:, None], torch.zeros_like(mu), mu)
      self._first = broken
      reward = st.reward(
        self.state,
        action,
        last_clean,
        self.command,
        self.ref_q,
        self.ref_g,
        self.mimic,
        cfg.reward,
        self.hand,
      )
      reward = torch.where(terminated, torch.zeros_like(reward), reward)
      reward = reward + cfg.gamma * value * ((truncated | jumped) & ~terminated).float()
      for k, v in (
        ("window", self.ring.clone()),
        ("feats", feats),
        ("action", action),
        ("logp", logp),
        ("value", value),
        ("mu", mu),
        ("reward", reward),
        ("done", broken.float()),
      ):
        buf[k].append(v)
      # The same simulator statistics as Trainer.collect logs.
      r = (
        st.reward(
          self.state,
          action,
          mu,
          self.command,
          self.ref_q,
          self.ref_g,
          self.mimic,
          cfg.reward,
          self.hand,
        )
        / self.hand.dt
      )
      lin, yaw = st.heading_velocity(self.state)
      stats["reward_mimic"] += r[:m].mean().item() / T
      stats["reward_random"] += r[m:].mean().item() / T
      stats["lin_err"] += (lin[m:] - self.command[m:, :2]).norm(
        dim=-1
      ).mean().item() / T
      stats["yaw_err"] += (yaw[m:] - self.command[m:, 2]).abs().mean().item() / T
      stats["falls"] += terminated.float().mean().item() / T
      self.env_steps += 1
    data = {k: torch.stack(v) for k, v in buf.items()}
    last_feats = Critic.features(self.state, self.command, self.clock, self.mimic)
    next_value = self.critic(last_feats).squeeze(-1)
    adv = torch.zeros_like(next_value)
    advantages = torch.empty_like(data["reward"])
    for t in reversed(range(T)):
      not_done = 1.0 - data["done"][t]
      delta = data["reward"][t] + cfg.gamma * next_value * not_done - data["value"][t]
      adv = delta + cfg.gamma * cfg.lam * not_done * adv
      advantages[t] = adv
      next_value = data["value"][t]
    data["returns"] = advantages + data["value"]
    data["adv"] = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    return data, stats

  def update(self, data: dict[str, torch.Tensor]) -> dict[str, float]:
    cfg = self.cfg
    flat = {k: v.flatten(0, 1) for k, v in data.items()}
    total = flat["reward"].shape[0]
    old_std = self.log_std.exp().detach()
    sums = {
      "Loss/surrogate": 0.0,
      "Loss/value": 0.0,
      "Policy/entropy": 0.0,
      "Policy/kl": 0.0,
    }
    count = 0
    for _ in range(cfg.epochs):
      perm = torch.randperm(total, device=self.device)
      for idx in perm.chunk(cfg.minibatches):
        mu = self.actor(flat["window"][idx])
        std = self.log_std.exp().expand_as(mu)
        dist = torch.distributions.Normal(mu, std)
        logp = dist.log_prob(flat["action"][idx]).sum(-1)
        entropy = dist.entropy().sum(-1)
        with torch.no_grad():  # adaptive learning rate (RSL-RL)
          old_mu = flat["mu"][idx]
          kl = (
            (
              torch.log(std / old_std)
              + (old_std**2 + (old_mu - mu) ** 2) / (2.0 * std**2)
              - 0.5
            )
            .sum(-1)
            .mean()
          )
          if kl > 2.0 * cfg.desired_kl:
            self.lr = max(1e-5, self.lr / 1.5)
          elif 0.0 < kl < cfg.desired_kl / 2.0:
            self.lr = min(1e-2, self.lr * 1.5)
          for g in self.opt.param_groups:
            g["lr"] = self.lr
        surrogate = ppo_surrogate(
          logp, flat["logp"][idx], flat["adv"][idx], cfg.clip_param
        ).mean()
        value = self.critic(flat["feats"][idx]).squeeze(-1)
        old_value, ret = flat["value"][idx], flat["returns"][idx]
        clipped = old_value + (value - old_value).clamp(-cfg.clip_param, cfg.clip_param)
        value_loss = torch.max((value - ret) ** 2, (clipped - ret) ** 2).mean()
        loss = (
          surrogate + cfg.value_coef * value_loss - cfg.entropy_coef * entropy.mean()
        )
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm)
        self.opt.step()
        self.grad_steps += 1
        count += 1
        sums["Loss/surrogate"] += surrogate.item()
        sums["Loss/value"] += value_loss.item()
        sums["Policy/entropy"] += entropy.mean().item()
        sums["Policy/kl"] += kl.item()
    out = {k: v / count for k, v in sums.items()}
    out["Policy/std"] = self.log_std.exp().mean().item()
    out["Policy/lr"] = self.lr
    return out

  def save(self) -> Path:
    path = self.run_dir / f"model_{self.iteration}.pt"
    torch.save(
      {
        "iteration": self.iteration,
        "cfg": asdict(self.cfg),
        "actor": self.actor.state_dict(),
        "critic": self.critic.state_dict(),
        "log_std": self.log_std.detach().cpu(),
        "env_steps": self.env_steps,
        "grad_steps": self.grad_steps,
      },
      path,
    )
    export_policy(
      self.actor,
      self.hand,
      key_table(self.cfg.clip),
      self.run_dir / f"policy_{self.iteration}.npz",
      None,
      source=f'{{"algo": "ppo", "iteration": {self.iteration}}}',
    )
    return path

  def train(self, on_save=None) -> None:
    cfg = self.cfg
    start = time.time()

    def minutes() -> float:
      return (time.time() - start) / 60.0

    last_eval = 0.0
    while minutes() < cfg.max_minutes:
      data, stats = self.rollout()
      up = self.update(data)
      self.iteration += 1
      metrics = {
        **{f"Sim/{k}": v for k, v in stats.items()},
        **up,
        "Steps/env_steps": float(self.env_steps * cfg.num_envs),
        "Steps/grad_steps": float(self.grad_steps),
        "Time/elapsed_min": minutes(),
      }
      self.log(metrics)
      if self.iteration % 10 == 0:
        print(
          f"[ppo] it {self.iteration}  sim reward {stats['reward_mimic']:.2f}/"
          f"{stats['reward_random']:.2f}  value {up['Loss/value']:.4f}  "
          f"std {up['Policy/std']:.3f}  lr {self.lr:.1e}  falls {stats['falls']:.4f}  "
          f"{minutes():.1f} min",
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
