"""VIPO (verified-imagination policy optimization), an internal experiment: PPO in the
simulator plus a first-order gradient through a learned world model, weighted by how
well the model predicts the simulator steps PPO has just collected.

Each iteration:

1. PPO's rollout (24 simulator steps of every hand), also stored in a short replay.
2. Verification: the world model's 8-step error on stretches of that replay, measured
   before the model is fitted to them. The weight of the imagined gradient is
   ``alpha = min(1, reference error / error)``, with the reference a running median.
3. A few fits of the world model on the same replay (no simulator steps of its own).
4. PPO's update, unchanged.
5. ``imagine_steps`` first-order steps: from stored simulator states, a short imagined
   rollout with the deterministic actor, the reward of ``wm.state.reward`` and PPO's
   critic at the end, backpropagated through the frozen model (as SuperMimic's
   ``improve_policy``, without its critic fit). A step that moves the policy's mean by
   more than PPO's KL target on the start states is undone and the step size halved.

With ``alpha`` at 0 this is PPO; the model is an accelerator the simulator checks, not
the only source of the gradient.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass

import torch

from walking_leap.mf.ppo import PPOCfg, PPOTrainer
from walking_leap.wm import state as st
from walking_leap.wm.buffer import Replay
from walking_leap.wm.commands import KeyCommands, key_table


@dataclass
class VIPOCfg(PPOCfg):
  buffer_len: int = 96  # four rollouts
  wm_batches: int = 5  # fits per iteration
  first_fits: int = 150  # before the model's gradient is used
  freeze_norm_after: int = 200  # iterations; the model's input normalizer
  imagine_steps: int = 2  # first-order steps per iteration
  imagine_horizon: int = 16
  imagine_lr: float = 2e-4
  alpha_max: float = 1.0
  fixed_alpha: float = -1.0  # >= 0: no verification, this weight


class VIPOTrainer(PPOTrainer):
  cfg: VIPOCfg

  def __init__(self, cfg: VIPOCfg, device: str, run_dir, wandb_run=None):
    super().__init__(cfg, device, run_dir, wandb_run)
    self.replay = Replay(cfg.num_envs, cfg.buffer_len, device)
    self.opt_wm = torch.optim.Adam(self.dyn.parameters(), lr=cfg.wm_lr)
    self.opt_im = torch.optim.Adam(
      self.actor.parameters(), lr=cfg.imagine_lr, betas=(0.9, 0.95)
    )
    self.im_lr = cfg.imagine_lr
    self._pending: list[dict[str, torch.Tensor]] = []
    self._errors: list[float] = []

  def _push_frame(self) -> None:
    # What the replay needs of the step about to be played (its action comes after).
    self._pending.append({
      "state": self.state.clone(),
      "last_action": self.last_action.clone(),
      "command": self.command.clone(),
      "clock": self.clock.clone(),
      "clip_frame": self.frame_idx.clone(),
      "ep_step": self.ep_step.clone(),
    })
    super()._push_frame()

  def rollout(self):
    self._pending.clear()
    data, stats = super().rollout()
    for t, p in enumerate(self._pending):
      self.replay.insert(
        clip_frame=p["clip_frame"],
        ep_step=p["ep_step"],
        state=p["state"],
        action=data["action"][t],
        last_action=p["last_action"],
        command=p["command"],
        clock=p["clock"],
      )
    return data, stats

  @torch.no_grad()
  def model_error(self) -> float:
    """The model's 8-step error on stored simulator stretches (the fit's own loss)."""
    cfg, dyn = self.cfg, self.dyn
    states, actions = self.replay.windows(cfg.wm_window, 4096)
    pred, loss = states[:, 0], 0.0
    for j in range(cfg.wm_window):
      pred = dyn(pred, actions[:, j], self.hand)
      terms = dyn.loss_terms(pred, states[:, j + 1])
      loss = loss + sum(terms.values()) / len(terms)
    return float(loss / cfg.wm_window)

  def _alpha(self, err: float) -> float:
    cfg = self.cfg
    if cfg.fixed_alpha >= 0.0:
      return cfg.fixed_alpha
    self._errors.append(err)
    ref = statistics.median(self._errors[-200:])
    return cfg.alpha_max * min(1.0, ref / max(err, 1e-12))

  def imagine(self, alpha: float) -> dict[str, float]:
    cfg, hand, dyn = self.cfg, self.hand, self.dyn
    out = {"Imagine/alpha": alpha, "Imagine/undone": 0.0, "Imagine/return": 0.0}
    if alpha <= 0.0:
      return out
    for p in (*dyn.parameters(), *self.critic.parameters()):
      p.requires_grad_(False)
    std = self.log_std.exp().detach()
    for _ in range(cfg.imagine_steps):
      start = self._starts()
      mimic = start["mimic"]
      nb, nm = cfg.pi_batch, int(mimic.sum().item())
      keys = KeyCommands(nb - nm, hand.dt, cfg.keys, self.device, key_table(cfg.clip))
      keys.restore(start["command"][nm:], start["clock"][nm:])
      s, last = start["state"], start["last_action"]
      window0 = st.add_noise(start["window"])
      window, command, clock, frame = window0, start["command"], start["clock"], start["frame"]
      with torch.no_grad():
        mu_old = self.actor(window0)
      before = [p.detach().clone() for p in self.actor.parameters()]
      ret, survival = 0.0, torch.ones(nb, device=self.device)
      for t in range(cfg.imagine_horizon):
        a = self.actor(window)
        s = dyn(s, a, hand)
        frame = frame + 1
        cmd_c, clk_c, ref_q, ref_g = self.clip.at(frame)
        with torch.no_grad():
          cmd_k, clk_k = keys.step()
          command = torch.cat([cmd_c[:nm], cmd_k])
          clock = torch.cat([clk_c[:nm], clk_k])
        r = st.reward(s, a, last, command, ref_q, ref_g, mimic, cfg.reward, hand)
        ret = ret + cfg.gamma**t * survival * r
        survival = survival * (1.0 - st.fall_probability(s, cfg.reward))
        new = st.add_noise(st.frame(s, a, command, clock, hand))
        window = torch.cat([window[:, 1:], new[:, None]], dim=1)
        last = a
      value = self.critic(self.critic.features(s, command, clock, mimic)).squeeze(-1)
      ret = ret + cfg.gamma**cfg.imagine_horizon * survival * value.clamp(max=self.v_max)
      loss = -alpha * ret.mean()
      for g in self.opt_im.param_groups:
        g["lr"] = self.im_lr
      self.opt_im.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.grad_norm)
      for p in self.actor.parameters():
        if p.grad is not None:
          p.grad.clamp_(-cfg.grad_value, cfg.grad_value)
      self.opt_im.step()
      with torch.no_grad():  # trust region: PPO's KL target, on the start states
        kl = (((self.actor(window0) - mu_old) ** 2) / (2.0 * std**2)).sum(-1).mean()
        if not torch.isfinite(kl) or kl > cfg.desired_kl:
          for p, b in zip(self.actor.parameters(), before, strict=True):
            p.copy_(b)
          self.im_lr = max(1e-6, self.im_lr / 2.0)
          out["Imagine/undone"] += 1.0 / cfg.imagine_steps
        elif kl < cfg.desired_kl / 4.0:
          self.im_lr = min(cfg.imagine_lr, self.im_lr * 1.2)
      out["Imagine/return"] += ret.mean().item() / cfg.imagine_steps
      out["Imagine/kl"] = float(kl)
      self.grad_steps += 1
    for p in (*dyn.parameters(), *self.critic.parameters()):
      p.requires_grad_(True)
    out["Imagine/lr"] = self.im_lr
    return out

  def train(self, on_save=None) -> None:
    cfg = self.cfg
    start = time.time()

    def minutes() -> float:
      return (time.time() - start) / 60.0

    last_eval = 0.0
    while minutes() < cfg.max_minutes:
      data, stats = self.rollout()
      if not self.calibrated:
        self.calibrate()
        self.calibrated = True
        for _ in range(cfg.first_fits):
          self.fit_world_model()
      err = self.model_error()
      alpha = self._alpha(err)
      wm = self.fit_world_model()
      up = self.update(data)
      im = self.imagine(alpha)
      self.iteration += 1
      metrics = {
        **{f"Sim/{k}": v for k, v in stats.items()},
        **up,
        **im,
        "WM/loss": wm["WM/loss"],
        "WM/check_error": err,
        "Steps/env_steps": float(self.env_steps * cfg.num_envs),
        "Steps/grad_steps": float(self.grad_steps),
        "Time/elapsed_min": minutes(),
      }
      self.log(metrics)
      if self.iteration % 10 == 0:
        print(
          f"[vipo] it {self.iteration}  sim reward {stats['reward_mimic']:.2f}/"
          f"{stats['reward_random']:.2f}  check {err:.4f}  alpha {alpha:.2f}  "
          f"undone {im['Imagine/undone']:.1f}  std {up['Policy/std']:.3f}  "
          f"{minutes():.1f} min",
          flush=True,
        )
      if minutes() - last_eval >= cfg.eval_every_min:
        last_eval = minutes()
        self._evaluate_and_save(minutes(), on_save)
    self._evaluate_and_save(minutes(), on_save)
