"""SuperMimic's loop for the hand (arXiv:2610.28480, docs/supermimic_plan.md).

Each iteration: (1) the policy plays in the simulator and its transitions go to a replay
buffer; (2) the world model (``model.Dynamics``) is fit to unbroken 8-step windows of the
buffer, rolled out on the logged actions; (3) the actor is improved by backpropagating the
return of imagined rollouts through the frozen world model, a critic bootstrapping the
return after ``horizon`` steps. The simulator only supplies data: the goal, the sensors
and the reward are computed from the state by ``wm.state``, the same in both worlds.

Two kinds of rollouts, in simulation and in imagination: half the hands follow the clip
(the command and the gait clock are the clip's plan; the reward adds the clip's joints and
tilt) and half get random keyboard commands (``KeyCommands``; the reward is the velocity
tracking). One actor serves both; it sees only the command, the clock, the IMU, the
encoders and its last action over five steps: what the real hand has with a keyboard.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from walking_leap.wm import state as st
from walking_leap.wm.buffer import Replay
from walking_leap.wm.commands import ClipGoals, KeyCommands, KeyCommandsCfg, key_table
from walking_leap.wm.model import Actor, Critic, Dynamics


@dataclass
class TrainCfg:
  seed: int = 42
  clip: str = "gait_smooth2"
  num_envs: int = 4096
  mimic_frac: float = (
    0.5  # of the envs (and of the imagined starts) that follow the clip
  )
  buffer_len: int = 500  # steps kept per env
  warmup_steps: int = 150  # steps replaying the clip open loop before the policy plays
  collect_steps: int = 2  # simulator steps per iteration
  action_noise: float = 0.1  # std of the noise on the executed action (action units)
  iterations: int = 20000
  max_minutes: float = 0.0  # also stop after this wall-clock time (0: no limit)
  # Policy updates per iteration on the same fitted model (1: the paper's loop). Each
  # update draws new start states from the replay.
  policy_steps: int = 1
  # World model.
  wm_hidden: tuple[int, ...] = (512, 512, 512)
  wm_lr: float = 2e-4
  wm_batches: int = 10
  wm_batch: int = 2048
  wm_window: int = 8
  # Policy.
  actor_hidden: tuple[int, ...] = (256, 128, 64)
  critic_hidden: tuple[int, ...] = (256, 128, 64)
  pi_lr: float = 2e-4
  pi_batch: int = 4096
  horizon: int = 32
  gamma: float = 0.99
  lam: float = 0.95
  grad_norm: float = 1.0
  grad_value: float = 0.1  # per-element clip of the actor's gradient
  critic_epochs: int = 5
  critic_minibatches: int = 4
  freeze_norm_after: int = 1000  # iterations; the input normalizers stop updating
  # Logging.
  log_every: int = 50
  save_every: int = 1000
  eval_every: int = 1000
  eval_hands: int = 8
  reward: st.RewardCfg = field(default_factory=st.RewardCfg)
  keys: KeyCommandsCfg = field(default_factory=KeyCommandsCfg)


class Trainer:
  def __init__(self, cfg: TrainCfg, device: str, run_dir: Path, wandb_run=None) -> None:
    from mjlab.envs import ManagerBasedRlEnv

    from walking_leap.motion_cfg import walking_leap_wm_env_cfg

    self.cfg, self.device, self.run_dir, self.wandb = cfg, device, run_dir, wandb_run
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    env_cfg = walking_leap_wm_env_cfg(clip=cfg.clip)
    env_cfg.scene.num_envs = cfg.num_envs
    env_cfg.seed = cfg.seed
    self.env = ManagerBasedRlEnv(env_cfg, device=device)
    self.hand = st.Hand.from_env(self.env).to(device)
    self.motion = self.env.command_manager.get_term("motion")
    self.n_mimic = int(round(cfg.num_envs * cfg.mimic_frac))
    self.n_random = cfg.num_envs - self.n_mimic
    self.clip = ClipGoals(cfg.clip, device)
    table = key_table(cfg.clip)
    self.keys = KeyCommands(self.n_random, self.hand.dt, cfg.keys, device, table)
    self.dyn = Dynamics(cfg.wm_hidden).to(device)
    self.actor = Actor(cfg.actor_hidden).to(device)
    self.critic = Critic(cfg.critic_hidden).to(device)
    self.opt_wm = torch.optim.Adam(self.dyn.parameters(), lr=cfg.wm_lr)
    self.opt_pi = torch.optim.Adam(
      self.actor.parameters(), lr=cfg.pi_lr, betas=(0.9, 0.95)
    )
    self.opt_v = torch.optim.Adam(self.critic.parameters(), lr=cfg.pi_lr)
    self.replay = Replay(cfg.num_envs, cfg.buffer_len, device)
    self.v_max = cfg.reward.max_step_reward() / (1.0 - cfg.gamma)
    self.iteration = 0
    self.calibrated = False
    self._eval_env = None
    self._reset_play()

  ##
  # Simulator side.
  ##

  def _goals(self) -> tuple[torch.Tensor, ...]:
    """Command, clock, the clip's joints and "down", and 1 where the env follows the clip,
    for the step the envs are at."""
    cmd_c, clk_c, ref_q, ref_g = self.clip.at(self.motion.time_steps)
    cmd_k, clk_k = self.keys.step()
    m = self.n_mimic
    command = torch.cat([cmd_c[:m], cmd_k])
    clock = torch.cat([clk_c[:m], clk_k])
    mimic = torch.zeros(self.cfg.num_envs, device=self.device)
    mimic[:m] = 1.0
    return command, clock, ref_q, ref_g, mimic

  def _reset_play(self) -> None:
    n = self.cfg.num_envs
    self.env.reset()
    self.state = st.read_state(self.env)
    self.last_action = torch.zeros(n, st.N_JOINTS, device=self.device)
    self.ep_step = torch.zeros(n, dtype=torch.long, device=self.device)
    self.keys.reset()
    self.command, self.clock, self.ref_q, self.ref_g, self.mimic = self._goals()
    self.frame_idx = self.motion.time_steps.clone()
    self.ring = None
    self._first = torch.ones(n, dtype=torch.bool, device=self.device)

  def _push_frame(self) -> None:
    frame = st.add_noise(
      st.frame(self.state, self.last_action, self.command, self.clock, self.hand)
    )
    if self.ring is None:
      self.ring = frame[:, None].repeat(1, st.HISTORY, 1)
    else:
      self.ring = torch.cat([self.ring[:, 1:], frame[:, None]], dim=1)
      self.ring[self._first] = frame[self._first][:, None]
    self._first[:] = False

  def _act(self, ring: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The policy's own action and the one the simulator runs (with exploration noise).
    A hook: the model-free baselines (``walking_leap.mf``) explore their own way."""
    clean = self.actor(ring)
    return clean, clean + torch.randn_like(clean) * self.cfg.action_noise

  def _after_step(
    self, terminated: torch.Tensor, truncated: torch.Tensor, broken: torch.Tensor
  ) -> None:
    """Called after each simulator step of ``collect``; a hook for the baselines, whose
    replay records which stored step ended in a fall."""

  @torch.no_grad()
  def collect(self, steps: int, replay_clip: bool = False) -> dict[str, float]:
    """Play ``steps`` steps; ``replay_clip``: command the clip's own joints open loop
    (the warm-up, which gives the world model walking data before any policy exists)."""
    stats = {
      "reward_mimic": 0.0,
      "reward_random": 0.0,
      "lin_err": 0.0,
      "yaw_err": 0.0,
      "falls": 0.0,
    }
    for _ in range(steps):
      self._push_frame()
      if self.iteration < self.cfg.freeze_norm_after:
        self.actor.inputs.update(st.actor_input(self.ring))
      if replay_clip:
        nxt = (self.motion.time_steps + 1).clamp(max=self.clip.frames - 1)
        clean = (self.clip.joint_pos[nxt] - self.hand.default) / self.hand.scale
        executed = clean + torch.randn_like(clean) * self.cfg.action_noise
      else:
        clean, executed = self._act(self.ring)
      self.replay.insert(
        clip_frame=self.frame_idx,
        ep_step=self.ep_step,
        state=self.state,
        action=executed,
        last_action=self.last_action,
        command=self.command,
        clock=self.clock,
      )
      _, _, terminated, truncated, _ = self.env.step(executed)
      done = terminated | truncated
      new_frames = self.motion.time_steps.clone()
      jumped = (new_frames != self.frame_idx + 1) & ~done
      broken = done | jumped
      self._after_step(terminated, truncated, broken)
      ids = torch.nonzero(done[self.n_mimic :]).squeeze(-1)
      self.keys.reset(ids)
      self.state = st.read_state(self.env)
      self.command, self.clock, self.ref_q, self.ref_g, self.mimic = self._goals()
      self.frame_idx = new_frames
      self.ep_step = torch.where(
        broken, torch.zeros_like(self.ep_step), self.ep_step + 1
      )
      self.last_action = torch.where(broken[:, None], torch.zeros_like(clean), clean)
      self._first = broken
      # The same reward the imagined rollouts get, on the real state (a check on the model).
      r = (
        st.reward(
          self.state,
          executed,
          clean,
          self.command,
          self.ref_q,
          self.ref_g,
          self.mimic,
          self.cfg.reward,
          self.hand,
        )
        / self.hand.dt
      )
      lin, yaw = st.heading_velocity(self.state)
      m = self.n_mimic
      stats["reward_mimic"] += r[:m].mean().item() / steps
      stats["reward_random"] += r[m:].mean().item() / steps
      stats["lin_err"] += (lin[m:] - self.command[m:, :2]).norm(
        dim=-1
      ).mean().item() / steps
      stats["yaw_err"] += (yaw[m:] - self.command[m:, 2]).abs().mean().item() / steps
      stats["falls"] += terminated.float().mean().item() / steps
    return stats

  ##
  # World model.
  ##

  @torch.no_grad()
  def calibrate(self) -> None:
    """Scale the dynamics' outputs by the typical one-step changes of the data and start
    its input normalizer from the same data."""
    states, actions = self.replay.windows(1, 50000)
    new_sp = self.hand.next_setpoint(states[:, 0, st.SP], actions[:, 0])
    self.dyn.inputs.update(self.dyn.features(states[:, 0], new_sp, self.hand))
    self.dyn.calibrate(states[:, 0], states[:, 1])
    self.calibrated = True

  def fit_world_model(self) -> dict[str, float]:
    cfg, dyn = self.cfg, self.dyn
    dyn.train()
    out: dict[str, float] = {}
    for _ in range(cfg.wm_batches):
      states, actions = self.replay.windows(cfg.wm_window, cfg.wm_batch)
      if self.iteration < cfg.freeze_norm_after:
        new_sp = self.hand.next_setpoint(states[:, 0, st.SP], actions[:, 0])
        dyn.inputs.update(dyn.features(states[:, 0], new_sp, self.hand))
      pred = states[:, 0]
      loss = 0.0
      groups: dict[str, torch.Tensor] = {}
      for j in range(cfg.wm_window):
        pred = dyn(pred, actions[:, j], self.hand)
        terms = dyn.loss_terms(pred, states[:, j + 1])
        loss = loss + sum(terms.values()) / len(terms)
        for k, v in terms.items():
          groups[k] = groups.get(k, 0.0) + v.detach() / cfg.wm_window
      loss = loss / cfg.wm_window
      self.opt_wm.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(dyn.parameters(), 1.0)
      self.opt_wm.step()
      out = {"WM/loss": loss.item(), **{f"WM/{k}": v.item() for k, v in groups.items()}}
    return out

  ##
  # Policy through the world model.
  ##

  def _starts(self) -> dict[str, torch.Tensor]:
    cfg, m = self.cfg, self.n_mimic
    bm = int(round(cfg.pi_batch * cfg.mimic_frac))
    a = self.replay.starts(bm, self.hand, (0, m))
    b = self.replay.starts(cfg.pi_batch - bm, self.hand, (m, cfg.num_envs))
    out = {k: torch.cat([a[k], b[k]]) for k in a}
    out["mimic"] = torch.cat([torch.ones(bm), torch.zeros(cfg.pi_batch - bm)]).to(
      self.device
    )
    return out

  def improve_policy(self) -> dict[str, float]:
    cfg, hand, dyn = self.cfg, self.hand, self.dyn
    start = self._starts()
    mimic = start["mimic"]
    nb = cfg.pi_batch
    nm = int(mimic.sum().item())
    keys = KeyCommands(nb - nm, hand.dt, cfg.keys, self.device, key_table(cfg.clip))
    keys.restore(start["command"][nm:], start["clock"][nm:])
    s, last = start["state"], start["last_action"]
    window = st.add_noise(start["window"])
    command, clock = start["command"], start["clock"]
    frame = start["frame"]
    ref_q = self.clip.joint_pos[frame.clamp(max=self.clip.frames - 1)]
    ref_g = self.clip.gravity[frame.clamp(max=self.clip.frames - 1)]

    self.actor.train()
    for p in dyn.parameters():
      p.requires_grad_(False)
    ret, survival = 0.0, torch.ones(nb, device=self.device)
    feats, rewards, falls = [], [], []
    for t in range(cfg.horizon):
      feats.append(self.critic.features(s, command, clock, mimic).detach())
      a = self.actor(window)
      s = dyn(s, a, hand)
      frame = frame + 1
      cmd_c, clk_c, ref_q, ref_g = self.clip.at(frame)
      with torch.no_grad():
        cmd_k, clk_k = keys.step()
        command = torch.cat([cmd_c[:nm], cmd_k])
        clock = torch.cat([clk_c[:nm], clk_k])
      r = st.reward(s, a, last, command, ref_q, ref_g, mimic, cfg.reward, hand)
      p_fall = st.fall_probability(s, cfg.reward)
      ret = ret + cfg.gamma**t * survival * r
      survival = survival * (1.0 - p_fall)
      rewards.append(r.detach())
      falls.append(p_fall.detach())
      new = st.add_noise(st.frame(s, a, command, clock, hand))
      window = torch.cat([window[:, 1:], new[:, None]], dim=1)
      last = a
    last_feats = self.critic.features(s, command, clock, mimic)
    for p in self.critic.parameters():
      p.requires_grad_(False)
    value = self.critic(last_feats).squeeze(-1).clamp(max=self.v_max)
    ret = ret + cfg.gamma**cfg.horizon * survival * value
    loss = -ret.mean()
    self.opt_pi.zero_grad(set_to_none=True)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.grad_norm)
    for p in self.actor.parameters():
      if p.grad is not None:
        p.grad.clamp_(-cfg.grad_value, cfg.grad_value)
    self.opt_pi.step()
    for p in dyn.parameters():
      p.requires_grad_(True)
    for p in self.critic.parameters():
      p.requires_grad_(True)
    stats = self._fit_critic(feats, rewards, falls, last_feats.detach())
    steps = torch.stack(rewards)
    stats.update(
      {
        "Policy/return": ret.mean().item(),
        "Policy/reward_mimic": steps[:, :nm].mean().item() / hand.dt,
        "Policy/reward_random": steps[:, nm:].mean().item() / hand.dt,
        "Policy/grad_norm": float(grad),
        "Policy/fall_prob": torch.stack(falls).mean().item(),
      }
    )
    return stats

  def _fit_critic(self, feats, rewards, falls, last_feats) -> dict[str, float]:
    cfg = self.cfg
    x = torch.stack(feats)  # [H, B, F]
    r, p = torch.stack(rewards), torch.stack(falls)
    if self.iteration < cfg.freeze_norm_after:
      self.critic.inputs.update(x)
    with torch.no_grad():
      values = self.critic(x).squeeze(-1)
      nxt = self.critic(last_feats).squeeze(-1)
      returns = torch.empty_like(values)
      adv = torch.zeros_like(nxt)
      for t in reversed(range(cfg.horizon)):
        alive = 1.0 - p[t]
        delta = r[t] + alive * cfg.gamma * nxt - values[t]
        adv = delta + alive * cfg.gamma * cfg.lam * adv
        returns[t] = adv + values[t]
        nxt = values[t]
      returns = returns.clamp(max=self.v_max)
    xf, rf = x.flatten(0, 1), returns.flatten(0, 1)
    losses = []
    for _ in range(cfg.critic_epochs):
      perm = torch.randperm(len(rf), device=self.device)
      for idx in perm.chunk(cfg.critic_minibatches):
        loss = (self.critic(xf[idx]).squeeze(-1) - rf[idx]).pow(2).mean()
        self.opt_v.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.opt_v.step()
        losses.append(loss.detach())
    return {"Policy/value_loss": torch.stack(losses).mean().item()}

  ##
  # Evaluation: the keyboard, in the simulator, as scripts/eval_keys.py does.
  ##

  @torch.no_grad()
  def evaluate(self) -> dict[str, float]:
    """Each key held 8 s after 2 s standing, ``eval_hands`` hands each, deterministic
    actor, clean sensors. Mean velocity over the hold's last 6 s, in the palm's
    heading frame (mm/s, deg/s), and the share of hands that fell."""
    from mjlab.envs import ManagerBasedRlEnv

    from walking_leap.motion_cfg import walking_leap_wm_env_cfg

    names = ("stand", *self.keys_names())
    hands = self.cfg.eval_hands
    n = len(names) * hands
    if self._eval_env is None:
      env_cfg = walking_leap_wm_env_cfg(play=True, clip=self.cfg.clip)
      env_cfg.scene.num_envs = n
      env_cfg.seed = self.cfg.seed + 1
      self._eval_env = ManagerBasedRlEnv(env_cfg, device=self.device)
    env = self._eval_env
    env.reset()
    table = torch.cat([torch.zeros(1, 3, device=self.device), self.keys.keys])
    command = table.repeat_interleave(hands, dim=0)
    periods = torch.cat(
      [torch.ones(1, device=self.device), self.keys.periods]
    ).repeat_interleave(hands)
    state = st.read_state(env)
    last = torch.zeros(n, st.N_JOINTS, device=self.device)
    ring, phase = None, torch.zeros(n, device=self.device)
    fell = torch.zeros(n, dtype=torch.bool, device=self.device)
    lin_sum = torch.zeros(n, 2, device=self.device)
    yaw_sum = torch.zeros(n, device=self.device)
    count = 0
    for step in range(500):  # 10 s
      holding = step >= 100
      cmd = command * float(holding)
      angle = 2 * math.pi * phase
      clock = torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1)
      clock = torch.where(
        cmd.abs().sum(1, keepdim=True) > 0,
        clock,
        torch.tensor([0.0, 1.0], device=self.device),
      )
      phase = torch.where(
        cmd.abs().sum(1) > 0,
        (phase + self.hand.dt / periods) % 1.0,
        torch.zeros_like(phase),
      )
      frame = st.frame(state, last, cmd, clock, self.hand)
      ring = (
        frame[:, None].repeat(1, st.HISTORY, 1)
        if ring is None
        else torch.cat([ring[:, 1:], frame[:, None]], 1)
      )
      clean = self.actor(ring)
      _, _, term, trunc, _ = env.step(clean)
      fell |= term
      state = st.read_state(env)
      last = clean
      if step >= 200:  # skip the first 2 s of the hold, while it settles into the key
        lin, yaw = st.heading_velocity(state)
        alive = (~fell).float()
        lin_sum += lin * alive[:, None]
        yaw_sum += yaw * alive
        count += 1
    out: dict[str, float] = {}
    lin = (lin_sum / max(count, 1)).view(len(names), hands, 2).mean(1) * 1000.0
    yaw = (yaw_sum / max(count, 1)).view(len(names), hands).mean(1) * 180.0 / math.pi
    falls = fell.float().view(len(names), hands).mean(1)
    for i, name in enumerate(names):
      if name.startswith("turn"):
        out[f"Eval/{name}_deg_s"] = yaw[i].item()
      elif name in ("left", "right"):
        out[f"Eval/{name}_mm_s"] = lin[i, 1].item()
      else:
        out[f"Eval/{name}_mm_s"] = lin[i, 0].item()
      out[f"Eval/{name}_falls"] = falls[i].item()
    return out

  @staticmethod
  def keys_names() -> tuple[str, ...]:
    from walking_leap.wm.commands import KEYS

    return KEYS

  ##
  # The loop.
  ##

  def save(self) -> Path:
    path = self.run_dir / f"model_{self.iteration}.pt"
    torch.save(
      {
        "iteration": self.iteration,
        "cfg": asdict(self.cfg),
        "dyn": self.dyn.state_dict(),
        "actor": self.actor.state_dict(),
        "critic": self.critic.state_dict(),
        "opt_wm": self.opt_wm.state_dict(),
        "opt_pi": self.opt_pi.state_dict(),
        "opt_v": self.opt_v.state_dict(),
        "calibrated": self.calibrated,
      },
      path,
    )
    from walking_leap.wm.export import export_velocity_policy

    export_velocity_policy(
      self.actor,
      self.hand,
      key_table(self.cfg.clip),
      self.run_dir / f"policy_{self.iteration}.npz",
    )
    return path

  def load(self, path: Path) -> None:
    ckpt = torch.load(path, map_location=self.device)
    self.dyn.load_state_dict(ckpt["dyn"])
    self.actor.load_state_dict(ckpt["actor"])
    self.critic.load_state_dict(ckpt["critic"])
    self.opt_wm.load_state_dict(ckpt["opt_wm"])
    self.opt_pi.load_state_dict(ckpt["opt_pi"])
    self.opt_v.load_state_dict(ckpt["opt_v"])
    self.iteration = ckpt["iteration"]
    self.calibrated = ckpt["calibrated"]

  def log(self, metrics: dict[str, float]) -> None:
    with open(self.run_dir / "metrics.jsonl", "a") as f:
      f.write(json.dumps({"iteration": self.iteration, **metrics}) + "\n")
    if self.wandb is not None:
      self.wandb.log(metrics, step=self.iteration)

  def train(self, on_save=None) -> None:
    cfg = self.cfg
    start = time.time()
    if len(self.replay) == 0:
      print(f"warm-up: {cfg.warmup_steps} steps replaying the clip", flush=True)
      self.collect(cfg.warmup_steps, replay_clip=True)
    if not self.calibrated:
      self.calibrate()
      for _ in range(200):  # a first fit before the policy is asked to trust the model
        self.fit_world_model()
    metrics: dict[str, float] = {}
    while self.iteration < cfg.iterations:
      if cfg.max_minutes and (time.time() - start) / 60.0 >= cfg.max_minutes:
        break
      stats = self.collect(cfg.collect_steps)
      wm = self.fit_world_model()
      for _ in range(cfg.policy_steps):
        pi = self.improve_policy()
      self.iteration += 1
      if self.iteration % cfg.log_every == 0:
        metrics = {
          **{f"Sim/{k}": v for k, v in stats.items()},
          **wm,
          **pi,
          "Time/elapsed_min": (time.time() - start) / 60.0,
        }
        self.log(metrics)
        print(
          f"it {self.iteration}  wm {wm['WM/loss']:.3f}  sim reward {stats['reward_mimic']:.2f}/"
          f"{stats['reward_random']:.2f}  imagined {pi['Policy/reward_mimic']:.2f}/"
          f"{pi['Policy/reward_random']:.2f}  lin_err {stats['lin_err'] * 1000:.1f} mm/s  "
          f"falls {stats['falls']:.4f}  {metrics['Time/elapsed_min']:.1f} min",
          flush=True,
        )
      if self.iteration % cfg.eval_every == 0:
        ev = self.evaluate()
        self.log(ev)
        print(
          "eval",
          {k: round(v, 2) for k, v in ev.items() if not k.endswith("falls")},
          flush=True,
        )
      if self.iteration % cfg.save_every == 0:
        self.save()
        if on_save is not None:
          on_save()
    self.save()
    if on_save is not None:
      on_save()
