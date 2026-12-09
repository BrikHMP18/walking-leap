"""Golden tests: the model-free update rules of src/walking_leap/mf against the reference
implementations kept as submodules in third_party/ (sfujim/TD3, denisyarats/pytorch_sac,
nikhilbarhate99/PPO-PyTorch), run on the references' own networks and the same data.

CPU only. pytorch_sac imports hydra, gym and dmc2gym at import time; when they are not
installed they are replaced by empty stub modules while its files are imported (only
the networks, SquashedNormal, soft_update_params and SACAgent.update are used here, none
of which touch them). Its top-level module names (``utils``, ``agent``) are removed from
``sys.modules`` afterwards so that they cannot shadow other tests' imports. No bytecode
is written while the references load, so the submodules' work trees stay clean.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import importlib
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from walking_leap.mf.nets import soft_update, squashed_sample
from walking_leap.mf.offpolicy import sac_update, td3_update
from walking_leap.mf.ppo import ppo_surrogate

THIRD = Path(__file__).resolve().parents[1] / "third_party"
CPU = torch.device("cpu")
# Both sides run the same float32 operations in the same order on the CPU, so they
# should agree to the last bit; the tolerance only leaves room for library changes.
ATOL = 1e-6


##
# Loading the references.
##


@contextlib.contextmanager
def no_bytecode():
  old, sys.dont_write_bytecode = sys.dont_write_bytecode, True
  try:
    yield
  finally:
    sys.dont_write_bytecode = old


@functools.cache
def ref_td3() -> types.ModuleType:
  spec = importlib.util.spec_from_file_location("ref_td3", THIRD / "TD3" / "TD3.py")
  mod = importlib.util.module_from_spec(spec)
  with no_bytecode():
    spec.loader.exec_module(mod)
  mod.device = CPU  # module-level device, read by TD3.__init__
  return mod


_SAC_MODULES = ("utils", "agent", "agent.actor", "agent.critic", "agent.sac")
_SAC_STUBS = ("hydra", "hydra.utils", "gym", "dmc2gym")


@functools.cache
def ref_sac() -> types.SimpleNamespace:
  root = str(THIRD / "pytorch_sac")
  names = _SAC_MODULES + _SAC_STUBS
  saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
  sys.path.insert(0, root)
  try:
    if importlib.util.find_spec("hydra") is None:
      hydra = types.ModuleType("hydra")
      hydra.utils = types.ModuleType("hydra.utils")

      def instantiate(*args, **kwargs):
        raise RuntimeError("hydra is stubbed in tests/test_mf.py")

      hydra.utils.instantiate = instantiate
      sys.modules["hydra"], sys.modules["hydra.utils"] = hydra, hydra.utils
    for name in ("gym", "dmc2gym"):
      if importlib.util.find_spec(name) is None:
        sys.modules[name] = types.ModuleType(name)
    with no_bytecode():
      return types.SimpleNamespace(
        utils=importlib.import_module("utils"),
        actor=importlib.import_module("agent.actor"),
        critic=importlib.import_module("agent.critic"),
        sac=importlib.import_module("agent.sac"),
      )
  finally:
    sys.path.remove(root)
    for n in names:
      sys.modules.pop(n, None)
    sys.modules.update(saved)


def ref_ppo_surrogate(
  logprobs: torch.Tensor,
  old_logprobs: torch.Tensor,
  advantages: torch.Tensor,
  eps_clip: float,
) -> torch.Tensor:
  """The policy term of PPO-PyTorch's ``PPO.update``, executed from its source lines
  (``ratios``, ``surr1``, ``surr2``) and then ``-torch.min(surr1, surr2)`` as in its
  loss line. Importing PPO.py itself would print the device banner and is not needed."""
  lines = [
    ln.strip() for ln in (THIRD / "PPO-PyTorch" / "PPO.py").read_text().splitlines()
  ]
  body = [ln for ln in lines if ln.startswith(("ratios =", "surr1 =", "surr2 ="))]
  assert body == [
    "ratios = torch.exp(logprobs - old_logprobs.detach())",
    "surr1 = ratios * advantages",
    "surr2 = torch.clamp(ratios, 1-self.eps_clip, 1+self.eps_clip) * advantages",
  ]
  assert any(ln.startswith("loss = -torch.min(surr1, surr2) +") for ln in lines)
  ns = {
    "torch": torch,
    "logprobs": logprobs,
    "old_logprobs": old_logprobs,
    "advantages": advantages,
    "self": types.SimpleNamespace(eps_clip=eps_clip),
  }
  exec("\n".join(body), ns)
  return -torch.min(ns["surr1"], ns["surr2"])


##
# Helpers.
##


class RecordingLogger:
  """pytorch_sac's logger interface: keeps the scalars of ``log``, ignores the rest."""

  def __init__(self) -> None:
    self.scalars: dict[str, float] = {}

  def log(self, key: str, value, step: int) -> None:
    self.scalars[key] = float(torch.as_tensor(value).detach())

  def log_histogram(self, *args, **kwargs) -> None:
    pass

  def log_param(self, *args, **kwargs) -> None:
    pass


class FixedReplay:
  """A replay-buffer stub whose ``sample`` returns the batch it was last given."""

  def __init__(self) -> None:
    self.batch: tuple[torch.Tensor, ...] = ()

  def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
    assert batch_size == self.batch[0].shape[0]
    return self.batch


def snapshot(module: nn.Module) -> list[torch.Tensor]:
  return [p.detach().clone() for p in module.parameters()]


def changed(module: nn.Module, before: list[torch.Tensor]) -> bool:
  return any(
    not torch.equal(p, b) for p, b in zip(module.parameters(), before, strict=True)
  )


def assert_same_params(ours: nn.Module, ref: nn.Module, what: str) -> None:
  """Parameters and the gradients left on them by the last backward. The gradients
  matter: Adam's first steps hardly depend on the gradient's scale, so a loss off by a
  factor would leave the parameters almost unchanged."""
  pairs = zip(ours.named_parameters(), ref.named_parameters(), strict=True)
  for (name, p), (_, q) in pairs:
    torch.testing.assert_close(
      p, q, rtol=0, atol=ATOL, msg=lambda m, n=name: f"{what}.{n}: {m}"
    )
    assert (p.grad is None) == (q.grad is None), f"{what}.{name}.grad: one is None"
    if p.grad is not None:
      torch.testing.assert_close(
        p.grad, q.grad, rtol=0, atol=ATOL, msg=lambda m, n=name: f"{what}.{n}.grad: {m}"
      )


##
# TD3: sfujim/TD3 TD3.train.
##

TD3_STATE, TD3_ACTION, TD3_BATCH = 6, 3, 64


@pytest.mark.parametrize(
  "kind",
  [
    pytest.param(
      "float",
      marks=pytest.mark.xfail(
        raises=TypeError,
        strict=True,
        reason="td3_update clamps with torch.minimum/maximum, which need a Tensor "
        "max_action; a Python float raises TypeError (the trainer passes a tensor)",
      ),
    ),
    "scalar_tensor",
    "per_joint_tensor",
  ],
)
def test_td3_matches_reference(kind: str):
  ref_mod = ref_td3()
  if kind == "per_joint_tensor":
    # Small bounds on some joints so that the clamp of the target action is active.
    ref_max = torch.tensor([0.25, 1.0, 2.0])
  else:
    ref_max = 2.0
  our_max = torch.tensor(2.0) if kind == "scalar_tensor" else ref_max
  hp = dict(discount=0.99, tau=0.005, policy_noise=0.4, noise_clip=0.5, policy_freq=2)

  torch.manual_seed(0)
  ref = ref_mod.TD3(TD3_STATE, TD3_ACTION, ref_max, **hp)
  actor, actor_t = copy.deepcopy(ref.actor), copy.deepcopy(ref.actor_target)
  critic, critic_t = copy.deepcopy(ref.critic), copy.deepcopy(ref.critic_target)
  actor_opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
  critic_opt = torch.optim.Adam(critic.parameters(), lr=3e-4)
  replay = FixedReplay()

  data = torch.Generator().manual_seed(1)
  for it in range(1, 6):  # policy updates at it = 2 and 4
    state = torch.randn(TD3_BATCH, TD3_STATE, generator=data)
    next_state = torch.randn(TD3_BATCH, TD3_STATE, generator=data)
    action = (torch.rand(TD3_BATCH, TD3_ACTION, generator=data) * 2 - 1) * ref_max
    reward = torch.randn(TD3_BATCH, 1, generator=data)
    not_done = (torch.rand(TD3_BATCH, 1, generator=data) > 0.2).float()
    replay.batch = (state, action, next_state, reward, not_done)

    torch.manual_seed(100 + it)
    ref.train(replay, batch_size=TD3_BATCH)
    assert ref.total_it == it

    before = {m: snapshot(m) for m in (actor, actor_t, critic, critic_t)}
    torch.manual_seed(100 + it)
    out = td3_update(
      it,
      actor,
      actor_t,
      critic,
      critic_t,
      actor_opt,
      critic_opt,
      state,
      state,
      action,
      next_state,
      next_state,
      reward,
      not_done,
      our_max,
      **hp,
    )
    policy_step = it % hp["policy_freq"] == 0
    assert changed(critic, before[critic])
    for m in (actor, actor_t, critic_t):
      assert changed(m, before[m]) == policy_step, (it, m)
    assert ("Loss/actor" in out) == policy_step

    assert_same_params(actor, ref.actor, f"actor (it={it})")
    assert_same_params(actor_t, ref.actor_target, f"actor_target (it={it})")
    assert_same_params(critic, ref.critic, f"critic (it={it})")
    assert_same_params(critic_t, ref.critic_target, f"critic_target (it={it})")


##
# SAC: denisyarats/pytorch_sac SACAgent.update (config/agent/sac.yaml defaults).
##

SAC_OBS, SAC_ACTION, SAC_BATCH, SAC_HIDDEN = 6, 3, 64, 64
SAC_HP = dict(
  discount=0.99,
  init_temperature=0.1,
  lr=1e-4,
  betas=(0.9, 0.999),
  critic_tau=0.005,
  critic_target_update_frequency=2,
)


def make_ref_sac_agent(actor_update_frequency: int):
  """A pytorch_sac SACAgent built field by field (its __init__ needs hydra)."""
  sac = ref_sac()
  actor = sac.actor.DiagGaussianActor(SAC_OBS, SAC_ACTION, SAC_HIDDEN, 2, [-5, 2])
  critic = sac.critic.DoubleQCritic(SAC_OBS, SAC_ACTION, SAC_HIDDEN, 2)
  critic_target = sac.critic.DoubleQCritic(SAC_OBS, SAC_ACTION, SAC_HIDDEN, 2)
  critic_target.load_state_dict(critic.state_dict())
  log_alpha = torch.tensor(np.log(SAC_HP["init_temperature"])).to(CPU)
  log_alpha.requires_grad = True
  lr, betas = SAC_HP["lr"], SAC_HP["betas"]
  agent = object.__new__(sac.sac.SACAgent)
  agent.__dict__.update(
    action_range=(-1.0, 1.0),
    device=CPU,
    discount=SAC_HP["discount"],
    critic_tau=SAC_HP["critic_tau"],
    actor_update_frequency=actor_update_frequency,
    critic_target_update_frequency=SAC_HP["critic_target_update_frequency"],
    batch_size=SAC_BATCH,
    learnable_temperature=True,
    critic=critic,
    critic_target=critic_target,
    actor=actor,
    log_alpha=log_alpha,
    target_entropy=-SAC_ACTION,
    actor_optimizer=torch.optim.Adam(actor.parameters(), lr=lr, betas=betas),
    critic_optimizer=torch.optim.Adam(critic.parameters(), lr=lr, betas=betas),
    log_alpha_optimizer=torch.optim.Adam([log_alpha], lr=lr, betas=betas),
  )
  agent.train()
  critic_target.train()
  return agent


def draw(actor: nn.Module, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """What pytorch_sac does with its actor: rsample and the summed log-probability."""
  dist = actor(obs)
  action = dist.rsample()
  return action, dist.log_prob(action).sum(-1, keepdim=True)


@pytest.mark.parametrize("actor_update_frequency", [1, 2])
def test_sac_matches_reference(actor_update_frequency: int):
  torch.manual_seed(0)
  ref = make_ref_sac_agent(actor_update_frequency)
  actor = copy.deepcopy(ref.actor)
  critic, critic_t = copy.deepcopy(ref.critic), copy.deepcopy(ref.critic_target)
  log_alpha = ref.log_alpha.detach().clone().requires_grad_(True)
  lr, betas = SAC_HP["lr"], SAC_HP["betas"]
  actor_opt = torch.optim.Adam(actor.parameters(), lr=lr, betas=betas)
  critic_opt = torch.optim.Adam(critic.parameters(), lr=lr, betas=betas)
  alpha_opt = torch.optim.Adam([log_alpha], lr=lr, betas=betas)
  replay = FixedReplay()

  data = torch.Generator().manual_seed(1)
  for step in range(1, 6):
    obs = torch.randn(SAC_BATCH, SAC_OBS, generator=data)
    next_obs = torch.randn(SAC_BATCH, SAC_OBS, generator=data)
    action = torch.rand(SAC_BATCH, SAC_ACTION, generator=data) * 2 - 1
    reward = torch.randn(SAC_BATCH, 1, generator=data)
    # pytorch_sac's critic bootstraps with not_done_no_max (0 only at true terminals):
    # that is the flag our not_done stands for. not_done (0 at timeouts too) is unused.
    not_done = torch.ones(SAC_BATCH, 1)
    not_done_no_max = (torch.rand(SAC_BATCH, 1, generator=data) > 0.2).float()
    replay.batch = (obs, action, reward, next_obs, not_done, not_done_no_max)

    torch.manual_seed(100 + step)
    logger = RecordingLogger()
    ref.update(replay, logger, step)

    before = {m: snapshot(m) for m in (actor, critic, critic_t)}
    alpha_before = log_alpha.detach().clone()
    torch.manual_seed(100 + step)
    out = sac_update(
      step,
      lambda o=next_obs: draw(actor, o),
      lambda o=obs: draw(actor, o),
      critic,
      critic_t,
      log_alpha,
      actor_opt,
      critic_opt,
      alpha_opt,
      obs,
      action,
      next_obs,
      reward,
      not_done_no_max,
      SAC_HP["discount"],
      SAC_HP["critic_tau"],
      -SAC_ACTION,
      actor_update_frequency,
      SAC_HP["critic_target_update_frequency"],
    )
    actor_step = step % actor_update_frequency == 0
    target_step = step % SAC_HP["critic_target_update_frequency"] == 0
    assert changed(critic, before[critic])
    assert changed(actor, before[actor]) == actor_step
    assert (not torch.equal(log_alpha.detach(), alpha_before)) == actor_step
    assert changed(critic_t, before[critic_t]) == target_step
    assert ("Loss/actor" in out) == actor_step

    assert_same_params(actor, ref.actor, f"actor (step={step})")
    assert_same_params(critic, ref.critic, f"critic (step={step})")
    assert_same_params(critic_t, ref.critic_target, f"critic_target (step={step})")
    assert log_alpha.dtype == ref.log_alpha.dtype
    torch.testing.assert_close(
      log_alpha.detach(), ref.log_alpha.detach(), rtol=0, atol=ATOL
    )
    # The alpha loss's gradient is where the target entropy shows (see above).
    assert (log_alpha.grad is None) == (ref.log_alpha.grad is None)
    if log_alpha.grad is not None:
      torch.testing.assert_close(log_alpha.grad, ref.log_alpha.grad, rtol=0, atol=ATOL)
    # The logged losses. pytorch_sac logs alpha before its update, we after.
    logs = logger.scalars
    assert out["Loss/critic"] == pytest.approx(logs["train_critic/loss"], abs=ATOL)
    if actor_step:
      assert out["Loss/actor"] == pytest.approx(logs["train_actor/loss"], abs=ATOL)
      assert out["Policy/entropy"] == pytest.approx(
        logs["train_actor/entropy"], abs=ATOL
      )
      assert out["Policy/alpha"] == pytest.approx(ref.alpha.item(), abs=ATOL)


##
# squashed_sample vs pytorch_sac's SquashedNormal.
##


def test_squashed_sample_matches_squashed_normal():
  sac = ref_sac()
  gen = torch.Generator().manual_seed(0)
  mu = (torch.randn(256, 4, generator=gen) * 1.0).requires_grad_(True)
  std = (0.05 + 1.2 * torch.rand(256, 4, generator=gen)).requires_grad_(True)

  torch.manual_seed(7)
  y, logp = squashed_sample(mu, std)
  torch.manual_seed(7)
  eps = torch.randn_like(mu)
  torch.manual_seed(7)
  dist = sac.actor.SquashedNormal(mu, std)
  y_ref = dist.rsample()
  logp_ref = dist.log_prob(y_ref).sum(-1, keepdim=True)  # cached pre-tanh point

  assert logp.shape == (256, 1)
  torch.testing.assert_close(y, torch.tanh(mu + std * eps), rtol=0, atol=0)
  torch.testing.assert_close(y, y_ref, rtol=0, atol=ATOL)
  torch.testing.assert_close(logp, logp_ref, rtol=0, atol=1e-5)

  # The gradients that SAC's actor loss takes through the sample and its log-prob. The
  # gradient in std sums large terms that cancel (~1/std each), in a different order in
  # the two autograd graphs, hence a relative tolerance (seen: 2e-6 at |g| ~ 8).
  g = torch.autograd.grad((y.sum() + logp.sum()), (mu, std))
  g_ref = torch.autograd.grad((y_ref.sum() + logp_ref.sum()), (mu, std))
  for a, b in zip(g, g_ref, strict=True):
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)

  # Without the cache SquashedNormal inverts tanh with atanh; in float64 that is exact
  # enough to compare everywhere (in float32 it loses precision as |y| -> 1).
  mu64, std64 = mu.detach().double(), std.detach().double()
  torch.manual_seed(7)
  y64, logp64 = squashed_sample(mu64, std64)
  assert y64.abs().max() < 1.0
  fresh = sac.actor.SquashedNormal(mu64, std64)
  logp64_ref = fresh.log_prob(y64.clone()).sum(-1, keepdim=True)
  torch.testing.assert_close(logp64, logp64_ref, rtol=0, atol=1e-5)


##
# PPO clipped surrogate vs PPO-PyTorch.
##


def test_ppo_surrogate_matches_reference():
  gen = torch.Generator().manual_seed(0)
  old = torch.randn(1000, generator=gen)
  logp = (old + 0.4 * torch.randn(1000, generator=gen)).requires_grad_(True)
  adv = torch.randn(1000, generator=gen)
  ours = ppo_surrogate(logp, old, adv, 0.2)
  ref = ref_ppo_surrogate(logp, old, adv, 0.2)
  assert ours.shape == (1000,)
  torch.testing.assert_close(ours, ref, rtol=0, atol=ATOL)
  # Both clip sides occur in this sample.
  r = (logp - old).exp().detach()
  assert ((r > 1.2) & (adv > 0)).any() and ((r < 0.8) & (adv < 0)).any()
  g = torch.autograd.grad(ours.mean(), logp)[0]
  g_ref = torch.autograd.grad(ref.mean(), logp)[0]
  torch.testing.assert_close(g, g_ref, rtol=0, atol=ATOL)


def test_ppo_surrogate_hand_computed():
  # ratio, advantage -> -min(r A, clip(r, 0.8, 1.2) A), and d/dlogp (0 where clipped).
  ratio = torch.tensor([1.5, 0.5, 0.5, 1.5, 1.0, 1.1])
  adv = torch.tensor([2.0, -2.0, 2.0, -2.0, 1.0, -3.0])
  expected = torch.tensor(
    [
      -1.2 * 2.0,  # A > 0, r above 1 + e: clipped to 1.2
      -0.8 * -2.0,  # A < 0, r below 1 - e: clipped to 0.8
      -0.5 * 2.0,  # A > 0, r below 1 - e: the unclipped term is smaller
      -1.5 * -2.0,  # A < 0, r above 1 + e: the unclipped term is smaller
      -1.0,
      -1.1 * -3.0,
    ]
  )
  expected_grad = torch.tensor([0.0, 0.0, -0.5 * 2.0, -1.5 * -2.0, -1.0, -1.1 * -3.0])
  old = torch.full((6,), -0.7)
  logp = (old + ratio.log()).requires_grad_(True)
  loss = ppo_surrogate(logp, old, adv, 0.2)
  torch.testing.assert_close(loss, expected, rtol=0, atol=1e-6)
  torch.testing.assert_close(
    ref_ppo_surrogate(logp, old, adv, 0.2), expected, rtol=0, atol=1e-6
  )
  (grad,) = torch.autograd.grad(loss.sum(), logp)
  torch.testing.assert_close(grad, expected_grad, rtol=0, atol=1e-6)


##
# soft_update.
##


def test_soft_update_polyak_params_and_copies_buffers():
  torch.manual_seed(0)
  net = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 2))
  net.register_buffer("bound", torch.tensor([0.5, 2.0]))
  target = copy.deepcopy(net)
  with torch.no_grad():
    for p in net.parameters():
      p.add_(torch.randn_like(p))
    net.bound.mul_(3.0)
  net.train()
  net(torch.randn(16, 4))  # moves the BatchNorm running statistics and its counter
  assert not torch.equal(net[1].running_mean, target[1].running_mean)

  src_params = snapshot(net)
  src_buffers = [b.clone() for b in net.buffers()]
  ref_target = copy.deepcopy(target)
  tau = 0.1
  expected = [
    tau * p + (1 - tau) * tp for p, tp in zip(src_params, snapshot(target), strict=True)
  ]

  soft_update(net, target, tau)
  ref_sac().utils.soft_update_params(net, ref_target, tau)

  for p, e, q in zip(
    target.parameters(), expected, ref_target.parameters(), strict=True
  ):
    torch.testing.assert_close(p, e, rtol=0, atol=1e-7)
    torch.testing.assert_close(p, q, rtol=0, atol=0)
  for tb, b in zip(target.buffers(), src_buffers, strict=True):
    assert tb.dtype == b.dtype
    assert torch.equal(tb, b)  # includes BatchNorm's integer num_batches_tracked
  # The source is untouched and the target does not alias it.
  for p, s in zip(net.parameters(), src_params, strict=True):
    assert torch.equal(p, s)
  for tb, b in zip(target.buffers(), net.buffers(), strict=True):
    assert tb.data_ptr() != b.data_ptr()
