"""Train a model-free baseline (TD3, SAC, FastTD3, FastSAC or PPO) on the world-model task.

  uv run python scripts/train_mf.py --algo td3 --name smoke --num-envs 256 --max-minutes 3
  modal run --detach cluster/modal_mf.py --algo sac --name sac   # a full run (H100)

The task, the reward, the inputs and the evaluation are SuperMimic's (``wm.trainer``);
only the way the actor's gradient is obtained changes (``walking_leap.mf``). Every field
of ``OffPolicyCfg`` (td3, sac, fasttd3, fastsac) or ``PPOCfg`` (ppo) is an option, as in train_wm.py. A
run stops after ``--max-minutes`` of wall-clock training (default 240: 4 H100-hours).
"""

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import mjlab  # noqa: F401  (loads entry-point tasks)
import torch

sys.path.insert(0, str(Path(__file__).parent))
from train_wm import add_options, apply_options  # noqa: E402

from walking_leap.mf.offpolicy import OffPolicyCfg, OffPolicyTrainer  # noqa: E402
from walking_leap.mf.ppo import PPOCfg, PPOTrainer  # noqa: E402
from walking_leap.mf.vipo import VIPOCfg, VIPOTrainer  # noqa: E402


def main() -> None:
  pre = argparse.ArgumentParser(add_help=False)
  pre.add_argument(
    "--algo", choices=("td3", "sac", "fasttd3", "fastsac", "ppo", "vipo"), required=True
  )
  algo = pre.parse_known_args()[0].algo
  cfg_cls = {"ppo": PPOCfg, "vipo": VIPOCfg}.get(algo, OffPolicyCfg)
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  if algo in ("ppo", "vipo"):  # OffPolicyCfg has an ``algo`` field, which add_options turns into --algo
    parser.add_argument("--algo", choices=("ppo", "vipo"), required=True)
  parser.add_argument("--name", default=algo)
  parser.add_argument("--run-dir", default="")
  parser.add_argument("--wandb", action="store_true", help="log metrics to W&B")
  parser.add_argument(
    "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
  )
  add_options(parser, cfg_cls)
  args = parser.parse_args()
  cfg = cfg_cls()
  apply_options(args, cfg)
  if algo not in ("ppo", "vipo"):
    cfg.algo = algo
  stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
  run_dir = (
    Path(args.run_dir)
    if args.run_dir
    else Path("logs/mf") / f"{stamp}_{args.name}_s{cfg.seed}"
  )
  run_dir.mkdir(parents=True, exist_ok=True)
  commit = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
  ).stdout.strip()
  (run_dir / "config.json").write_text(
    json.dumps({**dataclasses.asdict(cfg), "algo": algo, "commit": commit}, indent=2)
  )
  wandb_run = None
  if args.wandb:
    import wandb

    wandb_run = wandb.init(
      project="walking-leap",
      entity=os.environ.get("WANDB_USERNAME"),
      name=run_dir.name,
      config={**dataclasses.asdict(cfg), "algo": algo},
      save_code=False,
      id=run_dir.name.replace("/", "_")[-60:],
    )
  trainer_cls = {"ppo": PPOTrainer, "vipo": VIPOTrainer}.get(algo, OffPolicyTrainer)
  trainer = trainer_cls(cfg, args.device, run_dir, wandb_run)
  print(f"{algo}: {run_dir}", flush=True)
  trainer.train()
  if wandb_run is not None:
    wandb_run.finish()


if __name__ == "__main__":
  main()
