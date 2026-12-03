"""Train a keyboard-velocity policy through a learned world model (docs/supermimic_plan.md).

  uv run python scripts/train_wm.py --name smoke --iterations 30 --num-envs 512
  uv run python scripts/train_wm.py --name v0 --wandb          # a full run (use Modal: cluster/modal_wm.py)
  uv run python scripts/train_wm.py --resume logs/wm/<run>    # continue the latest checkpoint

Every ``TrainCfg`` field is an option (``--horizon 32``, ``--reward.lin_weight 3``,
``--keys.stand_prob 0.15``; sizes as ``--actor-hidden 256,128,64``). Checkpoints
(``model_<it>.pt``), the keyboard policy for the real loop (``policy_<it>.npz``) and
``metrics.jsonl`` go to the run folder; W&B, if asked for, gets metrics only, never weights.
This is the repo's one custom training loop: mjlab ships PPO only, and backpropagating the
return through a learned model has no equivalent there (docs/supermimic_plan.md).
"""

import argparse
import dataclasses
import json
import os
import subprocess
import time
from pathlib import Path

import mjlab  # noqa: F401  (loads entry-point tasks)
import torch

from walking_leap.wm.trainer import TrainCfg, Trainer


def add_options(parser: argparse.ArgumentParser, cls, prefix: str = "") -> None:
  for f in dataclasses.fields(cls):
    default = getattr(cls(), f.name)
    name = f"--{prefix}{f.name.replace('_', '-')}"
    if dataclasses.is_dataclass(default):
      add_options(parser, type(default), f"{prefix}{f.name}.")
    elif isinstance(default, tuple):
      parser.add_argument(
        name, default=None, help=f"comma-separated (default {default})"
      )
    elif isinstance(default, bool):
      parser.add_argument(
        name, default=None, type=lambda s: s.lower() in ("1", "true", "yes")
      )
    else:
      parser.add_argument(
        name, default=None, type=type(default), help=f"default {default}"
      )


def apply_options(args: argparse.Namespace, cfg, prefix: str = "") -> None:
  for f in dataclasses.fields(cfg):
    value = getattr(cfg, f.name)
    if dataclasses.is_dataclass(value):
      apply_options(args, value, f"{prefix}{f.name}.")
      continue
    given = getattr(args, f"{prefix}{f.name}".replace("-", "_"), None)
    if given is None:
      continue
    if isinstance(value, tuple):
      given = tuple(type(value[0])(x) for x in str(given).split(","))
      if f.name == "resample_s":
        given = tuple(float(x) for x in given)
    setattr(cfg, f.name, given)


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("--name", default="wm")
  parser.add_argument("--run-dir", default="")
  parser.add_argument(
    "--resume", default="", help="a run folder: continue its latest checkpoint"
  )
  parser.add_argument(
    "--wandb", action="store_true", help="log metrics (no weights) to W&B"
  )
  parser.add_argument(
    "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
  )
  add_options(parser, TrainCfg)
  # argparse turns "reward.lin_weight" into an attribute with a dot: read them by name.
  args = parser.parse_args()
  cfg = TrainCfg()
  apply_options(args, cfg)

  if args.resume:
    run_dir = Path(args.resume)
    saved = json.loads((run_dir / "config.json").read_text())
    cfg = dataclasses.replace(cfg)  # overrides on the command line win below
    for k, v in saved.items():
      if hasattr(cfg, k) and getattr(args, k, None) is None and not isinstance(v, dict):
        setattr(cfg, k, tuple(v) if isinstance(v, list) else v)
  else:
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = (
      Path(args.run_dir)
      if args.run_dir
      else Path("logs/wm") / f"{stamp}_{args.name}_s{cfg.seed}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
  commit = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
  ).stdout.strip()
  (run_dir / "config.json").write_text(
    json.dumps({**dataclasses.asdict(cfg), "commit": commit}, indent=2)
  )

  wandb_run = None
  if args.wandb:
    import wandb

    wandb_run = wandb.init(
      project="walking-leap",
      entity=os.environ.get("WANDB_USERNAME"),
      name=run_dir.name,
      config=dataclasses.asdict(cfg),
      save_code=False,
      resume="allow",
      id=run_dir.name.replace("/", "_")[-60:],
    )
  trainer = Trainer(cfg, args.device, run_dir, wandb_run)
  if args.resume:
    latest = max(run_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    trainer.load(latest)
    print(f"resumed {latest.name} at iteration {trainer.iteration}", flush=True)
  trainer.train()
  if wandb_run is not None:
    wandb_run.finish()


if __name__ == "__main__":
  main()
