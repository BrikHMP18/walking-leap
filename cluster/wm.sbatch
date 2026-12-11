#!/bin/bash
# Train the world-model (SuperMimic-style) keyboard policy on one H100 of an Alliance
# Canada cluster (Rorqual): the Slurm counterpart of cluster/modal_wm.py. It only sets
# up the environment and calls scripts/train_wm.py. One-time setup: README, "Training
# on an Alliance Canada cluster". Submit from the repository root:
#   sbatch cluster/wm.sbatch                                   # 4 policy steps, 240 min, seed 42
#   sbatch --export=ALL,NAME=smk1x4h cluster/wm.sbatch --policy-steps 1 --eval-every 500
#   sbatch --export=ALL,RESUME=logs/wm/<run> cluster/wm.sbatch # continue a run that was cut
# Arguments after the script go to train_wm.py and override the ones below. The run
# folder is logs/wm/<date>_<NAME>_s<SEED> (checkpoints, policy_<it>.npz, metrics.jsonl).
# The Slurm account comes from SBATCH_ACCOUNT, the W&B entity from WANDB_USERNAME (both
# exported in ~/.bashrc). W&B runs offline into wandb/ (compute nodes have no
# internet); upload afterwards from a login node with `wandb sync`.
# The time limit leaves an hour over the 240 training minutes for start-up, warm-up,
# the tests during training and the final save. On resume, the 240 minutes count again
# from the restart: pass --max-minutes with the time still missing.
#
#SBATCH --job-name=wl-wm
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh
export UV_OFFLINE=1 # compute nodes have no internet; uv sync ran on the login node
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1 WANDB_CONSOLE=off

name="${NAME:-smk4x4h}"
seed="${SEED:-42}"
echo "commit $(git rev-parse --short HEAD), name $name, seed $seed, node $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
if [ -n "${RESUME:-}" ]; then
  where=(--resume "$RESUME")
else
  where=(--name "$name" --seed "$seed")
fi
uv run --frozen python scripts/train_wm.py "${where[@]}" --wandb \
  --iterations 1000000 --max-minutes 240 --policy-steps 4 --eval-every 250 "$@"
