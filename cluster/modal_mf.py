"""Train a model-free baseline (TD3, SAC, PPO) on the world-model task on a Modal GPU.

  modal run --detach cluster/modal_mf.py --algo td3 --name td3
  modal run --detach cluster/modal_mf.py --algo ppo --name smoke --extra "--max-minutes 5"

ALWAYS ``--detach``. As modal_wm.py (same image recipe, volume ``walking-leap-runs``,
runs under ``mf/<run>``, weights on Hugging Face at ``runs/mf/<run>``, W&B metrics only),
with scripts/train_mf.py; a run stops after its ``--max-minutes`` (SuperMimic v0's 217.7
by default), so all methods get the same H100 time.
"""

import os
import subprocess
import threading
from pathlib import Path

import modal

ROOT = Path(__file__).parents[1]
REPO = "/repo"
WANDB_ENTITY = "mcgill-projects"
HF_REPO = "Autobrik/walking-leap"
COMMIT_EVERY_S = 300

image = (
  modal.Image.debian_slim(python_version="3.12")
  .apt_install("git", "libgl1", "libegl1", "libglib2.0-0")
  .pip_install("uv")
  .add_local_file(ROOT / "pyproject.toml", f"{REPO}/pyproject.toml", copy=True)
  .add_local_file(ROOT / "uv.lock", f"{REPO}/uv.lock", copy=True)
  .add_local_file(ROOT / ".python-version", f"{REPO}/.python-version", copy=True)
  .add_local_file(ROOT / "README.md", f"{REPO}/README.md", copy=True)
  .add_local_file(ROOT / "LICENSE", f"{REPO}/LICENSE", copy=True)
  .add_local_dir(ROOT / "src", f"{REPO}/src", copy=True)
  .add_local_dir(ROOT / "scripts", f"{REPO}/scripts", copy=True)
  .run_commands(f"cd {REPO} && uv sync --frozen --no-dev")
)
app = modal.App("walking-leap-mf", image=image)
runs = modal.Volume.from_name("walking-leap-runs", create_if_missing=True)
secrets = [
  modal.Secret.from_name("wandb-mg"),
  modal.Secret.from_name("huggingface-secret"),
]


def sh(*cmd: str, **env: str) -> None:
  print("$", " ".join(cmd), flush=True)
  subprocess.run(cmd, cwd=REPO, check=True, env={**os.environ, **env})


@app.function(
  gpu="H100", timeout=24 * 60 * 60, secrets=secrets, volumes={"/runs": runs}
)
def train(
  algo: str,
  name: str,
  seed: int,
  extra: str,
  commit: str,
  wandb: bool,
  upload: bool,
) -> str:
  """One run; returns its folder's name on the volume (``mf/<run>``)."""
  print(f"commit {commit}, {algo} {name}, seed {seed}, extra: {extra}", flush=True)
  base = Path("/runs/mf")
  base.mkdir(parents=True, exist_ok=True)
  cmd = [
    "uv",
    "run",
    "--frozen",
    "python",
    "scripts/train_mf.py",
    "--algo",
    algo,
    "--name",
    name,
    "--seed",
    str(seed),
  ]
  import time

  run = base / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{name}_s{seed}"
  cmd += ["--run-dir", str(run)]
  if wandb:
    cmd += ["--wandb"]
  cmd += extra.split()
  done = threading.Event()

  def keep_committing() -> None:
    while not done.wait(COMMIT_EVERY_S):
      runs.commit()

  threading.Thread(target=keep_committing, daemon=True).start()
  try:
    sh(*cmd, WANDB_USERNAME=WANDB_ENTITY, PYTHONUNBUFFERED="1", WANDB_CONSOLE="off")
  finally:
    done.set()
    runs.commit()
  if upload:
    sh(
      "uvx",
      "--from",
      "huggingface_hub",
      "hf",
      "upload",
      HF_REPO,
      str(run),
      f"runs/mf/{run.name}",
    )
  return f"mf/{run.name}"


@app.function(gpu="H100", timeout=15 * 60, secrets=secrets)
def check() -> None:
  sh("nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv")
  sh(
    "uv",
    "run",
    "--frozen",
    "python",
    "-c",
    "import torch; print(torch.__version__, torch.cuda.is_available())",
  )


@app.local_entrypoint()
def main(
  algo: str = "td3",
  name: str = "",
  seed: int = 42,
  extra: str = "",
  wandb: bool = True,
  upload: bool = True,
  wait: bool = False,
) -> None:
  head = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
  ).stdout.strip()
  dirty = subprocess.run(
    ["git", "status", "--porcelain", "src", "scripts"],
    cwd=ROOT,
    capture_output=True,
    text=True,
  ).stdout.strip()
  commit = head + (" (uncommitted changes)" if dirty else "")
  args = (algo, name or algo, seed, extra, commit, wandb, upload)
  if wait:
    print(train.remote(*args))
  else:
    call = train.spawn(*args)
    print(
      f"spawned {call.object_id}: {algo} {name or algo} seed {seed} ({commit}) {extra}"
    )
