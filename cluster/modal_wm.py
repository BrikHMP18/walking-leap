"""Train the world-model keyboard policy on a Modal GPU (docs/supermimic_plan.md).

  modal run --detach cluster/modal_wm.py --name smoke --smoke      # a short check, on Modal
  modal run --detach cluster/modal_wm.py --name v0 --iterations 20000
  modal run --detach cluster/modal_wm.py --name v1 --extra "--horizon 24 --reward.lin-weight 4"
  modal run --detach cluster/modal_wm.py --name v0 --resume 2026-12-03_10-00-00_v0_s42

ALWAYS ``--detach``: the run goes on with the laptop closed. The image and the volume are
modal_train.py's (``walking-leap-runs``; runs under ``wm/<run>``); weights live on the
volume and, at the end, on Hugging Face (``runs/wm/<run>``). W&B gets metrics only.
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
app = modal.App("walking-leap-wm", image=image)
runs = modal.Volume.from_name("walking-leap-runs", create_if_missing=True)
secrets = [
  modal.Secret.from_name("wandb-mg"),
  modal.Secret.from_name("huggingface-secret"),
]

SMOKE = (
  "--num-envs 512 --iterations 40 --warmup-steps 60 --buffer-len 120 --log-every 5 "
  "--save-every 40 --eval-every 40 --pi-batch 1024 --wm-batch 512"
)


def sh(*cmd: str, **env: str) -> None:
  print("$", " ".join(cmd), flush=True)
  subprocess.run(cmd, cwd=REPO, check=True, env={**os.environ, **env})


@app.function(
  gpu="H100", timeout=24 * 60 * 60, secrets=secrets, volumes={"/runs": runs}
)
def train(
  name: str,
  seed: int,
  extra: str,
  commit: str,
  wandb: bool,
  upload: bool,
  resume: str = "",
) -> str:
  """One run; returns its folder's name on the volume (``wm/<run>``)."""
  print(f"commit {commit}, name {name}, seed {seed}, extra: {extra}", flush=True)
  base = Path("/runs/wm")
  base.mkdir(parents=True, exist_ok=True)
  cmd = [
    "uv",
    "run",
    "--frozen",
    "python",
    "scripts/train_wm.py",
    "--name",
    name,
    "--seed",
    str(seed),
  ]
  if resume:
    run = base / resume
    cmd += ["--resume", str(run)]
  else:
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
      f"runs/wm/{run.name}",
    )
  return f"wm/{run.name}"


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
  name: str = "wm",
  seed: int = 42,
  iterations: int = 0,
  extra: str = "",
  smoke: bool = False,
  wandb: bool = True,
  upload: bool = True,
  resume: str = "",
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
  options = " ".join(
    x
    for x in (
      SMOKE if smoke else "",
      f"--iterations {iterations}" if iterations and not smoke else "",
      extra,
    )
    if x
  )
  args = (
    name,
    seed,
    options,
    commit,
    wandb and not smoke,
    upload and not smoke,
    resume,
  )
  if wait:
    print(train.remote(*args))
  else:
    call = train.spawn(*args)
    print(f"spawned {call.object_id}: {name} seed {seed} ({commit}) {options}")
