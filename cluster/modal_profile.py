"""Profile SuperMimic's world model against the simulator on a Modal H100
(scripts/profile_wm.py), with the benchmark's checkpoints read from the runs volume.

  modal run cluster/modal_profile.py

Prints one JSON with the throughput at 2k-16k hands and the per-iteration time split of
SuperMimic and PPO at the training settings; about 15 minutes.
"""

import json
import os
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).parents[1]
REPO = "/repo"
WM_CKPT = "/runs/wm/2026-12-09_06-47-17_wm6h_s42/model_21000.pt"
PPO_CKPT = "/runs/mf/2026-12-09_06-48-19_ppo6h_s42/model_9632.pt"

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
app = modal.App("walking-leap-profile", image=image)
runs = modal.Volume.from_name("walking-leap-runs")


@app.function(gpu="H100", timeout=60 * 60, volumes={"/runs": runs})
def profile(sizes: list[int]) -> dict:
  out = {"throughput": []}

  def run(*args: str) -> dict:
    path = "/tmp/profile.json"
    cmd = ["uv", "run", "--frozen", "--no-dev", "python", "scripts/profile_wm.py",
           "--wm-ckpt", WM_CKPT, "--out", path, *args]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, check=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    return json.loads(Path(path).read_text())

  out["breakdown"] = run("--envs", "4096", "--breakdown", "--ppo-ckpt", PPO_CKPT)
  for n in sizes:
    out["throughput"].append(run("--envs", str(n), "--steps", "100"))
  return out


@app.local_entrypoint()
def main(out: str = "outputs/profile/profile_h100.json", sizes: str = "2048,4096,8192,16384"):
  res = profile.remote([int(x) for x in sizes.split(",")])
  path = Path(out)
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(res, indent=1))
  print(json.dumps(res, indent=1))
  print("wrote", path)
