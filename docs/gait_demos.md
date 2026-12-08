# Aggressive forward and long-turn demos

Reproducible scripted references from the native MuJoCo preview: aggressive-v0
forward and fast-v0 left/right turns ending at **95 measured degrees** after startup.
These presets do not replace `gait_fast_v0.npz`, any existing task ID, checkpoint or
real-hand policy. All new generated files live in git-ignored `outputs/`.

## Generate on a fresh checkout

From the repository root, after `uv sync --frozen`:

```sh
mkdir -p outputs/gait_demos
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run python scripts/generate_gait_demos.py --out outputs/gait_demos \
  > outputs/gait_demos/generate.log 2>&1
```

The default run validates nominal trajectories and the aggressive preset on 45
sampled model variants. It writes:

- `gait_aggressive_v0_forward.npz`: 16 seconds of aggressive forward, including startup.
- `gait_fast_v0_turn_left.npz`: the prefix reaching +95 degrees, relative to command onset.
- `gait_fast_v0_turn_right.npz`: the prefix reaching -95 degrees on the same basis.
- `gait_fast_v0_forward.npz`: the previous fast-v0 forward, 18 cycles, kept for comparison.
- `validation.json`: parameters, nominal/variation metrics, warning counters, file
  hashes, generator hash, Git commit and dirty-state flag.

Clips include `joint_targets`, `command` and `phase` alongside the existing motion
format's measured body/joint states at 50 Hz. The targets are limited to 5 rad/s
before physics replay. The viewer checks each file against its validation hash.
Generation fails if a turn does not reach its measured goal or a physical check fails;
a failed report cannot be used by the viewer. Reported goals are measured from the
unwrapped palm yaw in world +z, not from commanded angles or the camera view.

Parameters are explicit options; `--help` lists them. In particular:

```sh
# More generation headroom for a larger measured turn; fail rather than fake the goal.
uv run python scripts/generate_gait_demos.py --out outputs/gait_demos_120 \
  --turn-degrees 120 --turn-cycles 24
```

This example is a recipe, not a claim that the 120-degree variant has been validated.
`--hands 0` is useful for a nominal-only development check; it does not reproduce the
45-model robustness check. The default settings reproduce the selected demos.

## Open the three native viewers

In a graphical desktop session:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=glfw \
  uv run python scripts/watch_gait_demos.py --data-dir outputs/gait_demos
```

Left to right: **aggressive forward, left turn, right turn**. Each window simulates its
own independent nominal hand on the CPU, using the generated joint targets, rather
than posing a video. They start together and repeat after the longest reference plus
`--hold-s` (default 1 second). The camera follows translation without hiding yaw.

- Space pauses the selected window; Enter resets it.
- Closing a window closes that instance. Ctrl+C in the parent terminal closes only
  the children it started. Keep that terminal process alive while viewing.
- X11 placement is best-effort and uses no extra Python dependency. Other desktops
  can arrange the windows manually; `--no-tile` disables automatic placement.
- `--command forward` opens only the aggressive forward. `--loops 1` runs once and closes.
- Logs, ready/status records and the window manifest go under `outputs/gait_demos/live/`.
  Each `*.finished.json` distinguishes a completed loop limit from an early window
  close; process exit 0 alone is not proof that a full loop was watched.

For SSH or CI without a graphical display, replay through physics without windows:

```sh
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run python scripts/watch_gait_demos.py --data-dir outputs/gait_demos --headless
```

## Source and scope

- `src/walking_leap/gait.py`: selected aggressive-v0 parameters and target generator;
  existing fast-v0 defaults remain unchanged.
- `scripts/generate_gait_demos.py`: measured-angle trimming, diagnostics, validation
  and serialization through `clips.replay` / `clips.save`; reuses `gait_clips.play`
  and its existing model-variation sampler.
- `scripts/watch_gait_demos.py`: target loading and three independent native viewers.
- `scripts/_gait_windows.py`: optional placement/focus of those viewers' own X11 windows.
- `tests/test_gait_demos.py`: actual-angle stopping, yaw unwrapping, target regeneration,
  duration/slew, rejection of failed validation, and complete CPU worker replay
  despite a renderer stall.

The small CPU simulation loops have a concrete purpose: measure the reference on the
same plain-MuJoCo model as `clips.replay`, resolve contact/saturation at the physics
substep, and display three independent target programs with native GL contexts. They
are not RL training loops or replacements for mjlab's train/play runners. Using the
policy registry here would invent a training task for a reference-only preview.

## Selected parameters and observed checks

Aggressive forward retains a 30 mm planned step, with swing 0.08 s, minimum drag
0.15 s, IK smoothing 0.25 and fingertip lift 14 mm. Fast-v0 turns keep swing 0.14 s,
minimum drag 0.20 s, smoothing 0.5 and their original +40 / -15 degree planned steps.
Neither preset changes actuator strength, friction, mass, physics solver settings or
adds external forces. All targets use the same 5 rad/s slew.

The selected aggressive preset's four-cycle nominal check measured 51.6 mm/s forward;
the 16-second nominal rollout measured 43.4 mm/s, with about 30 degrees of yaw drift.
Those different horizons must not be conflated. It stayed up on 45/45 sampled model
variants in the short check, with no palm contact or MuJoCo warnings. This is not a
long-horizon robustness claim. The nominal long turns reach +95.19 and -95.33 degrees,
in 15.96 and 14.08 seconds including startup.

Substep diagnostics on aggressive forward measured mean absolute mechanical power
about 0.466 W, longest saturation streak 0.11 s and maximum ground penetration
0.367 mm. The longest contact gap was 0.004 s; an aerial running gait has not been
established. “Aggressive” names this faster crawl preset. It still drifts on long
straight runs and has not been trained into a policy or deployed on hardware.

The port was regenerated into `outputs/gait_demos_release_check/`; every array in all
four resulting clips matched the prior preview's files exactly. The final default model-variation check was also regenerated into
`outputs/gait_demos_final_check/`: `validation.json` / `generate.log` contain the
checks and `headless.log` the independent viewer replay. Generated evidence is local and
ignored by Git; the commands above reproduce it without requiring old outputs.

## Publishing checks

- `uv run ruff check src tests scripts`,
  `uv run ruff format --check src tests scripts`, and `git diff --check`.
- `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run pytest -q`;
  passed 198 cases; log: `/tmp/walking-leap-publish-demos-pytest.log`.
- The final demo regressions are also run with the same environment and
  `uv run pytest tests/test_gait_demos.py -q`;
  passed all 9 cases, including three additional render-stall worker regressions;
  log: `/tmp/walking-leap-gait-demo-regressions.log`.

Native smoke checks created and tiled all three real windows with finite states and
no warnings. Those windows closed before an uninterrupted rendered loop finished
on this desktop; do not interpret that smoke's exit 0 as full-loop completion.
The render-stall regressions use **real CPU MuJoCo** with a simulated window/clock:
all three workers complete all 850 physical control frames for a 17-second loop,
and both turns exceed 90 measured degrees. Only the GUI is replaced in those tests.
No training or hardware operation is part of these checks.
