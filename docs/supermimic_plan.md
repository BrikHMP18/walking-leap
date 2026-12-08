# SuperMimic for the LEAP hand — experimental implementation and validation plan

Paper: arXiv:2610.28480. Reference code: `HybridRobotics/supermimic` (Apache-2.0), cloned
read-only at `../supermimic` (commit 5fb9229, 2026-11-21). Goal: replicate its loop (one
differentiable world model fit from simulator transitions, policy and critic trained by
BPTT through short imagined rollouts) on the LEAP hand, then compare it with
`brik_keyboard_v1` (Student-v5) on the same evaluations.

The implementation now exists as a single-actor adaptation (see the progress log).
The phases below describe the broader replication target; unchecked items must not be
read as completed. The earlier smoke report is historical evidence, not a fresh run
performed during merge validation. No successful locomotion claim follows from it.

## What the reference code is (read, not run)

- An mjlab task package, like ours: `models.py` (Dynamics MLP, `MultiEncoderAE` = one goal
  encoder per task + shared decoder), `replay_buffer.py` (per-env circular buffer,
  causal-window sampling), `learners/wm_learner.py` (k=8 autoregressive fit, Bryson-weighted
  loss), `learners/policy_learner.py` (BPTT, H=32, GAE critic, soft survival),
  `envs/world_model_env.py` (imagined env: dynamics + reference clip + soft termination),
  `runners/supermimic_runner.py` (680 lines: collect / fit / improve, reset sampling),
  `representations.py` (gencoord = joint space, maxcoord = per-body), `sim_context.py`.
- Own training script (`scripts/train.py`), not mjlab's `train`. Weights go to W&B.
- Uses CUDA graphs (`CapturedUpdate`) and `torch.compile`: GPU only, needs care on CPU tests.

## Gaps between it and this repo (all checked)

| Reference | Here | Consequence |
| --- | --- | --- |
| Python 3.13; `mjlab` from a private fork `../mjlab_research` | Python 3.12; `mjlab==1.6.1` pinned | Port to 1.6.1; do not depend on the fork |
| `MotionLoader` with many clips: `motion_ends`, `body_state(frames)`, concatenated files | 1.6.1's `MotionLoader` is one clip, none of those | Write our own multi-clip loader (subclass, in `mdp.py` or a new module) |
| `mjlab.utils.forward_kinematics`, G1 tracking env | absent in 1.6.1; our env is `GaitMotionCommand` on the hand | Body states come from our clips' `body_*_w` arrays (palm + tips) |
| Humanoid reward (std 0.3 m, 0.4 rad), Bryson errors 1 cm / 0.1 rad | hand moves 0.6 mm per 50 Hz step at 31 mm/s; our imitation errors are 6-9 mm | **Rescale every scale** (reward stds, `nominal_error_*`, velocity ranges, command noise). A copy of the paper's numbers would make the world model blind to the motion |
| No actuator state | `SlewJointPositionAction` (5 rad/s setpoint slew) | The slewed setpoint is hidden state: carry it in the aux state, or the model mispredicts fast actions |
| Pushes removed from the model; DR via sim context ξ | AGENTS.md: no DR until the nominal behaviour is validated | ξ empty at first; fingertip friction and cable stiffness later |

## Design decisions (to confirm)

1. **Where the code lives:** inside this repo as `src/walking_leap/wm/` (copied files keep
   the Apache-2.0 header; `NOTICE` names the source and commit), not a submodule: Modal's
   image builds from this repo, and the pins differ. Gencoord only first (16 joints);
   maxcoord (637 lines of tests) only if gencoord's body rewards prove too coarse.
2. **Custom loop is justified, and written down:** mjlab ships PPO only; BPTT through a
   learned model has no equivalent (same argument as `runner.py` for distillation).
   `scripts/train_wm.py` is the only new entry point; mjlab's viewers/`play` stay.
3. **Actor stays deployable:** encoders + palm IMU + last action, as the student today.
   History of 5 (the student's) instead of the paper's 10, so `real/export_policy.py`'s
   285-input layout and the real loop stay valid. The **gait clock is an input** (below).
4. **Interfaces:** motion tracking (anchor task, as the paper) and velocity (command
   `[vx, vy, wz]` in the palm frame), trained jointly, shared decoder. Order: motion alone
   first, velocity second.

## Lessons from the velocity work that shape this plan

- A student without the clip's phase could not tell which digit's turn it is (Student-v2:
  no change). The velocity encoder of the paper sees only the command and the history, so
  it has the same ambiguity: **feed the gait clock as an observation term** to the actor.
- Distillation tracked commands badly (Student-v1: forward 15 mm of 30) and PPO on top never
  helped (Velocity-v1..v8). This is exactly the paper's claim (RL velocity encoder beats
  distillation); it is the experiment that matters most here.
- Turns were limited by the clip's reach (a fifth of the plan): the library must contain
  the fast-turn clips (`gait_smooth2`, `gait.FAST_TURN_COMMANDS`), or no encoder can exceed
  them.
- The real loop refuses targets faster than 6 rad/s: keep `SlewJointPositionAction` in the
  collection env and measure the export on `real/`'s fake-hand path before anything else.
- Training pushes of 0.1 m/s mattered little; the paper drops pushes from the model.
  Getting up and pushes are **out of scope until the walking result exists**.

## The data

Nothing is downloaded: the "dataset" is a clip library built from what exists, in mjlab's
tracking `.npz` format (`joint_pos`, `joint_vel`, `body_{pos,quat,lin_vel,ang_vel}_w`, 50 Hz)
plus clip boundaries.

| Source | Content | Notes |
| --- | --- | --- |
| `gait.py` planner (`SMOOTH_IK`, fast turns) | one cycle per command: forward, back, left, right, turn L/R, at several speeds, and mixes | each command's clip already stays up on 45 of 45 random hands (`scripts/gait_clips.py --smooth`); vary speed and turn per cycle to cover the command range |
| `real/clips/*.npz`, `assets/clips/*.npz` | real crawl, stand-up, lie-down, emotes | short; stand-up/lie-down give the transitions |
| Command labels | root velocity of each clip, centered mean over about one cycle (50 frames), in the palm frame | the paper's window is 25 frames; ours must span the cycle or the label oscillates |
| Command ranges | forward 0.04, left 0.02 m/s, turn 0.6 rad/s (not the paper's 1.5 m/s, 3.14 rad/s) | match the clips' reach, as `Velocity-v0` ranges did |

Size target for the first run: minutes of motion (one clip), then tens of minutes (the
library). The world model's transitions are **generated online by the policy** into the
replay buffer (1000 steps per env, 4096 envs in the paper): no offline transition dataset.
The panel's recordings (`real/README.md`) are for later (model refinement), not needed to
replicate the paper.

Build: `scripts/build_library.py` writes the concatenated library + `motion_ends`;
test: shapes, frame rate, continuity at boundaries, that every clip starts and ends in the
stand (`test_env.py` style, CPU).

## Phases (a box is checked only when verified; no dates)

### W0 — Port, no training
- [ ] Copy `models`, `replay_buffer`, `learners`, `world_model_env`, runner, gencoord
      representation into `src/walking_leap/wm/` with headers + `NOTICE`.
- [ ] Port their tests that apply (replay buffer, wm loss, learner, termination); they pass
      on CPU with `CUDA_VISIBLE_DEVICES=""` (CUDA graphs/compile off on CPU).
- [ ] Multi-clip `MotionLoader` (`motion_ends`, `body_state`); test against 1.6.1's
      single-clip loader on `gait_forward.npz`.

### W1 — Data and collection env
- [ ] `scripts/build_library.py`; library test; each clip still stays up in plain MuJoCo.
- [ ] Task `Walking-Leap-Motion-WM-Flat-v0`: hand with IMU, stock tips, 350 mA, measured
      stiffness (as Gait-v5), slewed setpoint, **no pushes, no DR, no fallen starts**;
      rewards/terminations rescaled; replay-buffer schema (state, noisy action, ξ=empty,
      sensor window).
- [ ] Smoke on Modal (few iterations): buffer fills, wm loss finite, no NaN.

### W2 — World model quality, before any policy
- [ ] Fit on a rollout buffer of the existing teachers (Gait-v5) and of random/noisy actions;
      8-step prediction error vs the nominal error (rescaled): palm position, tilt, joints.
- [ ] Check what the paper claims: the model stays stable over 32+ imagined steps; contact
      events (tips planting/sliding) are not smoothed into floating or sinking tips.
      Compare imagined vs simulated rollouts on `gait_forward` (video + numbers).

### W3 — Motion tracking, one clip (first full Modal run; approved)
- [ ] `cluster/modal_wm.py` (below); 1 H100, 1 seed, `gait_forward`.
- [ ] Check against Gait-v5 (PPO, same clip, same metrics): palm error (8.5 mm / 4.1°),
      episode length, no falls, **wall-clock to that level** (the paper's claim).

### W4 — Library, motion only
- [ ] All commands' clips + fast turns, one policy; eval with `scripts/eval_gait.py`;
      same 45-of-45 random-hand stay-up check in simulation.

### W5 — Velocity encoder trained by RL through the model (the point)
- [ ] Velocity reward = Flat-v3's terms with its scales (split term, translation weight 3),
      gait clock input, commands changed every 0.5-3 s, 15 % standing.
- [ ] Compare to Student-v5 / brik_keyboard_v1 with `scripts/eval_keys.py` (8 hands, key
      held 8 s), same numbers table as `docs/velocity_policy.md`: forward 31.2 mm/s, turns
      +5.3 / -4.1 deg/s, back -6.5. Seeds: at least 3 (the paper reports one; we should not).
- [ ] Distillation baseline inside the same framework (encoder trained on the motion reward
      with commands read from clips), as the paper does, to isolate RL vs distillation.

### W6 — Robustness (only after W5 works)
- [ ] Fingertip friction and cable stiffness as ξ; survival under `eval_survival.py` kicks.
- [ ] Decide whether getting up enters the library (fallen-start clips) or stays a second
      teacher.

### W7 — Export
- [ ] Actor (encoder + decoder, history 5, clock) to numpy via `real/export_policy.py`
      format; runs through the real loop on fake motors and IMU; shadow mode before live,
      Mathias present.

## Modal

New `cluster/modal_wm.py` next to `modal_train.py`, same pattern: image from `pyproject.toml`
+ `uv.lock` + `src/` (`uv sync --frozen`; add `tensordict` to the lock if mjlab does not
bring it), H100, secrets `wandb-mg` and `huggingface-secret`, volume `walking-leap-runs`
committed every 300 s, upload to `Autobrik/walking-leap` at the end. Differences from PPO:

- **Always `modal run --detach`** (smoke tests included when they are not waited on): a
  call that waits for its result dies with the laptop (a Gait run stopped at iteration 1221
  that way). Launch, spawn, close the laptop; follow the run on W&B and the Modal dashboard.
- **W&B gets metrics only, no weights.** The reference code uploads checkpoints as W&B
  artifacts and `play.py` fetches them with `--wandb-path`: drop that. Weights go to the
  Modal volume (every N iterations) and to Hugging Face at the end, as in `modal_train.py`;
  evaluation and `play` read them from there.

- The loop is ours: checkpoints (policy, critic, dynamics, normalizers, optimizers, buffer
  metadata) written to the volume every N iterations; `--resume` reloads them (the 5 h
  function limit applies; the replay buffer is rebuilt from fresh collection, not saved).
- One run = one GPU (the paper's claim); `num_envs` 4096 first, memory checked in the
  smoke (`nconmax`/`njmax` explicit, as in AGENTS pitfalls).
- Logs (metrics only): W&B `Loss/*` (world model per channel group), `Policy/*`, tracking metrics, and
  the independent evaluation scripts after training, never only the reward.

## Risks

- **Scale**: see the table; the largest single risk is copying humanoid constants.
- **Contacts at mm scale**: the world model must resolve 0.6 mm steps and tip slip
  (1.3-1.9 cm/s drag in v0); if 8-step error is dominated by slip, add tip positions and
  contact flags to the state (maxcoord-like channels) before blaming the policy.
- **Warp contact flicker** (about 3 % of steps, PLAN.md phase 5) enters the replay data as
  label noise.
- **Network size**: the reference sizes (2048-wide MLPs, 4096 rollouts of 32 steps) are for
  a 29-joint humanoid; scale them down for 16 joints and check the H100's memory in the Modal smoke.
- **Reproducibility**: the paper reports one seed per run; we report several.

## Decisions (settled 2026-12-03)

1. **Code lives in this repo** (`src/walking_leap/wm/`), with everything documented here.
2. **Own project, not tied to Mathias:** the SuperMimic replication is the maintainer's part
   of the work; no alignment check with Mathias is needed for it.
3. **Scope:** velocity following only, flat ground, **no pushes and no getting up for now**.
   Target: the best tracker of forward, back, lateral and turn commands. The motion-tracking
   interface stays as the paper's anchor task (it trains the shared decoder), but the result
   that counts is velocity tracking against `brik_keyboard_v1`.
4. **Modal without asking:** the maintainer gave standing permission to run on Modal (smoke
   tests and full runs). **No laptop smoke tests**: every smoke test runs on Modal (H100),
   so W0-W1's CPU unit tests are the only local checks. This overrides AGENTS.md's "no runs
   beyond smoke tests without approval" for this work only; AGENTS.md should say so when the
   code lands.

## Progress log

- **2026-12-03, code in place** (`src/walking_leap/wm/`, `scripts/train_wm.py`,
  `cluster/modal_wm.py`, task `Walking-Leap-Motion-WM-Flat-v0`, `tests/test_wm.py`: 12 tests
  pass on CPU, including the tiny end-to-end loop and that the exported numpy policy reads
  the same inputs as `real/policy.py`). Written from the paper and the reference code's
  structure, not copied; Apache-2.0 credit stays in this file.
- **Deviations from the paper** (to keep the first version small): one actor over
  `[command, clock, 5 steps of sensors]` instead of a motion encoder + velocity encoder with
  a shared decoder; the clip enters as a reward on the clip-following half of the rollouts
  (the paper's latent alignment, in effect); the world model has no termination head (a soft
  fall rule from the predicted state) and no sim context (clean world); states have no
  position or heading (the dynamics do not depend on them).
- **Modal smoke** (`modal run --detach cluster/modal_wm.py --name smoke --smoke`, 512 envs,
  40 iterations, H100): finite losses, world-model loss 0.58 -> 0.18, no falls, evaluation
  and checkpoint written; about 0.5 s per iteration at that size (eager PyTorch, no CUDA
  graphs). Evaluation after 40 iterations: every key about 0 mm/s (it stands), as expected.

## Available recording checkpoint

The published run `runs/wm/2026-12-03_08-18-59_v0_s42` includes
`model_20000.pt` and its numpy export `policy_20000.npz`. Its
[metrics.jsonl](https://huggingface.co/Autobrik/walking-leap/blob/main/runs/wm/2026-12-03_08-18-59_v0_s42/metrics.jsonl)
logs forward 26.0 mm/s, back -16.8 mm/s, left 12.1 mm/s, right -1.35 mm/s and turns
+10.3 / -13.4 deg/s at iteration 20,000, with zero logged falls for these commands.
These are the trainer's evaluations for seed 42, not a fresh matched baseline test or
a hardware result. The initial smoke's standing behaviour does not describe this later
checkpoint. The exported actor runs in the existing `real/policy.py` velocity interface.

On Anas's PC, this export is named
`brik_supermimic_velocity_v0_it20000.npz` (previously
`brik_supermimic_v0_it20000.npz`). To download the same published export under its
current deployment name, from the repository root:

```sh
curl -fL https://huggingface.co/Autobrik/walking-leap/resolve/main/runs/wm/2026-12-03_08-18-59_v0_s42/policy_20000.npz \
  -o outputs/real/policies/brik_supermimic_velocity_v0_it20000.npz
```

See [deployment names and recording commands](../real/README.md#deployment-policy-names-on-anass-pc).
Renaming the export does not establish a new hardware result.

## Merge validation

- `uv run ruff check src tests scripts` and
  `uv run ruff format --check src tests scripts`: passed.
- `CUDA_VISIBLE_DEVICES="" uv run pytest -q`: 188 passed, including all 12
  `tests/test_wm.py` cases. Local log: `/tmp/walking-leap-merge-pytest.log`.
- `modal run --detach cluster/modal_train.py --task Walking-Leap-Flat-v0 --iterations 10 --num-envs 512 --no-wandb --no-upload --wait`:
  completed on H100. Local log: `/tmp/walking-leap-merge-smoke.log`; Modal volume
  `walking-leap-runs`, run
  `logs/rsl_rl/walking_leap_flat/2026-12-08_00-06-38_Walking-Leap-Flat-v0_s42`.
  This is a baseline regression smoke, not a new world-model learning result.
- The available v0 iteration-20,000 export loaded with `real.policy.VelocityPolicy`;
  its output agreed with the saved torch actor within `3.6e-6` on 32 seeded random
  input windows. No hardware was operated.
- The older lying tracker library is intentionally frozen at commit `4639720`.
  Its regression test now pins that asset, rather than comparing its frame count with
  the panel clips shortened later in `3a6a089`. No motion asset or existing task changed.
