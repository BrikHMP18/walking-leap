"""Reproduce the selected aggressive forward and measured long turns on CPU."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import generate_gait_demos as demos  # noqa: E402
import watch_gait_demos as viewer  # noqa: E402

from walking_leap import clips, gait  # noqa: E402


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
  out = tmp_path_factory.mktemp("gait_demos")
  cfg = demos.DemoCfg(hands=0)
  report = demos.generate(out, cfg)
  return out, cfg, report


@pytest.mark.parametrize("command,sign", [("turn_left", 1), ("turn_right", -1)])
def test_long_turn_stops_at_first_measured_goal(generated, command, sign):
  out, cfg, report = generated
  name = f"gait_fast_v0_{command}.npz"
  with np.load(out / name) as saved:
    yaw = demos.heading(saved["body_quat_w"][:, 0])
    start = int(np.flatnonzero(np.any(saved["command"] != 0, axis=1))[0])
    angles = sign * np.degrees(yaw - yaw[start])
    assert angles[-1] >= cfg.turn_degrees - 1e-3
    assert angles[-2] < cfg.turn_degrees + 1e-3
  assert report["passed"] and not report["clips"][name]["replay"]["warnings"]


def test_aggressive_reference_reproduces_targets_and_duration(generated):
  out, cfg, report = generated
  expected, velocity, phase = gait.aggressive_targets(
    clips.RealHand().model, cfg.aggressive_cycles
  )
  targets, start = viewer.load_targets(out, "forward")
  assert start > 0
  with np.load(out / viewer.REFERENCES["forward"][0]) as saved:
    assert np.allclose(targets, expected[: len(targets)], atol=1e-6)
    assert np.allclose(saved["command"], velocity[: len(targets)], atol=1e-6)
    assert np.allclose(saved["phase"], phase[: len(targets)])
  assert len(targets) * gait.KEYFRAME_S == pytest.approx(cfg.duration_s)
  assert (
    np.abs(np.diff(targets, axis=0)).max() / gait.KEYFRAME_S
    <= gait.FAST_GAIT_TARGET_RATE + 1e-4
  )
  quality = report["clips"]["gait_aggressive_v0_forward.npz"]["quality"]
  assert not quality["warnings"]
  assert quality["max_continuous_saturation_s"] < cfg.max_saturation_s
  assert quality["max_ground_penetration_m"] < cfg.max_penetration_m


def test_viewer_rejects_reference_from_failed_validation(generated, tmp_path):
  out, _, report = generated
  failed = {**report, "passed": False}
  (tmp_path / "validation.json").write_text(json.dumps(failed))
  with pytest.raises(ValueError, match="did not pass"):
    viewer.load_targets(tmp_path, "forward")
  assert viewer.load_targets(out, "forward")[0].shape[1] == 16


def test_yaw_measurement_unwraps_both_turn_directions():
  for sign in (-1, 1):
    yaw = np.radians([170, 175, 185, 200]) * sign
    quat = np.column_stack([np.cos(yaw / 2), np.zeros((len(yaw), 2)), np.sin(yaw / 2)])
    measured = demos.heading(quat)
    assert measured[-1] - measured[0] == pytest.approx(sign * np.radians(30))


def test_renderer_lag_finishes_remaining_physics_before_reset():
  # An overshoot used to wrap the clock (or exit) before the final target steps.
  frame, finished = viewer.playback_frame(19.5, 17.0)
  assert (frame, finished) == (849, True)
  assert viewer.playback_frame(2.0, 17.0) == (100, False)


@pytest.mark.parametrize("command", list(viewer.REFERENCES))
def test_worker_completes_physics_after_a_render_stall(
  generated, tmp_path, monkeypatch, command
):
  """Real CPU physics with a fake UI: a stalled render still reaches the target end."""
  from argparse import Namespace
  from contextlib import nullcontext
  from types import SimpleNamespace

  out, _, _ = generated
  clock = {"now": 0.0}

  class Window:
    cam = SimpleNamespace(lookat=np.zeros(3), azimuth=0, elevation=0, distance=0)

    def __enter__(self):
      return self

    def __exit__(self, *args):
      return False

    def is_running(self):
      return True

    def lock(self):
      return nullcontext()

    def sync(self):
      clock["now"] += 20.0  # A render stalls longer than the entire 17 s loop.

    def set_texts(self, texts):
      pass

  monkeypatch.setattr(viewer.mujoco.viewer, "launch_passive", lambda *a, **k: Window())
  monkeypatch.setattr(
    viewer,
    "time",
    SimpleNamespace(monotonic=lambda: clock["now"], sleep=lambda _: None),
  )
  (tmp_path / "start.txt").write_text("0")
  viewer.worker(
    Namespace(
      data_dir=out, command=command, run_dir=tmp_path, period=17.0, loops=1, fps=30.0
    )
  )
  status = json.loads((tmp_path / f"{command}.status.json").read_text())
  finished = json.loads((tmp_path / f"{command}.finished.json").read_text())
  assert finished["completed_loops"] == 1 and finished["reason"] == "limit"
  assert status["frame"] == 850 and status["finite"] and not status["warnings"]
  if command != "forward":
    assert abs(status["turn_deg"]) >= 90
