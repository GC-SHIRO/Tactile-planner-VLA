"""Recording a mock run and rendering its demo video (no hardware, no server)."""

import json
import shutil
import subprocess
import time

import cv2
import numpy as np
import pytest

from deploy.xtrainer.run_recorder import RunRecorder
from scripts.xtrainer import run_real
from test_start_pose import Keys, make_environment, mock, run_client
from tools.render_run_demo import Run, reliable_markers


def events(folder, name):
    lines = (folder / "control.jsonl").read_text(encoding="utf-8").splitlines()
    return [r for r in map(json.loads, lines) if r["event"] == name]


def record(folder):
    env = make_environment(control_hz=50)
    run_client(env, Keys(), mock(), "--record-video", str(folder))
    return env


def test_a_run_is_recorded_on_the_clock_of_the_control_log(tmp_path):
    folder = tmp_path / "run"
    env = record(folder)
    assert env.left_arm.disabled
    frames = [json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()]
    steps = events(folder, "control_step")
    assert len(steps) == 40 and len(frames) >= 30
    # the mock answers at once, so the first step can come before the recorder thread has run
    assert frames[0]["t"] <= steps[0]["send_started_monotonic"] + 0.05 and frames[-1]["t"] >= steps[-1]["send_started_monotonic"] - 0.1
    assert all(f["sources"] == ["left_wrist", "top"] for f in frames)
    chunks = events(folder, "action_chunk")
    assert chunks[0]["control_timestep"] == 0
    for chunk in chunks:  # the logged plan is what the loop then executes
        step = steps[chunk["control_timestep"]]
        assert step["queued_action"] == pytest.approx(chunk["actions"][0], abs=1e-5)
    number, turn, gripper = Run(folder).plan(0.4)
    assert number > 1 and np.isfinite([turn, gripper]).all()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_the_demo_video_is_rendered(tmp_path):
    folder = tmp_path / "run"
    record(folder)
    run_real.render_demo(folder)
    video = cv2.VideoCapture(str(folder / "demo.mp4"))
    frames = len((folder / "frames.jsonl").read_text().splitlines())
    assert (video.get(3), video.get(4)) == (1920, 1080)
    assert video.get(7) >= frames + 3 * 50 - 2  # the last frame is held for END_HOLD_S at the 50 Hz of this run


def test_recording_failures_never_reach_the_run(tmp_path, monkeypatch):
    def broken():
        raise RuntimeError("camera gone")
    recorder = RunRecorder(tmp_path / "a", {"good": lambda: np.zeros((8, 8, 3), np.uint8), "bad": broken}, hz=100)
    recorder.start()
    time.sleep(0.2)
    recorder.stop()
    assert recorder.frames > 5 and not list((tmp_path / "a/frames/bad").iterdir())
    # a full disk ends the recording only
    monkeypatch.setattr(RunRecorder, "_write", staticmethod(lambda *a: (_ for _ in ()).throw(OSError("disk full"))))
    record(tmp_path / "b")
    assert events(tmp_path / "b", "run_end")[0]["reason"] == "max_steps"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("no process")))
    run_real.render_demo(tmp_path / "b")
    # a recorder that cannot even start
    (tmp_path / "c").write_text("a file, not a folder")
    RunRecorder(tmp_path / "c", {"x": broken}, hz=10).start()


def test_a_slow_disk_does_not_delay_the_control_loop(tmp_path, monkeypatch):
    monkeypatch.setattr(RunRecorder, "_write", staticmethod(lambda *a: time.sleep(0.2)))
    record(tmp_path / "run")
    intervals = [r["send_interval_ms"] for r in events(tmp_path / "run", "control_step")[1:]]
    assert np.median(intervals) == pytest.approx(20, abs=3)


def test_an_existing_folder_is_refused_before_anything_moves(tmp_path):
    env = make_environment()
    with pytest.raises(ValueError, match="already exists"):
        run_client(env, Keys(), mock(), "--record-video", str(tmp_path))
    assert not env.left_arm.commands


def test_default_folder_and_nothing_to_render(tmp_path):
    args = run_real.parse_args(["--host", "h", "--record-video", "--log-control"])
    assert args.record_video.parent == run_real.DEFAULT_RUNS_DIR
    assert run_real.parse_args(["--host", "h"]).record_video is None
    run_real.render_demo(tmp_path / "missing")


def test_marker_filter():
    cells = np.array([(r, c) for r in range(7) for c in range(9)])
    shear = np.tile([8.0, 9.0], (63, 1))
    assert reliable_markers(shear, cells, 32.1).all()
    shear[30] = [-8, -6]  # snapped to the wrong marker
    assert np.flatnonzero(~reliable_markers(shear, cells, 32.1)).tolist() == [30]
    shear[:20] = [10, -28]  # a slip: the drawing is dropped as a whole
    assert not reliable_markers(shear, cells, 32.1).any()
    shear[:] = np.nan
    assert not reliable_markers(shear, cells, 32.1).any()


def test_plan_arrows_follow_the_layout():
    from tools.render_run_demo import PLAN_LAYOUTS, draw_plan
    for name, layout in PLAN_LAYOUTS.items():
        image = np.zeros((480, 640, 3), np.uint8)
        draw_plan(image, 20.0, -0.5, layout)
        ys, xs = np.nonzero(image.any(axis=2))
        arc_y = layout["centre"][1] + layout["radius"] * np.sin(np.radians(layout["arc_at"]))
        assert abs(np.median(ys) - np.mean([arc_y, layout["fingers_y"]])) < 60, name
        assert xs.min() < layout["fingers_x"][0] < layout["fingers_x"][1] < xs.max(), name
