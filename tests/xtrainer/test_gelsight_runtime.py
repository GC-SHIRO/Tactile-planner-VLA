"""GelSight on the robot (plan task 6): capture as recorded, and the tactile window equals the dataset signal."""

import threading
import time
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from deploy.xtrainer.real.hardware import gelsight_markers as gm  # noqa: E402
from deploy.xtrainer.real.hardware import tactile  # noqa: E402
from scripts.xtrainer import add_tactile_to_dataset as conversion  # noqa: E402

CONTRACT = Path(__file__).resolve().parents[2] / "configs/xtrainer/tactile.json"
PITCH = 32


def marker_image(shift=(0, 0), press=0) -> np.ndarray:
    """240x320 RGB gel with a 7 x 9 marker lattice moved by ``shift``; ``press`` brightens a contact patch."""
    img = np.full((240, 320, 3), 180, np.uint8)
    if press:
        cv2.circle(img, (160, 120), 50, (180 + press, 180 + press, 180 + press), -1)
    for r in range(7):
        for c in range(9):
            cv2.circle(img, (32 + c * PITCH + shift[0], 24 + r * PITCH + shift[1]), 4, (40, 40, 40), -1)
    return img


@pytest.fixture(scope="module")
def contract():
    return gm.load_contract(CONTRACT)


# ---------------------------------------------------------------- capture


def collector_pipeline(raw_jpeg: np.ndarray) -> np.ndarray:
    """What X-Trainer-Data-tui saved and the conversion read back, written out step by step."""
    bgr = cv2.imdecode(raw_jpeg, cv2.IMREAD_REDUCED_COLOR_4)
    h, w = bgr.shape[:2]
    bh, bw = int(h * 0.142857), int(w * 0.142857)
    bgr = cv2.resize(bgr[bh:h - bh, bw:w - bw], (320, 240))
    ok, saved = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    return cv2.cvtColor(cv2.imdecode(saved, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def raw_sensor_jpeg(seed=0) -> np.ndarray:
    """A full-size (3280 x 2464) MJPG frame like the Mini's."""
    rng = np.random.default_rng(seed)
    small = cv2.resize(rng.integers(0, 255, (77, 103, 3), dtype=np.uint8), (3280, 2464))
    ok, buffer = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    return buffer.reshape(-1)


def test_frames_are_processed_like_the_recorded_jpegs():
    raw = raw_sensor_jpeg()
    rgb = tactile.process_raw_frame(raw)
    assert rgb.shape == (240, 320, 3) and rgb.dtype == np.uint8
    np.testing.assert_array_equal(rgb, collector_pipeline(raw))


def test_jpeg_round_trip_can_be_skipped():
    raw = raw_sensor_jpeg(1)
    with_jpeg = tactile.process_raw_frame(raw)
    without = tactile.process_raw_frame(raw, jpeg_quality=0)
    assert without.shape == with_jpeg.shape and not np.array_equal(without, with_jpeg)


class FakeCapture:
    """cv2.VideoCapture stand-in giving raw JPEG buffers."""

    def __init__(self, frames, fail_after=None):
        self.frames = frames
        self.reads = 0
        self.fail_after = fail_after
        self.released = False

    def read(self):
        if self.fail_after is not None and self.reads >= self.fail_after:
            return False, None
        frame = self.frames[min(self.reads, len(self.frames) - 1)]
        self.reads += 1
        time.sleep(0.001)
        return True, frame

    def release(self):
        self.released = True


def test_camera_serves_the_newest_processed_frame_and_closes():
    raw = raw_sensor_jpeg(2)
    capture = FakeCapture([raw])
    camera = tactile.GelSightCamera(tactile.GelSightCameraConfig(warmup_frames=3), capture_factory=lambda _c: capture)
    camera.connect()
    try:
        np.testing.assert_array_equal(camera.read_rgb(), collector_pipeline(raw))
        assert capture.reads >= 4  # warmup frames are dropped
    finally:
        camera.close()
    assert capture.released


def test_camera_reports_a_dead_or_stale_reader():
    capture = FakeCapture([raw_sensor_jpeg(3)], fail_after=2)
    camera = tactile.GelSightCamera(tactile.GelSightCameraConfig(warmup_frames=0), capture_factory=lambda _c: capture)
    camera.connect()
    try:
        deadline = time.monotonic() + 2
        while camera._error is None and time.monotonic() < deadline:
            time.sleep(0.005)
        with pytest.raises(RuntimeError, match="reader stopped"):
            camera.read_rgb()
    finally:
        camera.close()

    now = [0.0]
    blocked = threading.Event()

    class SlowCapture(FakeCapture):
        def read(self):
            if self.reads >= 1:
                blocked.wait(2)
            return super().read()

    slow = SlowCapture([raw_sensor_jpeg(4)])
    camera = tactile.GelSightCamera(tactile.GelSightCameraConfig(warmup_frames=0, stale_after_s=0.5),
                                    capture_factory=lambda _c: slow, clock=lambda: now[0])
    camera.connect()
    try:
        camera.read_rgb()
        now[0] = 1.0
        with pytest.raises(RuntimeError, match="ms old"):
            camera.read_rgb()
    finally:
        blocked.set()
        camera.close()


def test_device_resolution(monkeypatch):
    devices = [tactile.GelSightDevice("/dev/video2", "GelSight Mini R0B 2BNK-CE1Q: Ge")]
    monkeypatch.setattr(tactile, "list_gelsight_devices", lambda: devices)
    assert tactile.resolve_device(None) == "/dev/video2"
    assert tactile.resolve_device("2bnk-ce1q") == "/dev/video2"
    assert tactile.resolve_device("4") == 4
    with pytest.raises(RuntimeError, match="matches"):
        tactile.resolve_device("XXXX")
    monkeypatch.setattr(tactile, "list_gelsight_devices", lambda: devices * 2)
    with pytest.raises(RuntimeError, match="exactly one"):
        tactile.resolve_device(None)


# ---------------------------------------------------------------- window


def test_window_matches_the_dataset_conversion(tmp_path, contract):
    """Robot-side values equal add_tactile_to_dataset.encode_episode on the same frames, bit for bit."""
    frames = [marker_image(), marker_image((1, 0)), marker_image((2, 1), press=40), marker_image((3, 1), press=60),
              marker_image((1, -1))]
    paths = []
    for t, frame in enumerate(frames):
        paths.append(tmp_path / f"{t}.png")  # lossless, so both sides see identical pixels
        cv2.imwrite(str(paths[-1]), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    expected, pitch = conversion.encode_episode(paths, contract)

    window = tactile.TactileWindow(16, contract)
    window.start_episode(conversion.read_rgb(paths[0]))  # the reference is frame 0
    assert window.reference.pitch_px == pitch
    for path in paths[1:]:
        window.push(conversion.read_rgb(path))
    values = window.values()
    assert values.shape == (16, 63, 3) and values.dtype == np.float32
    np.testing.assert_array_equal(values[-5:], expected)
    np.testing.assert_array_equal(values[:11], np.repeat(expected[:1], 11, axis=0))  # earliest frame repeated
    np.testing.assert_allclose(expected[1, :, 0], 1.8 / PITCH, rtol=1e-5)  # 1 px right
    assert expected[0].max() == 0 and expected[3, :, 2].max() > 0  # reference zero, contact gives Z'


def test_window_keeps_the_last_frames_oldest_first(contract):
    window = tactile.TactileWindow(4, contract)
    window.start_episode(marker_image())
    for shift in range(6):
        window.push(marker_image((shift % 3, 0)))
    dx = window.values()[:, 0, 0] * PITCH / 1.8
    np.testing.assert_allclose(dx, [2, 0, 1, 2], atol=1e-5)  # shifts of pushes 3..6


def test_window_restarts_with_each_episode(contract):
    window = tactile.TactileWindow(4, contract)
    window.start_episode(marker_image())
    window.push(marker_image((2, 0)))
    window.start_episode(marker_image((2, 0)))  # new reference where the markers now are
    values = window.values()
    assert values.shape == (4, 63, 3) and not values.any()  # only the new reference, exact zeros
    window.push(marker_image((2, 0)))
    assert window.values().max() == 0


def test_window_fails_loudly(contract, monkeypatch):
    window = tactile.TactileWindow(4, contract)
    with pytest.raises(RuntimeError, match="start_episode"):
        window.push(marker_image())
    with pytest.raises(ValueError):
        window.start_episode(np.full((240, 320, 3), 180, np.uint8))  # no lattice: no reference
    window.start_episode(marker_image())
    real_encode = gm.encode

    def lose_one_marker(ref, rgb):
        values, diff = real_encode(ref, rgb)
        values[10, 0] = np.nan  # LK lost marker 10
        return values, diff

    monkeypatch.setattr(tactile.gelsight_markers, "encode", lose_one_marker)
    with pytest.raises(ValueError, match="non-finite"):
        window.push(marker_image())
    monkeypatch.setattr(tactile.gelsight_markers, "encode", real_encode)
    with pytest.raises(ValueError):
        tactile.TactileWindow(0, contract)


def test_sensor_steps_once_per_call(contract):
    class Camera:
        def __init__(self):
            self.frame = marker_image()

        def read_rgb(self):
            return self.frame

    camera = Camera()
    sensor = tactile.GelSightTactileSensor(camera, tactile.TactileWindow(16, contract))
    assert not sensor.started
    sensor.start_episode()
    camera.frame = marker_image((1, 0))
    sensor.step()
    values = sensor.values()
    assert sensor.started and values.shape == (16, 63, 3)
    np.testing.assert_allclose(values[-1, :, 0], 1.8 / PITCH, rtol=1e-5)
    assert sensor.last_encode_ms > 0


def test_default_contract_is_the_repo_contract():
    assert tactile.DEFAULT_CONTRACT == CONTRACT


def test_robot_defaults_match_the_collector_that_recorded_cup_top_1216():
    """X-Trainer-Data-tui [GELSIGHT]/[CAMERA] settings used for the training data.

    border is the ini value 0.142857, not 1/7: int(616 * 0.142857) = 87 rows, int(616 / 7) = 88.
    """
    from scripts.xtrainer import run_real

    cfg = tactile.GelSightCameraConfig()
    assert (cfg.size, cfg.border, cfg.decode_scale, cfg.jpeg_quality) == ((320, 240), 0.142857, 4, 95)
    args = run_real.parse_args(["--host", "localhost"])
    assert args.gelsight_jpeg_quality == 95
    assert (args.camera_width, args.camera_height, args.camera_fps) == (640, 480, 90)
    assert (args.camera_top_serial, args.camera_left_wrist_serial) == ("409122273405", "412622272997")
