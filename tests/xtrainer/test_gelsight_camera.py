import numpy as np
import pytest

from deploy.xtrainer.real.hardware.gelsight_camera import GELSIGHT_OBSERVATION_KEY, GelSightCamera


class FakeCapture:
    def __init__(self, frame):
        self.frame = frame
        self.released = False

    def read(self):
        return True, self.frame.copy()

    def release(self):
        self.released = True


def camera_with(frame):
    capture = FakeCapture(frame)
    return GelSightCamera(source=0, warmup_frames=1, capture_factory=lambda *_: capture), capture


def test_reads_320x240_bgr_as_rgb():
    bgr = np.zeros((240, 320, 3), dtype=np.uint8)
    bgr[..., 0] = 200  # blue channel in OpenCV order
    camera, _ = camera_with(bgr)
    camera.connect()
    image = camera.read_rgb()
    assert image.shape == (240, 320, 3) and image.dtype == np.uint8
    assert image[0, 0].tolist() == [0, 0, 200]
    assert camera.config.observation_key == GELSIGHT_OBSERVATION_KEY


@pytest.mark.parametrize("shape", [(480, 640, 3), (240, 300, 3)])
def test_wrong_resolution_is_rejected_not_resized(shape):
    camera, capture = camera_with(np.zeros(shape, dtype=np.uint8))
    with pytest.raises(RuntimeError, match="expected 320x240"):
        camera.connect()
    assert capture.released


def test_run_real_defaults_to_21_hz_without_right_wrist_flag():
    import scripts.xtrainer.run_real as run_real

    args = run_real.parse_args(["--host", "localhost"])
    assert args.control_hz == 21.0
    assert not hasattr(args, "rotate_right_wrist")
    with pytest.raises(SystemExit):
        run_real.parse_args(["--rotate-right-wrist"])
