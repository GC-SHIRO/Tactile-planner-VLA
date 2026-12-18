"""GelSight RGB capture for the Vision-Direct client.

The sensor is read as a camera and must deliver what the dataset stores:
320x240 RGB, in the device's own orientation. Frames of any other size are rejected rather
than resized, so the policy never sees an image processed differently from its training data.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np


GELSIGHT_OBSERVATION_KEY = "observation.images.gelsight"
GELSIGHT_WIDTH = 320
GELSIGHT_HEIGHT = 240


@dataclass
class GelSightCamera:
    """OpenCV capture of one GelSight. ``source`` is a camera index or a device path."""

    source: int | str = 0
    width: int = GELSIGHT_WIDTH
    height: int = GELSIGHT_HEIGHT
    warmup_frames: int = 10
    capture_factory: Any | None = None
    config: SimpleNamespace = None

    def __post_init__(self) -> None:
        self.config = SimpleNamespace(observation_key=GELSIGHT_OBSERVATION_KEY)
        self._capture = None

    def connect(self) -> None:
        if self._capture is not None:
            return
        factory = self.capture_factory or _open_capture
        capture = factory(self.source, self.width, self.height)
        try:
            for _ in range(max(0, self.warmup_frames)):
                _read_rgb_frame(capture, self.width, self.height)
        except BaseException:
            _release(capture)
            raise
        self._capture = capture

    def read_rgb(self) -> np.ndarray:
        if self._capture is None:
            raise ConnectionError("GelSight camera is not connected")
        return _read_rgb_frame(self._capture, self.width, self.height)

    def close(self) -> None:
        capture, self._capture = self._capture, None
        if capture is not None:
            _release(capture)


def _open_capture(source: int | str, width: int, height: int):
    import cv2

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise ConnectionError(f"Could not open GelSight camera {source!r}")
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return capture


def _read_rgb_frame(capture, width: int, height: int) -> np.ndarray:
    import cv2

    ok, frame = capture.read()
    if not ok or frame is None:
        raise RuntimeError("GelSight camera returned no frame")
    image = np.asarray(frame)
    if image.ndim != 3 or image.shape[2] != 3:
        raise RuntimeError(f"GelSight frame must be HxWx3, got {image.shape}")
    if image.shape[0] != height or image.shape[1] != width:
        raise RuntimeError(
            f"GelSight frame is {image.shape[1]}x{image.shape[0]}, expected {width}x{height}; "
            "configure the device for the recorded resolution instead of resizing"
        )
    if image.dtype != np.uint8:
        raise RuntimeError(f"GelSight frame must be uint8, got {image.dtype}")
    return np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def _release(capture) -> None:
    release = getattr(capture, "release", None)
    if callable(release):
        release()
