"""GelSight Mini on the robot: V4L2 capture and the tactile window sent to Pi05.

The capture reproduces the collector that recorded the training data (X-Trainer-Data-tui
``dobot_control/cameras/gelsight_camera.py`` and ``collector.py``, Cup_top_1216): the Mini is a UVC
camera giving MJPG 3280x2464; each raw JPEG is decoded at 1/4 scale (libjpeg DCT scaling), 1/7 is
cut from every side, the rest is resized to 320x240, and the frame is saved as a quality-95 JPEG. The
training signal was computed from those saved JPEGs, so :class:`GelSightCamera` passes every frame
through the same JPEG round trip before encoding.

:class:`TactileWindow` turns frames into the training signal with the shared marker encoder
(``gelsight_markers.py``) exactly like ``scripts/xtrainer/add_tactile_to_dataset.py``: the
reference is the first frame of the episode (no contact), every later frame is tracked in one step
from that reference and converted with ``to_stored``. One frame is pushed per control step into a
ring buffer of the training window length; until it is full, the earliest frame is repeated, as
LeRobot pads the start of an episode. Nothing here needs torch.
"""

from __future__ import annotations

import collections
import glob
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from deploy.xtrainer.real.hardware import gelsight_markers

TACTILE_KEY = "observation.tactile.gelsight"
DEFAULT_CONTRACT = Path(__file__).resolve().parents[4] / "configs/xtrainer/tactile.json"
GELSIGHT_NAME = "GelSight Mini"
_REDUCED_FLAGS = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4,
                  8: cv2.IMREAD_REDUCED_COLOR_8}
_LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------- frame processing (as recorded)


def crop_resize(bgr: np.ndarray, border: float, size: tuple[int, int]) -> np.ndarray:
    """Cut ``border`` (fraction of height/width) from every side, then resize to ``size`` = (w, h)."""
    h, w = bgr.shape[:2]
    bh, bw = int(h * border), int(w * border)
    if bh or bw:
        bgr = bgr[bh:h - bh, bw:w - bw]
    if (bgr.shape[1], bgr.shape[0]) != tuple(size):
        bgr = cv2.resize(bgr, tuple(size))
    return bgr


def jpeg_round_trip(bgr: np.ndarray, quality: int) -> np.ndarray:
    """Encode and decode as the collector's saved JPEG (``quality`` 0 skips it)."""
    if quality <= 0:
        return bgr
    ok, buffer = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("GelSight JPEG encode failed")
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def process_raw_frame(frame: np.ndarray, *, decode_scale: int = 4, border: float = 0.142857,
                      size: tuple[int, int] = (320, 240), jpeg_quality: int = 95) -> np.ndarray:
    """One raw MJPG buffer (or an already decoded BGR frame) -> RGB uint8 [h, w, 3] as recorded."""
    if frame.ndim == 3 and frame.shape[2] == 3:
        bgr = frame  # a backend that ignored CONVERT_RGB=0 already decoded it at full size
    else:
        bgr = cv2.imdecode(np.asarray(frame).reshape(-1), _REDUCED_FLAGS[decode_scale])
        if bgr is None:
            raise RuntimeError("GelSight JPEG decode failed")
    bgr = jpeg_round_trip(crop_resize(bgr, border, size), jpeg_quality)
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


# ---------------------------------------------------------------- V4L2 camera


@dataclass(frozen=True)
class GelSightDevice:
    path: str  # /dev/videoN
    name: str  # V4L2 card name, e.g. "GelSight Mini R0B 2BNK-CE1Q: Ge"


def list_gelsight_devices() -> list[GelSightDevice]:
    """Connected GelSight Minis (Linux; the second UVC metadata node of each sensor is skipped)."""
    devices = []
    for node in sorted(glob.glob("/sys/class/video4linux/video*"),
                       key=lambda p: int("".join(ch for ch in os.path.basename(p) if ch.isdigit()) or 0)):
        name = _read_text(os.path.join(node, "name"))
        if GELSIGHT_NAME.lower() not in name.lower() or _read_text(os.path.join(node, "index")) not in ("", "0"):
            continue
        devices.append(GelSightDevice(path="/dev/" + os.path.basename(node), name=name))
    return devices


def _read_text(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as file:
            return file.read().strip()
    except OSError:
        return ""


def resolve_device(device: str | None) -> int | str:
    """``None``/empty: the only connected Mini. Else a /dev path, an OpenCV index or a V4L2 name fragment."""
    devices = list_gelsight_devices()
    if not device:
        if len(devices) != 1:
            raise RuntimeError(f"Expected exactly one GelSight Mini, found {[d.name for d in devices]}; "
                               "pass --gelsight-device")
        return devices[0].path
    if device.isdigit():
        return int(device)
    if device.startswith("/dev/"):
        return os.path.realpath(device)
    matches = [d for d in devices if device.lower() in d.name.lower()]
    if len(matches) != 1:
        raise RuntimeError(f"GelSight device {device!r} matches {[d.name for d in matches]} "
                           f"(connected: {[d.name for d in devices]})")
    return matches[0].path


@dataclass(frozen=True)
class GelSightCameraConfig:
    device: str | None = None
    size: tuple[int, int] = (320, 240)
    border: float = 0.142857
    decode_scale: int = 4
    jpeg_quality: int = 95
    warmup_frames: int = 10
    stale_after_s: float = 0.5  # read_rgb() fails if the newest frame is older than this


class GelSightCamera:
    """Background reader keeping the newest frame, already processed as recorded (decode, crop,
    resize, JPEG round trip happen in the reader thread, as in the collector, not in the control loop)."""

    def __init__(self, config: GelSightCameraConfig = GelSightCameraConfig(), *, capture_factory: Any = None,
                 clock: Any = time.monotonic) -> None:
        if config.decode_scale not in _REDUCED_FLAGS:
            raise ValueError(f"decode_scale must be one of {sorted(_REDUCED_FLAGS)}")
        self.config = config
        self._capture_factory = capture_factory
        self._clock = clock
        self._cap = None
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_time = 0.0
        self._error: BaseException | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def connect(self) -> None:
        if self._thread is not None:
            return
        try:
            self._open()
        except BaseException:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            raise
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="gelsight", daemon=True)
        self._thread.start()

    def _open(self) -> None:
        if self._capture_factory is not None:
            self._cap = self._capture_factory(self.config)
        else:
            source = resolve_device(self.config.device)
            api = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
            self._cap = cv2.VideoCapture(source, api)
            if not self._cap.isOpened():
                raise RuntimeError(f"Cannot open GelSight {source}")
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self._cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # raw JPEG, decoded at reduced scale
        for _ in range(self.config.warmup_frames):  # the first frames after opening are dark
            self._grab()
        self._store(self._process(self._grab()))

    def _grab(self) -> np.ndarray:
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError("GelSight read failed (device disconnected?)")
        return frame

    def _process(self, frame: np.ndarray) -> np.ndarray:
        cfg = self.config
        return process_raw_frame(frame, decode_scale=cfg.decode_scale, border=cfg.border, size=cfg.size,
                                 jpeg_quality=cfg.jpeg_quality)

    def _store(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frame, self._frame_time = frame, self._clock()

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                self._store(self._process(self._grab()))
        except BaseException as exc:  # reported to the control loop by read_rgb()
            self._error = exc

    def read_rgb(self) -> np.ndarray:
        """The newest frame as RGB uint8 [240, 320, 3], processed like the recorded JPEGs."""
        if self._error is not None:
            raise RuntimeError(f"GelSight reader stopped: {self._error}") from self._error
        with self._lock:
            frame, frame_time = self._frame, self._frame_time
        if frame is None:
            raise RuntimeError("GelSight is not connected")
        age = self._clock() - frame_time
        if age > self.config.stale_after_s:
            raise RuntimeError(f"GelSight frame is {age * 1000:.0f} ms old")
        return frame

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                # Reader still blocked in cap.read(): releasing now could crash it; the daemon
                # thread ends with the process.
                _LOGGER.warning("GelSight reader did not stop; leaving the capture open")
                return
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None


# ---------------------------------------------------------------- tactile window


class TactileWindow:
    """Reference, one-step marker tracking and the [window, 63, 3] ring buffer of stored values."""

    def __init__(self, window: int, contract: gelsight_markers.Contract) -> None:
        if window < 1:
            raise ValueError("window must be positive")
        self.window = window
        self.contract = contract
        self.reference: gelsight_markers.Reference | None = None
        self._frames: collections.deque[np.ndarray] = collections.deque(maxlen=window)

    @classmethod
    def from_contract(cls, window: int, contract_path: str | Path = DEFAULT_CONTRACT) -> "TactileWindow":
        return cls(window, gelsight_markers.load_contract(contract_path))

    @property
    def started(self) -> bool:
        return self.reference is not None

    def start_episode(self, rgb: np.ndarray) -> None:
        """Take ``rgb`` (gripper open, no contact) as the reference and restart the window with it.

        The reference is frame 0, as in the dataset: its encoding (exact zeros) is the first entry,
        so the first observation's window is 16 copies of it, like the first row of every episode.
        """
        reference = gelsight_markers.build_reference(np.ascontiguousarray(rgb))
        gelsight_markers.check_reference(reference)
        self.reference = reference
        self._frames.clear()
        self.push(reference.frame)
        _LOGGER.info("GelSight reference: %d markers, pitch %.2f px", len(reference.centers), reference.pitch_px)

    def encode(self, rgb: np.ndarray) -> np.ndarray:
        """Stored values [63, 3] = [dx_mm, dy_mm, Z'] of one frame; raises on a lost marker."""
        if self.reference is None:
            raise RuntimeError("TactileWindow.start_episode() must run before encoding")
        values, _ = gelsight_markers.encode(self.reference, np.ascontiguousarray(rgb))
        return gelsight_markers.to_stored(values, self.reference.pitch_px, self.contract)

    def push(self, rgb: np.ndarray) -> np.ndarray:
        stored = self.encode(rgb)
        self._frames.append(stored)
        return stored

    def values(self) -> np.ndarray:
        """float32 [window, 63, 3], oldest first; the earliest frame repeats until the window is full."""
        if not self._frames:
            raise RuntimeError("No GelSight frame pushed since start_episode()")
        frames = list(self._frames)
        frames = [frames[0]] * (self.window - len(frames)) + frames
        return np.stack(frames).astype(np.float32, copy=False)


class GelSightTactileSensor:
    """Camera + window, driven once per control step by the real environment."""

    def __init__(self, camera: Any, window: TactileWindow) -> None:
        self.camera = camera
        self.window = window
        self.last_encode_ms = 0.0

    @property
    def started(self) -> bool:
        return self.window.started

    def connect(self) -> None:
        self.camera.connect()

    def close(self) -> None:
        self.camera.close()

    def start_episode(self) -> None:
        self.window.start_episode(self.camera.read_rgb())

    def step(self) -> None:
        """Encode the newest frame into the window (call exactly once per control step)."""
        started = time.perf_counter()
        self.window.push(self.camera.read_rgb())
        self.last_encode_ms = (time.perf_counter() - started) * 1000

    def values(self) -> np.ndarray:
        return self.window.values()
