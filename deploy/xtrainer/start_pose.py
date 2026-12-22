"""Start of a screw-task run: reset pose, then on a key press the recorded preset, then the J1-J5 lock.

Every training episode has J1-J5 fixed at one preset, so only J6 and the gripper are learned. The lock
itself is applied by ``XTrainerRealEnvironment.lock_joints``; this module holds the pose file, the paced
motion and the operator keys.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

LOCKED_JOINTS = 5  # J1-J5
DEFAULT_START_POSE = Path(__file__).resolve().parents[2] / "configs/xtrainer/screw_start_pose.json"
DEFAULT_MOVE_SPEED = 0.15  # rad/s, the collector's speed for preset moves
MAX_MOVE_SPEED = 0.35  # rad/s, about the collector's speed for homing
TRACKING_LIMIT_RAD = math.radians(4.0)
ARRIVAL_LIMIT_RAD = math.radians(1.0)
STOP_KEYS = (" ", "q", "Q")
_LOGGER = logging.getLogger(__name__)


class OperatorStop(RuntimeError):
    """The operator pressed the stop key."""


@dataclass(frozen=True)
class StartPose:
    name: str
    joints: np.ndarray  # J1-J6 (rad) at the start of inference
    gripper: float
    home_via: np.ndarray  # J1-J6 (rad)

    @classmethod
    def load(cls, path: Path, start_j6_deg: float | None = None) -> "StartPose":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        preset = np.asarray(data["preset_joints_rad"], dtype=np.float64)
        via = np.deg2rad(np.asarray(data["home_via_deg"], dtype=np.float64))
        gripper = float(data["start_gripper"])
        j6 = float(data["start_j6_deg"] if start_j6_deg is None else start_j6_deg)
        if preset.shape != (6,) or via.shape != (6,) or not np.isfinite(np.r_[preset, via, gripper, j6]).all():
            raise ValueError(f"Invalid start pose file {path}")
        if not 0.9 <= gripper <= 1.0:
            raise ValueError("start_gripper must be open (0.9 to 1.0)")
        return cls(str(data["name"]), np.r_[preset[:LOCKED_JOINTS], math.radians(j6)], gripper, via)

    @property
    def target(self) -> np.ndarray:
        return np.r_[self.joints, self.gripper]


class OperatorKeys:
    """Single key presses from the terminal. Space or q sets ``stop_requested`` at any time."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._continue = threading.Event()
        self._closing = threading.Event()
        self._thread: threading.Thread | None = None
        self._saved: Any = None

    def start(self) -> None:
        if not sys.stdin.isatty():
            raise RuntimeError("The start pose needs a terminal for the operator keys (over ssh use ssh -t); "
                               "--no-start-pose runs without it")
        import termios
        import tty

        fd = sys.stdin.fileno()
        self._saved = termios.tcgetattr(fd)
        tty.setcbreak(fd)  # Ctrl+C still raises SIGINT
        self._thread = threading.Thread(target=self._read, args=(fd,), name="operator-keys", daemon=True)
        self._thread.start()

    def _read(self, fd: int) -> None:
        import os
        import select

        while not self._closing.is_set():
            if select.select([fd], [], [], 0.1)[0]:
                data = os.read(fd, 32)
                if not data:  # terminal gone: nobody can stop the arm from here any more
                    self._stop.set()
                    return
                for key in data.decode("utf-8", errors="ignore"):
                    self.press(key)

    def press(self, key: str) -> None:
        if key in STOP_KEYS:
            self._stop.set()
        elif key in "\r\n":
            self._continue.set()

    def stop_requested(self) -> bool:
        return self._stop.is_set()

    async def confirm(self, message: str) -> None:
        """Wait for Enter pressed after ``message`` is shown (earlier presses do not count)."""
        self._continue.clear()
        print(f"\n>>> {message}\n>>> Enter = continue, Space or q = stop", flush=True)
        while not self._continue.is_set():
            if self._stop.is_set():
                raise OperatorStop("Stopped by the operator")
            await asyncio.sleep(0.05)
        if self._stop.is_set():
            raise OperatorStop("Stopped by the operator")

    def close(self) -> None:
        self._closing.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
            self._thread = None
        if self._saved is not None:
            import termios

            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._saved)
            self._saved = None


async def move_slowly(environment: Any, target: np.ndarray, *, speed: float, control_hz: float,
                      stop_requested: Callable[[], bool], sleep: Any = asyncio.sleep,
                      clock: Any = time.monotonic) -> None:
    """Straight joint-space move at ``speed`` rad/s for the fastest joint, one ServoJ per control period.

    The gripper goes to its target with the first command. Any stop, tracking error or missed arrival
    makes the arm hold where it is.
    """
    if not math.isfinite(speed) or not 0 < speed <= MAX_MOVE_SPEED:
        raise ValueError(f"move speed must be within (0, {MAX_MOVE_SPEED}] rad/s")
    target = np.asarray(target, dtype=np.float64)
    period = 1 / control_hz
    try:
        start = np.asarray(environment.read_state(), dtype=np.float64)
        span = float(np.max(np.abs(target[:6] - start[:6])))
        if span > math.pi:
            raise RuntimeError(f"Refusing a {math.degrees(span):.0f} deg joint move")
        steps = max(1, math.ceil(span / (speed * period)))
        for index in range(1, steps + 1):
            if stop_requested():
                raise OperatorStop("Stopped by the operator during a move")
            started = clock()
            point = target.copy()
            point[:6] = start[:6] + (target[:6] - start[:6]) * index / steps
            environment.apply_action(point, pace=False)
            error = float(np.max(np.abs(np.asarray(environment.read_state())[:6] - point[:6])))
            if error > TRACKING_LIMIT_RAD:
                raise RuntimeError(f"The arm is {math.degrees(error):.1f} deg off the commanded path; move stopped")
            await sleep(max(0.0, period - (clock() - started)))
        deadline = clock() + 3.0
        while True:
            error = float(np.max(np.abs(np.asarray(environment.read_state())[:6] - target[:6])))
            if error <= ARRIVAL_LIMIT_RAD:
                return
            if stop_requested():
                raise OperatorStop("Stopped by the operator during a move")
            if clock() > deadline:
                raise RuntimeError(f"The arm did not reach the target ({math.degrees(error):.1f} deg off)")
            await sleep(period)
    except BaseException:  # includes the cancellation that Ctrl+C causes
        environment.hold()
        raise


async def go_to_start(environment: Any, reset_pose: np.ndarray, pose: StartPose, keys: Any, *, speed: float,
                      control_hz: float, sleep: Any = asyncio.sleep) -> None:
    """Open the gripper, reset pose, key press, preset, lock J1-J5, key press."""
    async def move(joints: np.ndarray, gripper: float) -> None:
        await move_slowly(environment, np.r_[joints, gripper], speed=speed, control_hz=control_hz,
                          stop_requested=keys.stop_requested, sleep=sleep)

    reset_pose = np.asarray(reset_pose, dtype=np.float64)
    here = np.asarray(environment.read_state(), dtype=np.float64)
    if np.max(np.abs(here[:6] - reset_pose[:6])) > math.radians(2):
        # The last run may have ended around the cup: release it, then rise before going back.
        _LOGGER.info("Opening the gripper, then moving to the reset pose through the raised point")
        await move(here[:6], reset_pose[6])
        environment.wait_gripper_settled(float(reset_pose[6]))
        await move(pose.home_via, reset_pose[6])
    await move(reset_pose[:6], reset_pose[6])
    await keys.confirm(f"At the reset pose. Place the cup and clear the path; Enter moves slowly to "
                       f"preset {pose.name!r} (J6 {math.degrees(pose.joints[5]):.1f} deg)")
    await move(pose.joints, pose.gripper)
    environment.lock_joints(pose.joints[:LOCKED_JOINTS])
    environment.wait_gripper_settled(pose.gripper)
    _LOGGER.info("At the preset; J1-J5 locked at %s deg", np.rad2deg(pose.joints[:LOCKED_JOINTS]).round(3).tolist())
    await keys.confirm("At the preset, J1-J5 locked. The gel must not touch anything; Enter starts inference")
