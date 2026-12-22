"""X-trainer real-robot environment adapter (left arm, two cameras, optional GelSight).

This layer owns real-hardware safety checks and resource cleanup. It deliberately
stays outside LeRobot's global Robot factory for the first deployment version.

State and action are 7-dim: left joints 1-6 (rad) and the left gripper (0-1), the layout of
doc/archive/tactile_integration.md section 1. The right arm is not connected.

With a GelSight sensor, exactly one tactile frame is encoded per control step, like one dataset
row per recorded step: ``get_observation`` encodes the newest frame (so the window it returns ends
at this step), and ``apply_action`` encodes one only if no observation was taken since the last
action. ``get_observation_after_action`` encodes none: it follows an action that just did. The window starts at ``start_tactile_episode`` (reference = that frame).
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from deploy.xtrainer.real.hardware.dobot_xtrainer import DEFAULT_CONTROL_HZ
from deploy.xtrainer.image_tools import validate_camera_observations
from deploy.xtrainer.real.hardware.realsense_camera import DEFAULT_XTRAINER_CAMERA_CONFIGS


STATE_KEY = "observation.state"
TASK_KEY = "task"
TOP_IMAGE_KEY = "observation.images.top"
LEFT_WRIST_IMAGE_KEY = "observation.images.left_wrist"
TACTILE_KEY = "observation.tactile.gelsight"
IMAGE_KEYS = (TOP_IMAGE_KEY, LEFT_WRIST_IMAGE_KEY)
ACTION_DIM = 7
JOINT_INDICES = slice(0, 6)
GRIPPER_INDEX = 6
# A locked joint may read this far from its locked value before the run stops.
LOCK_TOLERANCE_RAD = float(np.deg2rad(3.0))
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class XTrainerSafetyConfig:
    # Policy deployment defaults intentionally do not alter the policy action.
    # Hardware/controller limits remain the final protection; callers that need
    # conservative motion can explicitly supply finite limits.
    max_joint_delta_rad: float = float("inf")
    max_gripper_delta: float = float("inf")
    ramp_step_rad: float = 0.01
    ramp_max_steps: int = 100
    gripper_update_threshold: float = 0.0
    joint_position_limit_rad: tuple[float, float] = (-float("inf"), float("inf"))
    gripper_limit: tuple[float, float] = (0.0, 1.0)
    require_finite_actions: bool = True


@dataclass
class XTrainerRealEnvironment:
    """Adapter exposing reset/get_observation/apply_action/close for X-trainer."""

    left_arm: Any
    left_gripper: Any
    cameras: dict[str, Any]
    task: str
    safety: XTrainerSafetyConfig = field(default_factory=XTrainerSafetyConfig)
    tactile: Any | None = None  # GelSightTactileSensor; None for a checkpoint without touch
    control_hz: float = DEFAULT_CONTROL_HZ
    sleep_fn: Any = time.sleep
    _last_state: np.ndarray | None = field(default=None, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)
    _enabled_arms: list[Any] = field(default_factory=list, init=False, repr=False)
    _tactile_step_done: bool = field(default=False, init=False, repr=False)
    _holding: bool = field(default=False, init=False, repr=False)
    _lock: np.ndarray | None = field(default=None, init=False, repr=False)

    last_observation_timing_ms: dict[str, float] = field(default_factory=dict, init=False)
    last_action_timing_ms: dict[str, float] = field(default_factory=dict, init=False)
    _timing_action_count: int = field(default=0, init=False, repr=False)

    _action_workers: ThreadPoolExecutor | None = field(default=None, init=False, repr=False)

    @staticmethod
    def _timed(timings, name, operation, *args):
        started = time.perf_counter()
        try:
            return operation(*args)
        finally:
            timings[name] = (time.perf_counter() - started) * 1000

    def reset(self) -> dict[str, Any]:
        self._closed = False
        self._lock = None
        self._connect_all()
        self._last_state = self._read_state()
        return self.get_observation()

    def get_observation_after_action(self) -> dict[str, Any]:
        """Observation taken right after ``apply_action``, in the idle part of the control period.

        That action has just encoded this step's GelSight frame, so the window is used as it is.
        """
        return self._observe(encode_tactile=False)

    def get_observation(self) -> dict[str, Any]:
        return self._observe(encode_tactile=True)

    def _observe(self, *, encode_tactile: bool) -> dict[str, Any]:
        started = time.perf_counter()
        self.last_observation_timing_ms = {}
        state = self._locked_state(self._read_state())
        camera_observations = self._read_images()
        observation = {STATE_KEY: state, **camera_observations, TASK_KEY: self.task}
        if self.tactile is not None and self.tactile.started:
            if encode_tactile and not self._tactile_step_done:
                self._timed(self.last_observation_timing_ms, "gelsight", self.tactile.step)
                self._tactile_step_done = True
            observation[TACTILE_KEY] = self.tactile.values()
        self._last_state = state.copy()
        self.last_observation_timing_ms["total"] = (time.perf_counter() - started) * 1000
        _LOGGER.info("Observation stages ms: %s", {k: round(v, 2) for k, v in self.last_observation_timing_ms.items()})
        return observation

    def read_state(self) -> np.ndarray:
        """Measured joints and gripper (no cameras, no GelSight, no lock)."""
        return self._read_state()

    def lock_joints(self, joints: Any) -> None:
        """Hold the first joints (J1-J5 in the screw task) at fixed values from now on.

        Every action has them replaced, whatever the policy returns, and observations report exactly
        the locked values. The second part matters: these joints are constant in the training data, so
        their normalization range is zero and any encoder noise would reach the policy as an extreme
        value. A joint that really moved away from the lock raises instead.
        """
        lock = np.asarray(joints, dtype=np.float32)
        if lock.ndim != 1 or not 0 < len(lock) <= 6 or not np.isfinite(lock).all():
            raise ValueError("lock_joints needs 1 to 6 finite joint values")
        previous, self._lock = self._lock, lock
        try:
            self._locked_state(self._read_state())
        except BaseException:
            self._lock = previous
            raise

    def _locked_state(self, state: np.ndarray) -> np.ndarray:
        if self._lock is None:
            return state
        error = np.abs(state[:len(self._lock)] - self._lock)
        if np.max(error) > LOCK_TOLERANCE_RAD:
            joint = int(np.argmax(error))
            raise RuntimeError(f"J{joint + 1} is {np.rad2deg(error[joint]):.1f} deg away from its locked position")
        state = state.copy()
        state[:len(self._lock)] = self._lock
        return state

    def hold(self) -> np.ndarray:
        """Command the measured state (no cameras, no GelSight), e.g. when stopping after an error."""
        self.last_observation_timing_ms = {}
        state = self._read_state()
        self._last_state = state.copy()
        self._holding = True
        try:
            return self.apply_action(state, pace=False)
        finally:
            self._holding = False

    def start_tactile_episode(self) -> None:
        """Take the current GelSight frame as this episode's reference (gripper open, no contact)."""
        if self.tactile is None:
            raise RuntimeError("No GelSight sensor configured")
        self.tactile.start_episode()
        # The reference itself is this control step's frame (frame 0 of a training episode).
        self._tactile_step_done = True

    def wait_gripper_settled(self, target: float, *, tolerance: float = 0.05, settle_s: float = 1.0,
                             timeout_s: float = 5.0, poll_s: float = 0.05, clock: Any = time.monotonic) -> float:
        """Wait until the left gripper reads ``target`` (and stays there), then ``settle_s`` more.

        Used before the GelSight reference: gripper writes do not block, so right after the reset
        ramp the fingers (and the gel) may still be moving or touching the object.
        """
        deadline = clock() + timeout_s
        previous = None
        while True:
            value = float(self.left_gripper.read())
            if abs(value - target) <= tolerance and previous is not None and abs(value - previous) <= 0.01:
                break
            if clock() > deadline:
                raise RuntimeError(f"Left gripper reads {value:.3f}, expected {target:.3f} before the GelSight "
                                   "reference; release the object and retry")
            previous = value
            self.sleep_fn(poll_s)
        self.sleep_fn(settle_s)
        return value

    def apply_action(self, action: Any, *, pace: bool = True) -> np.ndarray:
        """Validate, limit, and send one action.

        ``pace=False`` lets an external control loop or smooth reset send actions
        without adding another control-period delay.
        """

        action = self._validate_action(action)
        if self._lock is not None and not self._holding:  # hold() keeps the measured pose
            action = action.copy()
            action[:len(self._lock)] = self._lock
        if self._last_state is None:
            self._last_state = self._read_state()
        limited = self._limit_action(action, self._last_state)

        timings = {}
        started = time.perf_counter()
        # Independent hardware connections run concurrently. Join the entire batch
        # before the next action so each connection has only one request in flight.
        if self._action_workers is None:
            self._action_workers = ThreadPoolExecutor(max_workers=4, thread_name_prefix="xtrainer-action")
        operations = [
            ("left_arm", self.left_arm.move_joints, limited[JOINT_INDICES]),
            ("left_gripper", self._write_gripper_if_needed, self.left_gripper, limited[GRIPPER_INDEX],
             self._last_state[GRIPPER_INDEX]),
        ]
        futures = []
        try:
            for name, operation, *args in operations:
                futures.append(self._action_workers.submit(self._timed, timings, name, operation, *args))
        finally:
            # Also drain successful submissions if submission itself fails.
            wait(futures)
        for future in futures:
            future.result()
        if self.tactile is not None and self.tactile.started and not self._holding:
            # One tactile frame per control step: this step's observation already encoded one.
            if not self._tactile_step_done:
                self._timed(timings, "gelsight", self.tactile.step)
            self._tactile_step_done = False
        timings["total"] = (time.perf_counter() - started) * 1000
        self.last_action_timing_ms = timings
        self._timing_action_count += 1
        # Keep console logging bounded; every step is available in the JSONL trace.
        if self._timing_action_count % max(1, round(self.control_hz)) == 0:
            _LOGGER.info("Action stages ms: %s", {k: round(v, 2) for k, v in timings.items()})
        if pace:
            self.sleep_fn(max(0.0, 1.0 / self.control_hz - (time.perf_counter() - started)))
        self._last_state = limited.copy()
        return limited

    def enable_arms(self) -> None:
        """Enable the left arm as one fail-closed operation.

        Connecting the environment never enables motion by itself. The real
        runner must call this method only after an explicit execute decision.
        """

        if self._enabled_arms:
            return
        enabled: list[Any] = []
        try:
            for arm in (self.left_arm,):
                enable = getattr(arm, "enable", None)
                if not callable(enable):
                    raise TypeError("X-trainer arm does not provide enable()")
                enable()
                enabled.append(arm)
        except BaseException:
            for arm in reversed(enabled):
                self._disable_arm(arm)
            raise
        self._enabled_arms = enabled

    def disable_arms(self) -> None:
        """Best-effort arm disable used by normal and exceptional cleanup."""

        enabled, self._enabled_arms = self._enabled_arms, []
        for arm in reversed(enabled):
            self._disable_arm(arm)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._action_workers is not None:
            self._action_workers.shutdown(wait=True)
            self._action_workers = None
        self.disable_arms()
        for resource in [
            *self.cameras.values(),
            *([self.tactile] if self.tactile is not None else []),
            self.left_gripper,
            self.left_arm,
        ]:
            self._close_resource(resource)

    def _connect_all(self) -> None:
        opened: list[Any] = []
        resources = [
            self.left_arm,
            self.left_gripper,
            *self.cameras.values(),
            *([self.tactile] if self.tactile is not None else []),
        ]
        try:
            for resource in resources:
                connect = getattr(resource, "connect", None)
                if callable(connect):
                    connect()
                    opened.append(resource)
        except BaseException:
            for resource in reversed(opened):
                self._close_resource(resource)
            raise

    @staticmethod
    def _close_resource(resource: Any) -> None:
        close = getattr(resource, "close", None)
        if not callable(close):
            return
        try:
            close()
        except Exception:
            _LOGGER.warning("Failed to close X-trainer resource %r", resource, exc_info=True)

    @staticmethod
    def _disable_arm(arm: Any) -> None:
        disable = getattr(arm, "disable", None)
        if not callable(disable):
            return
        try:
            disable()
        except Exception:
            _LOGGER.warning("Failed to disable X-trainer arm %r", arm, exc_info=True)

    def _read_state(self) -> np.ndarray:
        left = np.asarray(self._timed(self.last_observation_timing_ms, "left_GetAngle", self.left_arm.read_joints), dtype=np.float64)
        if left.shape != (6,):
            raise ValueError(f"left arm state must have shape (6,), got {left.shape}")
        left_gripper = float(self._timed(self.last_observation_timing_ms, "left_gripper_read", self.left_gripper.read))
        state = np.concatenate([left, [left_gripper]]).astype(np.float32)
        if not np.all(np.isfinite(state)):
            raise ValueError("X-trainer state contains NaN or Inf")
        return state

    def _read_images(self) -> dict[str, np.ndarray]:
        observations = {}
        for name, camera in self.cameras.items():
            config = getattr(camera, "config", None)
            observation_key = getattr(config, "observation_key", DEFAULT_XTRAINER_CAMERA_CONFIGS[name].observation_key)
            observations[observation_key] = self._timed(self.last_observation_timing_ms, f"camera_{name}", camera.read_rgb)
        return validate_camera_observations(observations, IMAGE_KEYS)

    def _validate_action(self, action: Any) -> np.ndarray:
        array = np.asarray(action, dtype=np.float64)
        if array.shape != (ACTION_DIM,):
            raise ValueError(f"X-trainer action must have shape ({ACTION_DIM},), got {array.shape}")
        if self.safety.require_finite_actions and not np.all(np.isfinite(array)):
            raise ValueError("X-trainer action contains NaN or Inf")
        return array

    def _limit_action(self, action: np.ndarray, current_state: np.ndarray) -> np.ndarray:
        limited = action.copy()
        joint_min, joint_max = self.safety.joint_position_limit_rad
        gripper_min, gripper_max = self.safety.gripper_limit

        joint_indices = np.r_[JOINT_INDICES]
        deltas = limited[joint_indices] - current_state[joint_indices]
        deltas = np.clip(deltas, -self.safety.max_joint_delta_rad, self.safety.max_joint_delta_rad)
        limited[joint_indices] = current_state[joint_indices] + deltas
        limited[joint_indices] = np.clip(limited[joint_indices], joint_min, joint_max)

        for idx in (GRIPPER_INDEX,):
            delta = float(np.clip(limited[idx] - current_state[idx], -self.safety.max_gripper_delta, self.safety.max_gripper_delta))
            limited[idx] = np.clip(current_state[idx] + delta, gripper_min, gripper_max)
        return limited.astype(np.float32)

    def _write_gripper_if_needed(self, gripper: Any, target: float, current: float) -> None:
        if abs(float(target) - float(current)) >= self.safety.gripper_update_threshold:
            gripper.write(float(target))

    def _sleep_control_period(self) -> None:
        if self.control_hz > 0:
            self.sleep_fn(1.0 / self.control_hz)

    def smooth_reset(self, target_state: Any) -> np.ndarray:
        """Interpolate to ``target_state`` using the LingBot reset semantics."""

        target = self._validate_action(target_state)
        if self._last_state is None:
            self._last_state = self._read_state()
        start = self._last_state.copy()
        max_delta = float(np.max(np.abs(target - start)))
        steps = min(
            int(np.ceil(max_delta / max(self.safety.ramp_step_rad, 1e-6))),
            max(1, self.safety.ramp_max_steps),
        )
        if steps <= 1:
            return self.apply_action(target, pace=False)

        current = start
        for action in np.linspace(start, target, steps):
            current = self.apply_action(action, pace=False).astype(np.float64)
        return current.astype(np.float32)
