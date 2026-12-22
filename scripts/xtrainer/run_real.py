#!/usr/bin/env python
"""Run a Pi05 policy on the X-trainer left arm (two cameras, optional GelSight Mini).

The server metadata decides whether GelSight is used: a checkpoint trained with touch advertises
its window and this client then opens the Mini, takes the reference frame after the startup reset
pose (gripper open, nothing touching the gel), and sends the [window, 63, 3] tactile window with
every request (doc/archive/tactile_integration.md, task 6).

A server whose checkpoint has the stop head (metadata ``stop_head``, doc/pi05_stop_head.md) returns
``stop_prob`` with each chunk; it is logged, and with ``--stop-threshold`` the run ends once it stays at
or above the threshold for ``--stop-hold-s`` seconds: the gripper opens smoothly and the arm holds.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deploy.xtrainer.msgpack_numpy import PROTOCOL_VERSION, SCHEMA_VERSION
from deploy.xtrainer.real import XTrainerRealEnvironment, XTrainerSafetyConfig
from deploy.xtrainer.real.environment import (
    LEFT_WRIST_IMAGE_KEY,
    STATE_KEY,
    TACTILE_KEY,
    TASK_KEY,
    TOP_IMAGE_KEY,
)
from deploy.xtrainer.real.hardware.dobot_xtrainer import DEFAULT_CONTROL_HZ, XTrainerDobotArm
from deploy.xtrainer.real.hardware.feetech import (
    XTrainerFeetechGripper,
    XTrainerFeetechGripperConfig,
)
from deploy.xtrainer.real.hardware.realsense_camera import (
    LEFT_WRIST_CAMERA_SERIAL,
    TOP_CAMERA_SERIAL,
    XTrainerRealSenseCamera,
    XTrainerRealSenseCameraConfig,
)
from deploy.xtrainer.real.hardware.tactile import (
    DEFAULT_CONTRACT,
    GelSightCamera,
    GelSightCameraConfig,
    GelSightTactileSensor,
    TactileWindow,
)
from deploy.xtrainer.run_recorder import RunRecorder
from deploy.xtrainer.start_pose import (
    DEFAULT_MOVE_SPEED,
    DEFAULT_START_POSE,
    MAX_MOVE_SPEED,
    OperatorKeys,
    OperatorStop,
    StartPose,
    go_to_start,
)
from deploy.xtrainer.websocket_client_policy import XTrainerWebSocketPolicyClient

ACTION_DIM = 7
GRIPPER_ACTION_INDICES = (6,)
CAMERA_NAMES = ("top", "left_wrist")
TACTILE_POINTS = 63
BIN_GRIPPER_THRESHOLD = 0.5
# Normalized gripper movement per control step while --bin-gripper is active.
# At the default 30 Hz this takes about two thirds of a second to travel the full [1, 0] range.
BIN_GRIPPER_CLOSE_STEP = 0.05
DEFAULT_CONTROL_LOG_DIR = REPO_ROOT / "outputs" / "xtrainer" / "control_logs"
DEFAULT_RUNS_DIR = REPO_ROOT / "outputs" / "xtrainer" / "runs"
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class InferenceResult:
    actions: np.ndarray
    observation_timestep: int


class ControlActionLog:
    """Optional JSONL trace of the client-side policy/control boundary.

    The server action log contains raw action chunks and the visual inputs
    sent to the model. This trace makes it possible to compare those chunks
    with the state sent by the client, the action selected from the queue,
    and the action ultimately accepted by the real-environment safety layer.
    Images are intentionally omitted here so this client-side trace remains
    small and easy to share.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", encoding="utf-8", buffering=1)
        self._sequence = 0
        self._closed = False

    def write(self, event: str, **fields: Any) -> None:
        """Append one trace record without risking the live control loop."""

        if self._closed:
            return
        record = {
            "event": event,
            "sequence": self._sequence,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **fields,
        }
        self._sequence += 1
        try:
            self._file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        except (OSError, TypeError, ValueError):
            # A full disk or malformed diagnostic record must not stop a
            # moving robot. Disable only the optional trace and retain the
            # exception in the normal application log.
            _LOGGER.exception("Disabling client control log after a write failure: %s", self.path)
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._file.close()
        except OSError:
            _LOGGER.exception("Could not close client control log: %s", self.path)


def _default_control_log_path() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return DEFAULT_CONTROL_LOG_DIR / f"control_{timestamp}.jsonl"


def build_recorder(run_dir: Path, environment: Any, hz: float) -> RunRecorder:
    """The policy's camera views, plus the GelSight image when the environment has the sensor."""
    top, wrist = environment.cameras["top"], environment.cameras["left_wrist"]
    sources = {"left_wrist": wrist.read_rgb, "top": lambda: _rotate_180(_crop_top_image(top.read_rgb()))}
    if getattr(environment, "tactile", None) is not None:
        sources["gelsight"] = environment.tactile.camera.read_rgb
    return RunRecorder(run_dir, sources, hz=hz)


def render_demo(run_dir: Path) -> None:
    """Render demo.mp4 in its own process, after the robot is released; a failure only costs the video."""
    if not (run_dir / "frames.jsonl").exists():
        return  # stopped before inference: nothing was recorded
    command = [sys.executable, str(REPO_ROOT / "tools" / "render_run_demo.py"), str(run_dir)]
    _LOGGER.info("Rendering the demo video; to repeat it: %s", " ".join(command))
    try:
        subprocess.run(command, check=True)
    except KeyboardInterrupt:
        _LOGGER.warning("Rendering interrupted; the recording is kept in %s", run_dir)
    except Exception:
        _LOGGER.exception("Rendering failed; the recording is kept in %s", run_dir)


def _extract_action_chunk(response: dict[str, Any], action_horizon: int) -> np.ndarray:
    if "action" not in response:
        raise KeyError(f"Missing 'action' in policy response: {tuple(response.keys())}")
    actions = np.asarray(response["action"], dtype=np.float64)
    if actions.ndim == 1:
        actions = actions[None, :]
    if actions.ndim != 2 or actions.shape[1] != ACTION_DIM:
        raise ValueError(f"Expected action shape (H, {ACTION_DIM}), got {actions.shape}")
    if actions.shape[0] == 0:
        raise ValueError("Policy returned an empty action chunk")
    if not np.all(np.isfinite(actions)):
        raise ValueError("Policy returned non-finite actions")
    return actions[:action_horizon].copy()


def _rate_limit_action(
    action: np.ndarray,
    last_action: np.ndarray | None,
    max_delta_per_step: float | np.ndarray,
) -> np.ndarray:
    """Limit the change from the last target; one value or one per dimension, <= 0 disables it."""
    target = np.asarray(action, dtype=np.float64)
    if target.shape != (ACTION_DIM,):
        raise ValueError(f"Expected action shape ({ACTION_DIM},), got {target.shape}")
    limit = np.asarray(max_delta_per_step, dtype=np.float64)
    if last_action is None or np.all(limit <= 0):
        return target.copy()
    limit = np.where(limit <= 0, np.inf, limit)
    previous = np.asarray(last_action, dtype=np.float64)
    if previous.shape != (ACTION_DIM,):
        raise ValueError(f"Expected last action shape ({ACTION_DIM},), got {previous.shape}")
    return previous + np.clip(target - previous, -limit, limit)


def _crop_top_image(image: np.ndarray) -> np.ndarray:
    """Match the top-camera crop used while collecting the X-trainer dataset."""
    height, width, _ = image.shape
    top_px = int(0.2 * height)
    bottom_px = int(0.2 * height)
    left_px = int(0.2 * width)
    right_px = int(0.2 * width)

    top_px = max(0, min(top_px, height - 1))
    bottom_px = max(0, min(bottom_px, height - 1 - top_px))
    left_px = max(0, min(left_px, width - 1))
    right_px = max(0, min(right_px, width - 1 - left_px))

    cropped = image[top_px : height - bottom_px, left_px : width - right_px]
    return cv2.resize(cropped, (width, height))


def _flip_vertical(image: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(image[::-1])


def _flip_horizontal(image: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(image[:, ::-1])


def _rotate_180(image: np.ndarray) -> np.ndarray:
    return _flip_horizontal(_flip_vertical(image))


def policy_images(observation: dict[str, Any]) -> dict[str, np.ndarray]:
    """Camera images as the policy (and the training dataset) sees them.

    The single-arm collector (X-Trainer-Data-tui, Cup_top_1216) rotates the top camera by 180 degrees
    and crops 20% from every side; the left wrist is saved as read.
    """
    return {
        "top": _rotate_180(_crop_top_image(observation[TOP_IMAGE_KEY])),
        "left_wrist": observation[LEFT_WRIST_IMAGE_KEY],
    }


def _policy_payload(observation: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "state": observation[STATE_KEY],
        "images": policy_images(observation),
        "task": observation[TASK_KEY],
    }
    if TACTILE_KEY in observation:
        payload["tactile"] = {"gelsight": np.asarray(observation[TACTILE_KEY], dtype=np.float32)}
    return payload


async def _request_action_chunk(
    policy: Any,
    observation: dict[str, Any],
    *,
    action_horizon: int,
    observation_timestep: int,
    request_timeout_s: float,
    control_log: ControlActionLog | None = None,
) -> InferenceResult:
    payload = _policy_payload(observation)
    if control_log is not None:
        control_log.write(
            "inference_request",
            observation_timestep=observation_timestep,
            state=np.asarray(payload["state"], dtype=np.float64).tolist(),
            task=str(payload["task"]),
        )
    response = await asyncio.wait_for(policy.infer(payload), timeout=request_timeout_s)
    selected_actions = _extract_action_chunk(response, action_horizon)
    raw_actions = np.asarray(response["action"])
    returned_count = 1 if raw_actions.ndim == 1 else raw_actions.shape[0]
    if control_log is not None:
        control_log.write(
            "inference_response",
            observation_timestep=observation_timestep,
            returned_action_count=int(returned_count),
            retained_actions=selected_actions.tolist(),
        )
    _LOGGER.info(
        "Policy inference for observation step %d returned %d actions; client retained %d (action horizon=%d)",
        observation_timestep,
        returned_count,
        len(selected_actions),
        action_horizon,
    )
    return InferenceResult(
        actions=selected_actions,
        observation_timestep=observation_timestep,
    )


async def run_control_loop(
    policy: Any,
    environment: Any,
    *,
    action_horizon: int,
    control_hz: float,
    max_steps: int,
    request_timeout_s: float,
    max_delta_per_step: float,
    bin_gripper: bool = False,
    ema_enabled: bool = True,
    joint_ema_alpha: float = 0.25,
    gripper_ema_alpha: float = 0.5,
    gripper_ema_jump_threshold: float = 0.4,
    stop_threshold: float | None = None,
    stop_hold_s: float = 0.0,
    rtc_request_every: int | None = None,
    max_joint_step: float = 0.0,
    operator_stop: Any = None,
    control_log: ControlActionLog | None = None,
    monotonic_fn: Any = time.monotonic,
    sleep_fn: Any = asyncio.sleep,
) -> dict[str, Any]:
    """Execute policy chunks with EMA, optional server-advertised guided RTC and the stop head."""
    from deploy.xtrainer.rtc_runner import execute_chunks
    max_delta = np.full(ACTION_DIM, float(max_delta_per_step))
    if max_joint_step > 0:
        max_delta[:6] = min(max_joint_step, max_delta_per_step) if max_delta_per_step > 0 else max_joint_step
    return await execute_chunks(policy, environment, payload_fn=_policy_payload,
                         extract_fn=_extract_action_chunk, rate_limit_fn=_rate_limit_action,
                         gripper_fn=_apply_binary_gripper_close if bin_gripper else None,
                         state_key=STATE_KEY, action_horizon=action_horizon,
                         control_hz=control_hz, max_steps=max_steps,
                         timeout=request_timeout_s, max_delta=max_delta,
                         log=control_log, clock=monotonic_fn, sleep=sleep_fn,
                         ema_enabled=ema_enabled, joint_ema_alpha=joint_ema_alpha,
                         gripper_ema_alpha=gripper_ema_alpha,
                         gripper_ema_jump_threshold=gripper_ema_jump_threshold,
                         stop_threshold=stop_threshold, stop_hold_s=stop_hold_s,
                         rtc_request_every=rtc_request_every, operator_stop=operator_stop)


def _apply_binary_gripper_close(action: np.ndarray, previous_action: np.ndarray) -> np.ndarray:
    """Turn policy gripper values below 0.5 into a smooth close-to-zero command."""

    transformed = np.asarray(action, dtype=np.float64).copy()
    for index in GRIPPER_ACTION_INDICES:
        if transformed[index] < BIN_GRIPPER_THRESHOLD:
            transformed[index] = max(0.0, previous_action[index] - BIN_GRIPPER_CLOSE_STEP)
    return transformed


def _validate_server_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    expected_transport = {
        "protocol": "xtrainer.websocket.msgpack",
        "protocol_version": PROTOCOL_VERSION,
        "schema_version": SCHEMA_VERSION,
    }
    for key, value in expected_transport.items():
        if metadata.get(key) != value:
            raise RuntimeError(
                f"Unexpected transport metadata {key}: {metadata.get(key)!r}, expected {value!r}"
            )

    policy_metadata = metadata.get("policy")
    if not isinstance(policy_metadata, dict):
        raise RuntimeError("Server metadata is missing the policy contract")
    expected = {
        "model_type": "pi05",
        "schema_version": 1,
        "action_dim": ACTION_DIM,
        "state_dim": ACTION_DIM,
        "cameras": list(CAMERA_NAMES),
    }
    for key, value in expected.items():
        if policy_metadata.get(key) != value:
            raise RuntimeError(
                f"Unexpected policy metadata {key}: {policy_metadata.get(key)!r}, expected {value!r}"
            )
    tactile_window(policy_metadata)  # validates the tactile contract
    return policy_metadata


def check_stop_head(policy_metadata: dict[str, Any], args: argparse.Namespace) -> None:
    """Stop-head flags need a stop-head server, and its stop_prob is only valid for the training task."""
    stop_head = bool(policy_metadata.get("stop_head"))
    if not stop_head:
        if args.stop_threshold is not None:
            raise RuntimeError("--stop-threshold given, but the server's checkpoint has no stop head")
        return
    tasks = policy_metadata.get("train_tasks")
    if tasks:
        if args.task not in tasks:
            message = (f"--task {args.task!r} is not a training task of this checkpoint {tasks!r}; the stop head "
                       "reads the prompt, so the text must match exactly")
            if args.stop_threshold is not None:
                raise RuntimeError(message)
            _LOGGER.warning(message)
    else:
        _LOGGER.warning("The server does not publish its training tasks (serve_policy.py --train-task); make sure "
                        "--task %r matches the training task exactly", args.task)
    if args.stop_threshold is None:
        _LOGGER.warning("Stop-head server: stop_prob is logged only; pass --stop-threshold to stop on it")


def tactile_window(policy_metadata: dict[str, Any]) -> int:
    """GelSight window the server expects (0: a checkpoint without touch)."""
    tactile = policy_metadata.get("tactile")
    if tactile is None:
        return 0
    if (not isinstance(tactile, dict) or tactile.get("key") != "gelsight" or tactile.get("points") != TACTILE_POINTS
            or type(tactile.get("window")) is not int or tactile["window"] < 1
            or tactile.get("channels") != ["dx_mm", "dy_mm", "Z"]):
        raise RuntimeError(f"Unexpected tactile metadata: {tactile!r}")
    return tactile["window"]


def _metadata_reset_pose(policy_metadata: dict[str, Any]) -> np.ndarray | None:
    if "reset_pose" not in policy_metadata:
        return None
    reset_pose = np.asarray(policy_metadata["reset_pose"], dtype=np.float64)
    if reset_pose.shape != (ACTION_DIM,):
        raise RuntimeError(f"Expected reset_pose shape ({ACTION_DIM},), got {reset_pose.shape}")
    if not np.all(np.isfinite(reset_pose)):
        raise RuntimeError("reset_pose contains non-finite values")
    return reset_pose


def build_cameras(args: argparse.Namespace) -> dict[str, XTrainerRealSenseCamera]:
    """The two RealSense cameras of the left-arm version (top, left wrist)."""
    serials = {"top": args.camera_top_serial, "left_wrist": args.camera_left_wrist_serial}
    return {
        name: XTrainerRealSenseCamera(XTrainerRealSenseCameraConfig(
            name=name, serial=serial, observation_key=f"observation.images.{name}", width=args.camera_width,
            height=args.camera_height, fps=args.camera_fps, warmup_frames=args.camera_warmup_frames))
        for name, serial in serials.items()
    }


def build_tactile(args: argparse.Namespace, window: int) -> GelSightTactileSensor:
    camera = GelSightCamera(GelSightCameraConfig(device=args.gelsight_device, jpeg_quality=args.gelsight_jpeg_quality))
    return GelSightTactileSensor(camera, TactileWindow.from_contract(window, args.tactile_contract))


def build_environment(args: argparse.Namespace, tactile_window_frames: int = 0) -> XTrainerRealEnvironment:
    tactile = build_tactile(args, tactile_window_frames) if tactile_window_frames else None
    return XTrainerRealEnvironment(
        left_arm=XTrainerDobotArm.from_parts(ip=args.left_robot_ip, control_hz=args.control_hz),
        left_gripper=XTrainerFeetechGripper(
            XTrainerFeetechGripperConfig(port=args.left_gripper_port, motor_id=args.left_gripper_id)
        ),
        cameras=build_cameras(args),
        tactile=tactile,
        task=args.task,
        safety=XTrainerSafetyConfig(
            max_joint_delta_rad=args.max_joint_delta,
            max_gripper_delta=args.max_gripper_delta,
            ramp_step_rad=args.ramp_step,
            ramp_max_steps=args.ramp_max_steps,
            gripper_update_threshold=args.gripper_update_threshold,
        ),
        control_hz=args.control_hz,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def build_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    parser = parser or argparse.ArgumentParser(description="Run Pi05 on the X-trainer left arm")
    parser.add_argument("--host", required=True, help="Pi05 policy server address")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--task", default="pick up the object")
    parser.add_argument("--action-horizon", type=int, default=32)
    parser.add_argument("--control-hz", type=float, default=DEFAULT_CONTROL_HZ)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument(
        "--left-robot-ip", "--left-arm-ip", dest="left_robot_ip", default="192.168.5.1"
    )
    parser.add_argument("--left-gripper-port", default="/dev/ttyUSB1")
    parser.add_argument("--left-gripper-id", type=int, default=21)
    parser.add_argument(
        "--camera-top-serial", "--top-camera-serial", dest="camera_top_serial", default=TOP_CAMERA_SERIAL
    )
    parser.add_argument(
        "--camera-left-wrist-serial",
        "--left-wrist-camera-serial",
        dest="camera_left_wrist_serial",
        default=LEFT_WRIST_CAMERA_SERIAL,
    )
    parser.add_argument("--gelsight-device", default=None,
                        help="GelSight Mini: /dev/videoN, an OpenCV index or a V4L2 name fragment (the serial); "
                             "default: the only connected Mini. Used only when the server expects touch")
    parser.add_argument("--gelsight-jpeg-quality", type=int, default=95,
                        help="JPEG round trip applied to each GelSight frame, as the collector saved them "
                             "(training data); 0 skips it")
    parser.add_argument("--tactile-contract", type=Path, default=DEFAULT_CONTRACT,
                        help="GelSight contract (zero point and units) the training data used")
    parser.add_argument("--camera-fps", type=int, default=90,
                        help="RealSense color stream rate; the collector (Cup_top_1216) recorded 640x480 at 90 fps")
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--camera-warmup-frames", type=int, default=10)
    parser.add_argument(
        "--image-jpeg-quality",
        type=int,
        default=85,
        help="JPEG quality for camera transport; set to 0 to send raw RGB arrays",
    )
    parser.add_argument(
        "--max-joint-delta",
        type=float,
        default=float("inf"),
        help="Optional environment joint delta limit in radians; default disables it",
    )
    parser.add_argument(
        "--max-gripper-delta",
        type=float,
        default=float("inf"),
        help="Optional environment gripper delta limit; default disables it",
    )
    parser.add_argument(
        "--ramp-step",
        type=float,
        default=0.01,
        help="Joint delta used only while moving to reset pose",
    )
    parser.add_argument(
        "--ramp-max-steps",
        type=int,
        default=100,
        help="Maximum reset interpolation steps",
    )
    parser.add_argument(
        "--gripper-update-threshold",
        type=float,
        default=0.0,
        help="Minimum gripper target change to transmit; default sends every change",
    )
    parser.add_argument("--request-timeout", type=float, default=10.0)
    parser.add_argument(
        "--max-delta-per-step",
        type=float,
        default=0.0,
        help="Optional final client-side action delta limit; <=0 disables it",
    )
    parser.add_argument("--max-joint-step", type=float, default=0.0,
                        help="Joint target change allowed per control step, in rad, measured from the last target; the "
                             "gripper is not limited. <=0 disables it. The training actions stay below 0.112 for "
                             "99.9%% of the steps")
    parser.add_argument("--start-pose", type=Path, default=DEFAULT_START_POSE,
                        help="Recorded preset: after the reset pose, Enter moves there slowly, locks J1-J5 and a "
                             "second Enter starts inference; Space or q stops at any time")
    parser.add_argument("--no-start-pose", dest="start_pose", action="store_const", const=None,
                        help="Start from the reset pose with no preset, no joint lock and no operator keys")
    parser.add_argument("--start-j6-deg", type=float, default=None,
                        help="J6 at the start of inference (default: start_j6_deg of the start pose file)")
    parser.add_argument("--move-speed", type=float, default=DEFAULT_MOVE_SPEED,
                        help=f"Speed of the moves to the reset pose and the preset, rad/s (at most {MAX_MOVE_SPEED})")
    parser.add_argument(
        "--bin-gripper",
        action="store_true",
        help=(
            "For either gripper, treat a policy value below 0.5 as close and ramp it "
            f"toward 0 by {BIN_GRIPPER_CLOSE_STEP:g} per control step"
        ),
    )
    parser.add_argument(
        "--log-control",
        action="store_true",
        help=(
            "Write an optional JSONL client trace (state, selected actions, and safety-applied "
            "actions); disabled by default"
        ),
    )
    parser.add_argument(
        "--control-log-path",
        type=Path,
        default=None,
        help="Path for --log-control (default: outputs/xtrainer/control_logs/control_<UTC>.jsonl)",
    )
    parser.add_argument("--record-video", type=Path, nargs="?", default=None, metavar="RUN_DIR",
                        const=DEFAULT_RUNS_DIR / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                        help="Record the camera views and the control log during inference and render demo.mp4 "
                             "after the arm is released (default folder: outputs/xtrainer/runs/<UTC>)")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Explicitly allow enabling and moving the real robot",
    )
    parser.add_argument("--stop-threshold", type=float, default=None,
                        help="Stop head: end the run when stop_prob stays >= this value for --stop-hold-s "
                             "(needs a stop-head server; default: log stop_prob only)")
    parser.add_argument("--stop-hold-s", type=float, default=0.0,
                        help="Seconds stop_prob must stay above --stop-threshold, by observation time "
                             "(0: the first prediction above it stops)")
    parser.add_argument("--rtc-request-every", type=int, default=None,
                        help="Guided RTC: also request the next chunk after K executed actions of the current "
                             "one (default: only when few actions remain). Shortens the stop-head reaction time; "
                             "in sequential mode use a short --action-horizon instead")
    parser.add_argument("--no-ema", action="store_true", help="Disable joint and gripper EMA filtering")
    parser.add_argument("--joint-ema-alpha", type=float, default=0.25,
                        help="Joint EMA weight in (0, 1]; smaller values smooth more and add lag")
    parser.add_argument("--gripper-ema-alpha", type=float, default=0.5,
                        help="Gripper EMA weight in (0, 1]; --bin-gripper takes precedence")
    parser.add_argument("--gripper-ema-jump-threshold", type=float, default=0.4,
                        help="Gripper change above which EMA is bypassed, in normalized opening units")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    from deploy.xtrainer.rtc_runner import validate_ema_config, validate_stop_config

    validate_ema_config(args.joint_ema_alpha, args.gripper_ema_alpha, args.gripper_ema_jump_threshold)
    validate_stop_config(args.stop_threshold, args.stop_hold_s, args.rtc_request_every)
    if args.record_video is not None:
        if args.control_log_path is not None:
            raise ValueError("--record-video writes control.jsonl in its own folder; drop --control-log-path")
        if args.record_video.exists():
            raise ValueError(f"--record-video folder already exists: {args.record_video}")
    if not 0 < args.move_speed <= MAX_MOVE_SPEED:
        raise ValueError(f"move_speed must be within (0, {MAX_MOVE_SPEED}]")
    positive_values = {
        "port": args.port,
        "action_horizon": args.action_horizon,
        "control_hz": args.control_hz,
        "max_steps": args.max_steps,
        "camera_fps": args.camera_fps,
        "camera_width": args.camera_width,
        "camera_height": args.camera_height,
        "request_timeout": args.request_timeout,
    }
    invalid = [name for name, value in positive_values.items() if value <= 0]
    if invalid:
        raise ValueError(f"Expected positive values for: {', '.join(invalid)}")
    if args.image_jpeg_quality > 100:
        raise ValueError("image_jpeg_quality must be in [0, 100]")
    if not 0 <= args.gelsight_jpeg_quality <= 100:
        raise ValueError("gelsight_jpeg_quality must be in [0, 100]")
    non_negative_values = {
        "camera_warmup_frames": args.camera_warmup_frames,
        "image_jpeg_quality": args.image_jpeg_quality,
        "max_joint_delta": args.max_joint_delta,
        "max_gripper_delta": args.max_gripper_delta,
        "ramp_step": args.ramp_step,
        "ramp_max_steps": args.ramp_max_steps,
        "gripper_update_threshold": args.gripper_update_threshold,
        "max_delta_per_step": args.max_delta_per_step,
        "max_joint_step": args.max_joint_step,
    }
    invalid = [name for name, value in non_negative_values.items() if value < 0]
    if invalid:
        raise ValueError(f"Expected non-negative values for: {', '.join(invalid)}")


async def run(
    args: argparse.Namespace,
    *,
    policy: Any | None = None,
    environment: Any | None = None,
    keys: Any | None = None,
) -> None:
    _validate_args(args)
    if not args.execute:
        raise RuntimeError("Real-robot motion is disabled; pass --execute only after completing safety checks")

    start_pose = StartPose.load(args.start_pose, args.start_j6_deg) if args.start_pose is not None else None
    policy = policy or XTrainerWebSocketPolicyClient(
        f"http://{args.host}:{args.port}", image_jpeg_quality=args.image_jpeg_quality
    )
    active_environment = environment
    control_log = recorder = None
    if args.log_control or args.record_video is not None:
        control_log = ControlActionLog(args.record_video / "control.jsonl" if args.record_video is not None
                                       else args.control_log_path or _default_control_log_path())
        _LOGGER.info("Writing client control trace to %s", control_log.path)
    try:
        metadata = await policy.connect()
        policy_metadata = _validate_server_metadata(metadata)
        reset_pose = _metadata_reset_pose(policy_metadata)
        window = tactile_window(policy_metadata)
        check_stop_head(policy_metadata, args)
        active_environment = active_environment or build_environment(args, window)
        if window and getattr(active_environment, "tactile", None) is None:
            raise RuntimeError("The policy expects GelSight input but the environment has no GelSight sensor")
        if window and (reset_pose is None or reset_pose[6] < 0.9):
            raise RuntimeError("A touch policy needs a reset_pose with the gripper open (>= 0.9): the GelSight "
                               "reference is taken there, with nothing touching the gel")

        if start_pose is not None:
            if reset_pose is None or reset_pose[6] < 0.9:
                raise RuntimeError("--start-pose needs a server reset_pose with the gripper open (>= 0.9)")
            keys = keys or OperatorKeys()
            keys.start()
        active_environment.reset()
        active_environment.enable_arms()
        if start_pose is not None:
            await go_to_start(active_environment, reset_pose, start_pose, keys, speed=args.move_speed,
                              control_hz=args.control_hz)
        elif reset_pose is not None:
            _LOGGER.info("Moving to startup reset pose: %s", reset_pose.tolist())
            active_environment.smooth_reset(reset_pose)
            _LOGGER.info("Startup reset complete; starting policy inference")
        if window:
            # Episode reference, as frame 0 of every training episode: gripper open, no contact.
            if start_pose is None:  # go_to_start already waited at the preset
                active_environment.wait_gripper_settled(float(reset_pose[6]))
            active_environment.start_tactile_episode()
            _LOGGER.info("GelSight reference taken; sending a %d-frame tactile window", window)
        await policy.reset()
        if args.record_video is not None:
            recorder = build_recorder(args.record_video, active_environment, args.control_hz)
            recorder.start(reference=active_environment.tactile.window.reference.frame if window else None,
                           task=args.task, stop_threshold=args.stop_threshold)

        result = await run_control_loop(
            policy,
            active_environment,
            action_horizon=args.action_horizon,
            control_hz=args.control_hz,
            max_steps=args.max_steps,
            request_timeout_s=args.request_timeout,
            max_delta_per_step=args.max_delta_per_step,
            bin_gripper=args.bin_gripper,
            ema_enabled=not args.no_ema,
            joint_ema_alpha=args.joint_ema_alpha,
            gripper_ema_alpha=args.gripper_ema_alpha,
            gripper_ema_jump_threshold=args.gripper_ema_jump_threshold,
            stop_threshold=args.stop_threshold,
            stop_hold_s=args.stop_hold_s,
            rtc_request_every=args.rtc_request_every,
            max_joint_step=args.max_joint_step,
            operator_stop=keys.stop_requested if start_pose is not None else None,
            control_log=control_log,
        )
        _LOGGER.info("Run finished: %s", result)
        if control_log is not None:
            result = result or {}
            reason = ("operator_stop" if result.get("operator_stopped") else "stop_head" if result.get("stopped")
                      else "max_steps")
            control_log.write("run_end", reason=reason, **result)
    except OperatorStop as error:
        _LOGGER.warning("%s; the run did not start", error)
        if control_log is not None:
            control_log.write("run_end", reason="operator_stop_before_inference")
    except BaseException as error:
        if control_log is not None:  # Ctrl+C arrives here as a cancellation
            interrupted = isinstance(error, (asyncio.CancelledError, KeyboardInterrupt))
            control_log.write("run_end", reason="interrupted" if interrupted else "error",
                              error=f"{type(error).__name__}: {error}")
        raise
    finally:
        try:
            try:
                if recorder is not None:
                    recorder.stop()  # before the cameras close; waits half a second at most
            finally:
                if active_environment is not None:
                    active_environment.close()
        finally:
            if start_pose is not None and keys is not None:
                keys.close()
        await policy.close()
        if control_log is not None:
            control_log.close()


def main() -> None:
    args = parse_args()
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        _LOGGER.info("Interrupted by user")
    finally:
        if args.record_video is not None:
            render_demo(args.record_video)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
