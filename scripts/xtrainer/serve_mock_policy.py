#!/usr/bin/env python
"""Serve a lightweight hold-current policy over the X-trainer WebSocket transport."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deploy.xtrainer.real.constants import XTRAINER_LEFT_RESET_POSE
from deploy.xtrainer.websocket_policy_server import XTrainerWebSocketPolicyServer

ACTION_DIM = 7
CAMERA_NAMES = ("top", "left_wrist")
TACTILE_POINTS = 63


class HoldCurrentMockPolicy:
    """Repeat the observed state as an action chunk without loading a model.

    With ``tactile_window`` > 0 it advertises and checks the GelSight window like a touch checkpoint.
    """

    def __init__(self, *, chunk_size: int = 32, tactile_window: int = 0, stop_after: int | None = None,
                 train_task: str | None = None) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if tactile_window < 0:
            raise ValueError("tactile_window must be non-negative")
        if stop_after is not None and stop_after < 0:
            raise ValueError("stop_after must be non-negative")
        self.chunk_size = chunk_size
        self.tactile_window = tactile_window
        # Stop-head simulation: stop_prob 0.0 for the first `stop_after` requests after reset, then 1.0.
        self.stop_after = stop_after
        self.train_task = train_task
        self.requests = 0
        self.last_tactile: np.ndarray | None = None

    def metadata(self) -> dict[str, Any]:
        tactile = ({"key": "gelsight", "window": self.tactile_window, "points": TACTILE_POINTS,
                    "channels": ["dx_mm", "dy_mm", "Z"]} if self.tactile_window else None)
        metadata = {
            "model_type": "pi05",
            "schema_version": 1,
            "action_dim": ACTION_DIM,
            "state_dim": ACTION_DIM,
            "chunk_size": self.chunk_size,
            "cameras": list(CAMERA_NAMES),
            "tactile": tactile,
            "mock_policy": True,
            "stop_head": self.stop_after is not None,
            "stop_token_ids": [6551, 7282] if self.stop_after is not None else None,
            "train_tasks": [self.train_task] if self.train_task else None,
        }
        if self.tactile_window:
            # run_real takes the GelSight reference at the reset pose (gripper open), so a touch mock
            # advertises it like the real server; the plain mock still leaves the arm where it is.
            metadata["reset_pose"] = list(XTRAINER_LEFT_RESET_POSE)
        return metadata

    def reset(self) -> None:
        self.requests = 0

    def infer(self, payload: dict[str, Any]) -> dict[str, np.ndarray]:
        state = np.asarray(payload.get("state"), dtype=np.float32)
        if state.shape != (ACTION_DIM,):
            raise ValueError(f"'state' must have shape ({ACTION_DIM},), got {state.shape}")
        if not np.all(np.isfinite(state)):
            raise ValueError("'state' contains non-finite values")

        images = payload.get("images")
        if not isinstance(images, dict):
            raise ValueError("payload is missing 'images' map")
        for name in CAMERA_NAMES:
            image = np.asarray(images.get(name))
            if image.dtype != np.uint8:
                raise ValueError(f"image '{name}' must be uint8, got {image.dtype}")
            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"image '{name}' must have shape (H, W, 3), got {image.shape}")

        if set(images) != set(CAMERA_NAMES):
            raise ValueError(f"images must be exactly {list(CAMERA_NAMES)}, got {sorted(images)}")

        task = payload.get("task")
        if not isinstance(task, str) or not task:
            raise ValueError("payload is missing a non-empty string 'task'")

        tactile = payload.get("tactile")
        if self.tactile_window:
            values = np.asarray((tactile or {}).get("gelsight"))
            if values.dtype != np.float32 or values.shape != (self.tactile_window, TACTILE_POINTS, 3):
                raise ValueError(f"tactile.gelsight must be float32 [{self.tactile_window}, {TACTILE_POINTS}, 3], "
                                 f"got {values.dtype} {list(values.shape)}")
            if not np.all(np.isfinite(values)):
                raise ValueError("tactile.gelsight contains non-finite values")
            self.last_tactile = values
        elif tactile is not None:
            raise ValueError("this mock policy has no touch; do not send tactile")

        actions = np.repeat(state[None, :], self.chunk_size, axis=0)
        result = {"action": actions}
        if self.stop_after is not None:
            result["stop_prob"] = 1.0 if self.requests >= self.stop_after else 0.0
        self.requests += 1
        return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve a hold-current policy for X-trainer tests")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--tactile-window", type=int, default=0,
                        help="Advertise and check a GelSight window of this many frames (0: no touch). "
                             "Also advertises the left reset pose: run_real moves the arm there first")
    parser.add_argument("--stop-after", type=int, default=None,
                        help="Simulate a stop-head checkpoint: stop_prob 0 for this many requests, then 1")
    parser.add_argument("--train-task", default=None, help="Training task published in metadata (stop-head check)")
    parser.add_argument("--max-payload-mb", type=int, default=64)
    return parser.parse_args(argv)


async def _serve(args: argparse.Namespace) -> None:
    if args.port < 0 or args.port > 65535:
        raise ValueError("port must be in [0, 65535]")
    if args.max_payload_mb <= 0:
        raise ValueError("max_payload_mb must be positive")

    policy = HoldCurrentMockPolicy(chunk_size=args.chunk_size, tactile_window=args.tactile_window,
                                   stop_after=args.stop_after, train_task=args.train_task)
    server = XTrainerWebSocketPolicyServer(
        policy,
        host=args.host,
        port=args.port,
        max_payload_bytes=args.max_payload_mb * 1024 * 1024,
    )
    await server.start()
    logging.info("Serving hold-current mock policy on %s:%d", args.host, server.port)
    try:
        await asyncio.Event().wait()
    finally:
        await server.stop()


def main() -> None:
    try:
        asyncio.run(_serve(parse_args()))
    except KeyboardInterrupt:
        logging.info("Interrupted by user")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
