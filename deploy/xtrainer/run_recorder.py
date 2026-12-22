"""Record the camera views of a real run, for tools/render_run_demo.py.

A background thread samples the newest frame of every source at a fixed rate and writes JPEGs; the
control loop never waits for it, and any failure ends only the recording. The run folder holds::

    run.json         task, rate, stop threshold (:meth:`RunRecorder.start`)
    frames.jsonl     {"frame": i, "t": time.monotonic(), "sources": [...]} per sample
    frames/<source>/<i>.jpg
    reference.png    GelSight reference frame (touch policies only)
    control.jsonl    the client control log, on the same clock
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

JPEG_QUALITY = 95
_LOGGER = logging.getLogger(__name__)


class RunRecorder:
    def __init__(self, run_dir: Path, sources: dict[str, Callable[[], np.ndarray]], *, hz: float,
                 clock: Any = time.monotonic) -> None:
        """``sources`` maps a view name to a non-blocking function returning its newest RGB frame."""
        self.run_dir, self.sources, self.hz, self.clock = Path(run_dir), dict(sources), float(hz), clock
        self.frames = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._failed: set[str] = set()

    def start(self, *, reference: np.ndarray | None = None, **metadata: Any) -> None:
        """Start recording; a failure is logged and leaves the run without a video."""
        try:
            for name in self.sources:
                (self.run_dir / "frames" / name).mkdir(parents=True, exist_ok=True)
            if reference is not None:
                self._write(self.run_dir / "reference.png", reference, ".png", [])
            info = {"hz": self.hz, "sources": list(self.sources), "started_unix": time.time(), **metadata}
            (self.run_dir / "run.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
            self._thread = threading.Thread(target=self._run, name="run-recorder", daemon=True)
            self._thread.start()
            _LOGGER.info("Recording %s to %s", ", ".join(self.sources), self.run_dir)
        except Exception:
            _LOGGER.exception("Could not start recording; the run continues without a video")

    def stop(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=0.5)
            _LOGGER.info("Recorded %d frames to %s", self.frames, self.run_dir)

    @staticmethod
    def _write(path: Path, rgb: np.ndarray, extension: str, options: list[int]) -> None:
        ok, data = cv2.imencode(extension, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), options)
        if not ok:
            raise RuntimeError(f"Cannot encode {path}")
        path.write_bytes(data.tobytes())

    def _run(self) -> None:
        period = 1 / self.hz
        try:
            with (self.run_dir / "frames.jsonl").open("w", encoding="utf-8", buffering=1) as index:
                deadline = self.clock()
                while not self._stop.is_set():
                    now, written = self.clock(), []
                    for name, read in self.sources.items():
                        try:
                            frame = read()
                        except Exception as error:  # the control loop reports a dead camera itself
                            if name not in self._failed:
                                self._failed.add(name)
                                _LOGGER.warning("Recording skips frames of %s: %s", name, error)
                            continue
                        self._write(self.run_dir / "frames" / name / f"{self.frames:06d}.jpg", frame, ".jpg",
                                    [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                        written.append(name)
                    index.write(json.dumps({"frame": self.frames, "t": now, "sources": written}) + "\n")
                    self.frames += 1
                    deadline = max(deadline + period, self.clock())
                    self._stop.wait(max(0.0, deadline - self.clock()))
        except Exception:  # disk full, for example
            _LOGGER.exception("Recording stopped; the run continues")
