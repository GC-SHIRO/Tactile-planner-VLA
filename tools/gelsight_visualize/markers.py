"""GelSight Mini marker encoding: RGB frames -> per-marker (dx, dy, Z).

Shared by ``extract.py``. Needs numpy, opencv, av and pandas (the ``xtrainer-pi05`` env has them).
See ``doc/gelsight_marker_encoding.md`` for the pipeline and its limits.
"""

import glob
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

GEL_KEY = "observation.images.gelsight"
SRC_FPS = 42  # Cup_top_1216 recording rate
STEP = 2  # 42 Hz -> 21 Hz grid: keep even frame indices
MARKER_PITCH_MM = 1.8  # centre-to-centre distance of neighbouring markers on this gel
CORNER_BOX = (45, 40)  # broken corner of this gel, pixels x < 45, y < 40 (display only)

# Marker detection
BG_SIGMA = 12  # background blur for the dark-blob test
DARK_DELTA = 18  # a marker pixel is this many grey levels darker than the background
BLOB_AREA = (25, 500)
LATTICE_GAP = 12  # px gap that separates two marker columns/rows when clustering
LATTICE_MIN = 3  # a real column/row holds at least this many blobs
LATTICE_TOL = 10  # max distance from a blob to its lattice node

# Tracking
LK_WIN, LK_LEVELS = 31, 3
SNAP_RADIUS = 6  # snap LK result to a detected blob centroid within this radius

# Z
CELL_HALF = 16  # Z cell is (2*16+1)^2 px around the reference marker centre
MASK_DILATE = 7  # marker pixels (ref and current) are dilated by 3 px before exclusion


@dataclass
class Reference:
    """Marker layout fixed from an episode's reference frame."""

    frame: np.ndarray  # H,W,3 RGB uint8
    centers: np.ndarray  # M,2 float (x, y) px, row-major from the top-left marker
    cells: np.ndarray  # M,2 int (row, col)
    grid: tuple[int, int]  # (rows, cols)
    pitch_px: float  # median marker spacing

    @property
    def mm_per_px(self) -> float:
        return MARKER_PITCH_MM / self.pitch_px


def episode_table(root: Path) -> pd.DataFrame:
    files = sorted(glob.glob(str(root / "meta/episodes/*/*.parquet")))
    if not files:
        raise FileNotFoundError(f"no meta/episodes parquet under {root}")
    return pd.concat(pd.read_parquet(p) for p in files).set_index("episode_index", drop=False)


def _video(root: Path, row) -> tuple[Path, float]:
    chunk = int(row[f"videos/{GEL_KEY}/chunk_index"])
    file = int(row[f"videos/{GEL_KEY}/file_index"])
    path = root / f"videos/{GEL_KEY}/chunk-{chunk:03d}/file-{file:03d}.mp4"
    return path, float(row[f"videos/{GEL_KEY}/from_timestamp"])


def decode_frames(root: Path, row, frame_ids=None, fps: float = SRC_FPS, step: int = STEP) -> dict[int, np.ndarray]:
    """Decode episode frames (episode-local indices at ``fps``). ``None`` = every ``step``-th frame.

    The defaults fit the 42 Hz ``Cup_top_1216``; pass ``fps=21, step=1`` for ``Cup_top_1216_phases_21hz``.
    """
    path, t0 = _video(root, row)
    n = int(row["length"])
    wanted = set(range(0, n, step)) if frame_ids is None else set(frame_ids)
    out: dict[int, np.ndarray] = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        first = min(wanted)
        container.seek(int(max(t0 + first / fps - 0.5, 0) / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            k = int(round((float(frame.pts * stream.time_base) - t0) * fps))
            if k > max(wanted):
                break
            if k in wanted and k not in out:
                out[k] = frame.to_ndarray(format="rgb24")
    missing = wanted - out.keys()
    if missing:
        raise RuntimeError(f"{path}: could not decode frames {sorted(missing)[:5]}")
    return out


def detect_markers(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dark blobs -> (centroids N,2, binary mask H,W)."""
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    background = cv2.GaussianBlur(grey, (0, 0), BG_SIGMA)
    mask = ((background - grey) > DARK_DELTA).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    keep = [i for i in range(1, n) if BLOB_AREA[0] <= stats[i, cv2.CC_STAT_AREA] <= BLOB_AREA[1]]
    return centroids[keep], np.isin(labels, keep).astype(np.uint8)


def _cluster(values: np.ndarray) -> np.ndarray:
    values = np.sort(values)
    groups = [[values[0]]]
    for v in values[1:]:
        if v - groups[-1][-1] < LATTICE_GAP:
            groups[-1].append(v)
        else:
            groups.append([v])
    return np.array([np.mean(g) for g in groups if len(g) >= LATTICE_MIN])


def build_reference(rgb: np.ndarray) -> Reference:
    """Fit the marker lattice; keep one blob per node (drops glare blobs such as the broken corner)."""
    blobs, _ = detect_markers(rgb)
    xs, ys = _cluster(blobs[:, 0]), _cluster(blobs[:, 1])
    best: dict[tuple[int, int], tuple[float, np.ndarray]] = {}
    for p in blobs:
        col, row = int(np.abs(xs - p[0]).argmin()), int(np.abs(ys - p[1]).argmin())
        err = float(np.hypot(xs[col] - p[0], ys[row] - p[1]))
        if err < LATTICE_TOL and ((row, col) not in best or err < best[(row, col)][0]):
            best[(row, col)] = (err, p)
    keys = sorted(best)
    pitch = float(np.median(np.concatenate([np.diff(xs), np.diff(ys)])))
    return Reference(
        frame=rgb,
        centers=np.array([best[k][1] for k in keys], dtype=np.float64),
        cells=np.array(keys, dtype=np.int64),
        grid=(len(ys), len(xs)),
        pitch_px=pitch,
    )


def encode(ref: Reference, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One frame -> (values M,3 [dx_px, dy_px, Z], masked diff image H,W with NaN on marker pixels).

    dx, dy: LK track from the reference centre, snapped to the nearest detected blob. NaN if lost.
    Z: mean ||I - I0|| (RGB, grey levels) in the marker's cell, marker pixels of both frames excluded.
    """
    _, ref_mask = detect_markers(ref.frame)
    cur_blobs, cur_mask = detect_markers(rgb)
    g0 = cv2.cvtColor(ref.frame, cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(
        g0,
        g1,
        ref.centers.astype(np.float32).reshape(-1, 1, 2),
        None,
        winSize=(LK_WIN, LK_WIN),
        maxLevel=LK_LEVELS,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 0.01),
    )
    tracked = tracked.reshape(-1, 2)
    values = np.full((len(ref.centers), 3), np.nan)
    for i, p in enumerate(tracked):
        if not status[i]:
            continue
        if len(cur_blobs):
            d = np.linalg.norm(cur_blobs - p, axis=1)
            j = int(d.argmin())
            if d[j] < SNAP_RADIUS:
                p = cur_blobs[j]
        values[i, :2] = p - ref.centers[i]

    diff = np.linalg.norm(rgb.astype(np.float32) - ref.frame.astype(np.float32), axis=2)
    excluded = cv2.dilate(np.maximum(ref_mask, cur_mask), np.ones((MASK_DILATE, MASK_DILATE), np.uint8)) > 0
    h, w = diff.shape
    for i, (x, y) in enumerate(ref.centers):
        x0, x1 = int(max(x - CELL_HALF, 0)), int(min(x + CELL_HALF + 1, w))
        y0, y1 = int(max(y - CELL_HALF, 0)), int(min(y + CELL_HALF + 1, h))
        cell = diff[y0:y1, x0:x1][~excluded[y0:y1, x0:x1]]
        if cell.size:
            values[i, 2] = cell.mean()
    return values, np.where(excluded, np.nan, diff)
