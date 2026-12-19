"""GelSight Mini marker encoding: one RGB frame -> per-marker (dx, dy, Z), and the stored signal.

The single implementation shared by the dataset conversion (``scripts/xtrainer/add_tactile_to_dataset.py``),
the analysis tools (``tools/gelsight_visualize``) and, later, the robot client. Pure: numpy and opencv only,
no camera, video, dataframe or torch code here.

    ref = build_reference(frame0_rgb)          # one no-contact frame per episode
    check_reference(ref)                       # 7 x 9 lattice, 63 markers, else ValueError
    values_px, _ = encode(ref, rgb)            # [63, 3] = [dx_px, dy_px, Z]
    stored = to_stored(values_px, ref.pitch_px, load_contract(path))   # [63, 3] = [dx_mm, dy_mm, Z']

The stored units and the Z zero point are fixed by ``configs/xtrainer/tactile.json``; see
``doc/gelsight_marker_encoding.md`` for the pipeline and its limits.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MARKER_PITCH_MM = 1.8  # centre-to-centre distance of neighbouring markers on this gel
GRID = (7, 9)  # (rows, cols) of the marker lattice
NUM_POINTS = GRID[0] * GRID[1]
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


@dataclass(frozen=True)
class Contract:
    """The part of ``configs/xtrainer/tactile.json`` that turns encoder pixels into stored units."""

    num_points: int
    grid: tuple[int, int]
    pitch_mm: float
    baseline: float
    z_bias: float  # extra no-contact Z of the broken corner point
    corner_index: int  # row * cols + col of the broken corner point
    deadband: float
    corner_deadband: float
    sha256: str  # of the contract file


def load_contract(path: str | Path) -> Contract:
    """Read the zeroing constants from ``tactile.json``; fail if the layout disagrees with this module."""
    raw = Path(path).read_bytes()
    c = json.loads(raw.decode("utf-8"))
    layout, z = c["layout"], c["signal"]["z_baseline_and_deadband"]
    rows, cols = (int(v) for v in layout["grid_rows_cols"])
    corner = layout["broken_corner_point"]
    contract = Contract(
        num_points=int(layout["num_points"]),
        grid=(rows, cols),
        pitch_mm=float(layout["marker_pitch_mm"]),
        baseline=float(z["baseline"]),
        z_bias=float(corner["z_bias"]),
        corner_index=int(corner["row"]) * cols + int(corner["col"]),
        deadband=float(z["deadband"]),
        corner_deadband=float(z["corner_deadband"]),
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    if contract.grid != GRID or contract.num_points != NUM_POINTS:
        raise ValueError(f"{path}: layout {contract.grid}/{contract.num_points} points, encoder fits {GRID}")
    if contract.pitch_mm != MARKER_PITCH_MM:
        raise ValueError(f"{path}: marker pitch {contract.pitch_mm} mm, encoder uses {MARKER_PITCH_MM} mm")
    if list(c["signal"]["stored_channels"]) != ["dx_mm", "dy_mm", "Z"]:
        raise ValueError(f"{path}: stored channels {c['signal']['stored_channels']}, expected dx_mm, dy_mm, Z")
    return contract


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
    if len(blobs) == 0:
        raise ValueError("no marker blobs in the reference frame")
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


def check_reference(ref: Reference) -> None:
    """Raise unless the lattice is the full 7 x 9 grid in row-major order (index = row * 9 + col)."""
    rows, cols = GRID
    expected = np.stack(np.divmod(np.arange(NUM_POINTS), cols), 1)
    if ref.grid != GRID or len(ref.centers) != NUM_POINTS or not np.array_equal(ref.cells, expected):
        raise ValueError(f"marker lattice {ref.grid} with {len(ref.centers)} markers, expected {GRID} / {NUM_POINTS}")
    if not (np.isfinite(ref.pitch_px) and ref.pitch_px > 0):
        raise ValueError(f"marker pitch {ref.pitch_px} px")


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


def zero_point(contract: Contract) -> tuple[np.ndarray, np.ndarray]:
    """Per-point Z offset (baseline + corner bias) and deadband, float32 [num_points] each."""
    bias = np.full(contract.num_points, contract.baseline, np.float32)
    bias[contract.corner_index] += contract.z_bias
    dead = np.full(contract.num_points, contract.deadband, np.float32)
    dead[contract.corner_index] = contract.corner_deadband
    return bias, dead


def to_stored(values_px: np.ndarray, pitch_px: float, contract: Contract) -> np.ndarray:
    """[..., 63, 3] encoder output [dx_px, dy_px, Z] -> float32 stored units [dx_mm, dy_mm, Z'].

    dx, dy are scaled by ``pitch_mm / pitch_px``; Z' = max(Z - baseline - z_bias*[corner] - deadband_i, 0).
    Not divided by the encoder scales. Raises on a wrong shape or any non-finite value (lost marker).
    """
    values_px = np.asarray(values_px)
    if values_px.ndim < 2 or values_px.shape[-2:] != (contract.num_points, 3):
        raise ValueError(f"tactile values have shape {values_px.shape}, expected [..., {contract.num_points}, 3]")
    if not (np.isfinite(pitch_px) and pitch_px > 0):
        raise ValueError(f"marker pitch {pitch_px} px")
    if not np.isfinite(values_px).all():
        bad = np.argwhere(~np.isfinite(values_px))
        raise ValueError(f"{len(bad)} non-finite tactile values, first at index {bad[0].tolist()}")
    out = values_px.astype(np.float32).copy()
    out[..., :2] *= contract.pitch_mm / pitch_px
    bias, dead = zero_point(contract)
    out[..., 2] = np.maximum(out[..., 2] - bias - dead, 0.0)
    if not np.isfinite(out).all():
        raise ValueError("non-finite stored tactile values")
    return out
