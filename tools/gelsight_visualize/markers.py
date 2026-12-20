"""GelSight Mini marker encoding for the analysis tools: dataset video decoding plus the shared encoder.

The encoder itself (``detect_markers``, ``build_reference``, ``encode``, ``Reference``, ``to_stored``, constants)
lives in ``deploy/xtrainer/real/hardware/gelsight_markers.py`` and is re-exported here, so the tools, the
dataset conversion and the robot use one implementation. This file only adds what needs av and pandas.
See ``doc/gelsight_marker_encoding.md`` for the pipeline and its limits.
"""

import glob
import sys
from pathlib import Path

import av
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from deploy.xtrainer.real.hardware.gelsight_markers import (  # noqa: E402,F401
    BG_SIGMA,
    BLOB_AREA,
    CELL_HALF,
    CORNER_BOX,
    DARK_DELTA,
    GRID,
    LATTICE_GAP,
    LATTICE_MIN,
    LATTICE_TOL,
    LK_LEVELS,
    LK_WIN,
    MARKER_PITCH_MM,
    MASK_DILATE,
    NUM_POINTS,
    SNAP_RADIUS,
    Contract,
    Reference,
    _cluster,
    build_reference,
    check_reference,
    detect_markers,
    encode,
    load_contract,
    to_stored,
    zero_point,
)

GEL_KEY = "observation.images.gelsight"
SRC_FPS = 42  # Cup_top_1216 recording rate
STEP = 2  # 42 Hz -> 21 Hz grid: keep even frame indices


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

    The defaults fit the 42 Hz ``Cup_top_1216``; pass ``fps=21, step=1`` for ``Cup_top_1216_phases_21hz_v2``.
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
