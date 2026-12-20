#!/usr/bin/env python
"""Derive a LeRobot v3.0 dataset with ``observation.tactile.gelsight`` from the recorded GelSight JPEGs.

    python scripts/xtrainer/add_tactile_to_dataset.py \
        --src ~/Gelsight/dataset_lerobot/Cup_top_1216_phases_21hz_v2 \
        --raw ~/Gelsight/datasets/Cup_top_1216/collect_data \
        --out ~/Gelsight/dataset_lerobot/Cup_top_1216_phases_21hz_v2_tactile --workers 16

The source dataset is only read. The output has the same rows and columns as the source plus
``observation.tactile.gelsight`` (float32 ``[63, 3]`` = ``[dx_mm, dy_mm, Z']`` per frame, see
``configs/xtrainer/tactile.json``), and no ``observation.images.gelsight`` video. The other videos are hard links
to the source files (copies only where linking fails): never edit those videos in place, or both datasets change. ``fps``, ``codebase_version`` and the totals are unchanged.

Per episode: 21 Hz frame t <-> ``<raw>/<raw_dir>/gel1Img/{factor * t + 1}.jpg`` (``raw_dir`` from
``meta/phase_labels.json``, ``factor`` from ``meta/resample.json``), reference = frame 0, every frame encoded with
``deploy/xtrainer/real/hardware/gelsight_markers.py`` and converted with ``to_stored``. Anything unexpected
(missing JPEG, lattice not 7 x 9, a lost marker, length mismatch) stops the conversion; nothing is skipped.

Needs numpy, opencv, pyarrow, pandas, datasets and the ``lerobot`` source on PYTHONPATH (``src``).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from deploy.xtrainer.real.hardware import gelsight_markers as gm  # noqa: E402

TACTILE_KEY = "observation.tactile.gelsight"
DROPPED_VIDEO_KEY = "observation.images.gelsight"
INSERT_AFTER = "observation.state"  # position of the new feature in info.json and in the parquet columns
RAW_GEL_DIR = "gel1Img"
RAW_FIRST_INDEX = 1  # raw JPEGs are numbered from 1
DEFAULT_CONTRACT = REPO / "configs/xtrainer/tactile.json"


def tactile_feature() -> dict:
    return {"dtype": "float32", "shape": [gm.NUM_POINTS, 3], "names": ["marker", "channel"]}


# ---------------------------------------------------------------- inputs


def check_paths(src: Path, out: Path) -> None:
    if not (src / "meta/info.json").is_file():
        raise FileNotFoundError(f"{src} is not a LeRobot dataset (no meta/info.json)")
    if out.resolve() == src.resolve() or src.resolve() in out.resolve().parents:
        raise ValueError("--out must be outside --src (the source dataset is only read)")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"{out} already exists; refusing to overwrite")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def episode_meta_files(root: Path) -> list[Path]:
    files = sorted((root / "meta/episodes").glob("*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no meta/episodes parquet under {root}")
    return files


def episode_lengths(root: Path) -> dict[int, int]:
    lengths: dict[int, int] = {}
    for f in episode_meta_files(root):
        t = pq.read_table(f, columns=["episode_index", "length"]).to_pydict()
        for ep, n in zip(t["episode_index"], t["length"], strict=True):
            if ep in lengths:
                raise ValueError(f"episode {ep} listed twice in meta/episodes")
            lengths[int(ep)] = int(n)
    return lengths


def raw_jobs(src: Path, raw: Path) -> tuple[dict[int, tuple[Path, int]], int]:
    """episode -> (raw gel1Img directory, length) and the frame factor (source fps / dataset fps)."""
    lengths = episode_lengths(src)
    resample = src / "meta/resample.json"
    factor = int(read_json(resample)["factor"]) if resample.exists() else 1
    labels = read_json(src / "meta/phase_labels.json")
    raw_dirs = {int(e["episode_index"]): e["raw_dir"] for e in labels["episodes"]}
    if sorted(raw_dirs) != sorted(lengths):
        missing = sorted(set(lengths) ^ set(raw_dirs))
        raise ValueError(f"phase_labels.json and meta/episodes disagree on episodes {missing[:10]}")
    jobs = {}
    for ep, n in sorted(lengths.items()):
        gel = raw / raw_dirs[ep] / RAW_GEL_DIR
        if not gel.is_dir():
            raise FileNotFoundError(gel)
        jobs[ep] = (gel, n)
    return jobs, factor


def raw_frame_paths(gel: Path, n: int, factor: int) -> list[Path]:
    return [gel / f"{factor * t + RAW_FIRST_INDEX}.jpg" for t in range(n)]


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"cannot read {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- encode


def encode_episode(paths: list[Path], contract: gm.Contract) -> tuple[np.ndarray, float]:
    """JPEG paths of one episode -> (stored [n, 63, 3] float32, reference pitch_px). Reference = first frame."""
    if not paths:
        raise ValueError("empty episode")
    ref = gm.build_reference(read_rgb(paths[0]))
    gm.check_reference(ref)
    values = np.empty((len(paths), gm.NUM_POINTS, 3), np.float64)
    for t, path in enumerate(paths):
        rgb = ref.frame if t == 0 else read_rgb(path)
        values[t] = gm.encode(ref, rgb)[0]
    try:
        stored = gm.to_stored(values, ref.pitch_px, contract)
    except ValueError as e:
        bad = sorted({int(t) for t in np.argwhere(~np.isfinite(values))[:, 0]})
        raise ValueError(f"{paths[0].parent}: {e}; frames {bad[:10]}") from e
    return stored, float(ref.pitch_px)


def _episode_job(ep: int, gel: Path, n: int, factor: int, contract: gm.Contract) -> tuple[int, np.ndarray, float, float]:
    t0 = time.time()
    try:
        stored, pitch = encode_episode(raw_frame_paths(gel, n, factor), contract)
    except Exception as e:
        raise RuntimeError(f"episode {ep} ({gel}): {e}") from e
    return ep, stored, pitch, time.time() - t0


def encode_all(
    jobs: dict[int, tuple[Path, int]], factor: int, contract: gm.Contract, workers: int, log=print
) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    tactile, pitch = {}, {}
    t0 = time.time()

    def done(result):
        ep, stored, p, seconds = result
        tactile[ep], pitch[ep] = stored, p
        log(f"[{len(tactile)}/{len(jobs)} {time.time() - t0:.0f}s] episode {ep}: {len(stored)} frames, "
            f"pitch {p:.2f} px, {seconds:.1f}s")

    if workers <= 1:
        for ep, (gel, n) in jobs.items():
            done(_episode_job(ep, gel, n, factor, contract))
    else:
        with ProcessPoolExecutor(workers) as pool:
            futures = [pool.submit(_episode_job, ep, gel, n, factor, contract) for ep, (gel, n) in jobs.items()]
            for f in futures:
                done(f.result())
    return tactile, pitch


# ---------------------------------------------------------------- write


def new_features(features: dict) -> dict:
    if TACTILE_KEY in features:
        raise ValueError(f"source already has {TACTILE_KEY}")
    if INSERT_AFTER not in features:
        raise ValueError(f"source has no {INSERT_AFTER}")
    out = {}
    for key, ft in features.items():
        if key == DROPPED_VIDEO_KEY:
            continue
        out[key] = ft
        if key == INSERT_AFTER:
            out[TACTILE_KEY] = tactile_feature()
    return out


def hf_features(features: dict):
    from lerobot.datasets.feature_utils import get_hf_features_from_features

    as_tuples = {k: {**ft, "shape": tuple(ft["shape"])} for k, ft in features.items()}
    return get_hf_features_from_features(as_tuples)


def tactile_column(episode: np.ndarray, frame: np.ndarray, tactile: dict[int, np.ndarray]) -> np.ndarray:
    """Rows of a data file (episode_index, frame_index) -> [rows, 63, 3]; every frame must exist exactly once."""
    col = np.empty((len(episode), gm.NUM_POINTS, 3), np.float32)
    for ep in np.unique(episode):
        rows = np.flatnonzero(episode == ep)
        if int(ep) not in tactile:
            raise ValueError(f"no tactile values for episode {ep}")
        values = tactile[int(ep)]
        if not np.array_equal(np.sort(frame[rows]), np.arange(len(values))):
            raise ValueError(f"episode {ep}: data rows have frame indices that do not match {len(values)} JPEG frames")
        col[rows] = values[frame[rows]]
    return col


def write_data(src: Path, out: Path, features: dict, tactile: dict[int, np.ndarray]) -> int:
    import datasets

    from lerobot.datasets.io_utils import write_table_one_row_group_per_episode

    hf = hf_features(features)
    schema = hf.arrow_schema
    files = sorted((src / "data").glob("*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no data parquet under {src}")
    seen: Counter = Counter()
    rows = 0
    for f in files:
        table = pq.read_table(f)
        if TACTILE_KEY in table.column_names:
            raise ValueError(f"{f} already has {TACTILE_KEY}")
        episode = table.column("episode_index").to_numpy()
        frame = table.column("frame_index").to_numpy()
        for ep in np.unique(episode):
            seen[int(ep)] += int((episode == ep).sum())
        col = tactile_column(episode, frame, tactile)
        arrow_col = datasets.Dataset.from_dict(
            {TACTILE_KEY: col}, features=datasets.Features({TACTILE_KEY: hf[TACTILE_KEY]})
        ).with_format("arrow")[:].column(TACTILE_KEY)
        columns = {name: table.column(name) for name in table.column_names}
        columns[TACTILE_KEY] = arrow_col
        if set(columns) != set(schema.names):
            raise ValueError(f"{f}: columns {sorted(columns)} do not match features {sorted(schema.names)}")
        new = pa.Table.from_arrays([columns[n] for n in schema.names], schema=schema)
        dst = out / f.relative_to(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        write_table_one_row_group_per_episode(new, dst)
        rows += new.num_rows
    for ep, values in tactile.items():
        if seen[ep] != len(values):
            raise ValueError(f"episode {ep}: {seen[ep]} data rows, {len(values)} tactile frames")
    return rows


def episode_stats(tactile: dict[int, np.ndarray]) -> dict[int, dict[str, np.ndarray]]:
    """Per-episode stats of the new feature, computed by LeRobot's own ``compute_episode_stats``."""
    from lerobot.datasets.compute_stats import compute_episode_stats

    ft = {TACTILE_KEY: {**tactile_feature(), "shape": tuple(tactile_feature()["shape"])}}
    return {ep: compute_episode_stats({TACTILE_KEY: v}, ft)[TACTILE_KEY] for ep, v in tactile.items()}


def write_episodes_meta(src: Path, out: Path, stats: dict[int, dict[str, np.ndarray]]) -> None:
    drop = (f"videos/{DROPPED_VIDEO_KEY}/", f"stats/{DROPPED_VIDEO_KEY}/")
    stat_keys = list(next(iter(stats.values())))
    for f in episode_meta_files(src):
        pf = pq.ParquetFile(f)
        table = pf.read()
        keep = [n for n in table.column_names if not n.startswith(drop)]
        table = table.select(keep)
        episodes = table.column("episode_index").to_pylist()
        last_stats = max(i for i, n in enumerate(table.column_names) if n.startswith("stats/"))
        pos = last_stats + 1
        for key in stat_keys:
            vals = [np.asarray(stats[int(ep)][key]) for ep in episodes]
            typ = pa.list_(pa.int64()) if key == "count" else pa.list_(pa.float64())
            arr = pa.array([v.reshape(-1).tolist() for v in vals], type=typ)
            table = table.add_column(pos, f"stats/{TACTILE_KEY}/{key}", arr)
            pos += 1
        dst = out / f.relative_to(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        # keep the source row-group layout
        with pq.ParquetWriter(str(dst), table.schema) as writer:
            start = 0
            for i in range(pf.metadata.num_row_groups):
                n = pf.metadata.row_group(i).num_rows
                writer.write_table(table.slice(start, n), row_group_size=n)
                start += n


def write_stats(src: Path, out: Path, stats: dict[int, dict[str, np.ndarray]]) -> dict:
    from lerobot.datasets.compute_stats import aggregate_stats

    agg = aggregate_stats([{TACTILE_KEY: s} for s in stats.values()])[TACTILE_KEY]
    src_stats = read_json(src / "meta/stats.json")
    new = {}
    for key, value in src_stats.items():
        if key == DROPPED_VIDEO_KEY:
            continue
        new[key] = value
        if key == INSERT_AFTER:
            new[TACTILE_KEY] = {k: np.asarray(v).tolist() for k, v in agg.items()}
    if TACTILE_KEY not in new:
        new[TACTILE_KEY] = {k: np.asarray(v).tolist() for k, v in agg.items()}
    (out / "meta/stats.json").write_text(json.dumps(new, indent=4), encoding="utf-8")
    return new[TACTILE_KEY]


def link_videos(src: Path, out: Path, keys: list[str]) -> dict[str, int]:
    counts = Counter()
    for key in keys:
        base = src / "videos" / key
        files = sorted(p for p in base.rglob("*") if p.is_file())
        if not files:
            raise FileNotFoundError(f"no video files under {base}")
        for f in files:
            dst = out / f.relative_to(src)
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(f, dst)
                counts["linked"] += 1
            except OSError:
                shutil.copy2(f, dst)
                counts["copied"] += 1
    return dict(counts)


def copy_other_meta(src: Path, out: Path) -> list[str]:
    """Everything in meta/ except info.json, stats.json and episodes/ (rewritten), plus top-level files."""
    copied = []
    for f in sorted((src / "meta").iterdir()):
        if f.name in {"info.json", "stats.json", "episodes", "tactile.json"}:
            continue
        dst = out / "meta" / f.name
        if f.is_dir():
            shutil.copytree(f, dst)
        else:
            shutil.copy2(f, dst)
        copied.append(f"meta/{f.name}")
    for f in sorted(src.iterdir()):
        if f.is_file():
            shutil.copy2(f, out / f.name)
            copied.append(f.name)
    return copied


def git_commit() -> str | None:
    try:
        sha = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return None


def build_dataset(
    src: Path,
    out: Path,
    tactile: dict[int, np.ndarray],
    pitch: dict[int, float],
    provenance: dict,
) -> dict:
    """Write the derived dataset at ``out`` (must not exist). Removes ``out`` again if anything fails."""
    check_paths(src, out)
    info = read_json(src / "meta/info.json")
    lengths = episode_lengths(src)
    if sorted(tactile) != sorted(lengths):
        raise ValueError(f"tactile episodes {sorted(set(tactile) ^ set(lengths))[:10]} do not match the source")
    for ep, n in lengths.items():
        if tactile[ep].shape != (n, gm.NUM_POINTS, 3) or tactile[ep].dtype != np.float32:
            raise ValueError(f"episode {ep}: tactile {tactile[ep].shape} {tactile[ep].dtype}, expected ({n}, 63, 3)")
        if not np.isfinite(tactile[ep]).all():
            raise ValueError(f"episode {ep}: non-finite tactile values")
    features = new_features(info["features"])
    video_keys = [k for k, ft in features.items() if ft["dtype"] == "video"]

    out.mkdir(parents=True)
    try:
        (out / "meta").mkdir()
        rows = write_data(src, out, features, tactile)
        if rows != info["total_frames"]:
            raise ValueError(f"wrote {rows} rows, info.json says {info['total_frames']}")
        stats = episode_stats(tactile)
        write_episodes_meta(src, out, stats)
        global_stats = write_stats(src, out, stats)
        videos = link_videos(src, out, video_keys)
        copied = copy_other_meta(src, out)
        new_info = {**info, "features": features}
        (out / "meta/info.json").write_text(json.dumps(new_info, indent=4), encoding="utf-8")
        all_values = np.concatenate([tactile[ep] for ep in sorted(tactile)])
        report = {
            **provenance,
            "feature": TACTILE_KEY,
            "feature_spec": tactile_feature(),
            "dropped_features": [DROPPED_VIDEO_KEY],
            "video_files": videos,
            "copied_meta": copied,
            "episodes": len(tactile),
            "frames": int(rows),
            "nonzero_fraction": {
                "dx_mm": float((all_values[..., 0] != 0).mean()),
                "dy_mm": float((all_values[..., 1] != 0).mean()),
                "z": float((all_values[..., 2] != 0).mean()),
            },
            "pitch_px": {str(ep): pitch[ep] for ep in sorted(pitch)},
            "pitch_px_range": [min(pitch.values()), max(pitch.values())],
            "stats": global_stats,
        }
        (out / "meta/tactile.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True, help="source LeRobot v3.0 dataset (read only)")
    parser.add_argument("--raw", type=Path, required=True, help="collect_data directory with <raw_dir>/gel1Img")
    parser.add_argument("--out", type=Path, required=True, help="new dataset directory (must not exist)")
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    src, raw, out = (p.expanduser().absolute() for p in (args.src, args.raw, args.out))
    check_paths(src, out)
    t0 = time.time()

    contract = gm.load_contract(args.contract)
    jobs, factor = raw_jobs(src, raw)
    print(f"{len(jobs)} episodes, {sum(n for _, n in jobs.values())} frames, factor {factor}, "
          f"{args.workers} workers, contract sha256 {contract.sha256[:12]}", flush=True)
    tactile, pitch = encode_all(jobs, factor, contract, args.workers, log=lambda s: print(s, flush=True))
    t_encode = time.time() - t0
    provenance = {
        "schema": "xtrainer_tactile_dataset/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/xtrainer/add_tactile_to_dataset.py",
        "git_commit": git_commit(),
        "source_dataset": str(src),
        "raw": str(raw),
        "raw_mapping": f"21 Hz frame t -> <raw>/<raw_dir>/{RAW_GEL_DIR}/{{{factor} * t + {RAW_FIRST_INDEX}}}.jpg",
        "reference": "episode frame 0 (single raw frame)",
        "contract": str(args.contract),
        "contract_sha256": contract.sha256,
        "stored_channels": ["dx_mm", "dy_mm", "Z"],
        "encode_seconds": round(t_encode, 1),
    }
    report = build_dataset(src, out, tactile, pitch, provenance)
    print(f"wrote {out}: {report['frames']} frames, {report['episodes']} episodes, videos {report['video_files']}, "
          f"encode {t_encode:.0f}s, total {time.time() - t0:.0f}s", flush=True)
    return report


if __name__ == "__main__":
    main()
