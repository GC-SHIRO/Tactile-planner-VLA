"""Decode GelSight frames from a LeRobot v3 dataset and encode them as per-marker (dx, dy, Z).

Writes an .npz consumed by ``plot_samples.py`` / ``render_video.py`` (those need matplotlib, which the
``xtrainer-pi05`` env does not ship, so decoding and drawing are separate steps).

    # 5 random episodes x 2 random 21 Hz times
    python tools/gelsight_visualize/extract.py samples --root ~/Gelsight/dataset_lerobot/Cup_top_1216 \
        --out /tmp/gel/samples.npz --seed 0
    # one whole episode at 21 Hz
    python tools/gelsight_visualize/extract.py episode --root ~/Gelsight/dataset_lerobot/Cup_top_1216 \
        --out /tmp/gel/ep53.npz --episode 53
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import markers  # noqa: E402


def _stack(records: list[dict]) -> dict[str, np.ndarray]:
    sizes = {len(r["centers"]) for r in records}
    if len(sizes) != 1:
        raise RuntimeError(f"marker count differs between episodes: {sorted(sizes)}")
    return {k: np.stack([r[k] for r in records]) for k in records[0]}


def _record(ep: int, fid: int, ref: markers.Reference, rgb: np.ndarray) -> dict:
    values, diff = markers.encode(ref, rgb)
    return {
        "episode": np.int64(ep),
        "frame": np.int64(fid),
        "rgb": rgb,
        "values": values,
        "diff": diff.astype(np.float16),
        "centers": ref.centers,
        "cells": ref.cells,
        "pitch_px": np.float64(ref.pitch_px),
    }


def run_samples(args) -> dict[str, np.ndarray]:
    table = markers.episode_table(args.root)
    rng = random.Random(args.seed)
    episodes = args.episodes or sorted(rng.sample(list(table.index), args.n_episodes))
    records = []
    for ep in episodes:
        row = table.loc[ep]
        grid = list(range(markers.STEP, int(row["length"]), markers.STEP))
        times = sorted(rng.sample(grid, args.n_times))
        frames = markers.decode_frames(args.root, row, [0, *times])
        ref = markers.build_reference(frames[0])
        records += [_record(ep, fid, ref, frames[fid]) for fid in times]
    return _stack(records)


def run_episode(args) -> dict[str, np.ndarray]:
    row = markers.episode_table(args.root).loc[args.episode]
    frames = markers.decode_frames(args.root, row)
    ref = markers.build_reference(frames[0])
    return _stack([_record(args.episode, fid, ref, frames[fid]) for fid in sorted(frames)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("samples", "episode"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, required=True, help="LeRobot v3 dataset root")
        p.add_argument("--out", type=Path, required=True)
    s = sub.choices["samples"]
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--n-episodes", type=int, default=5)
    s.add_argument("--n-times", type=int, default=2)
    s.add_argument("--episodes", type=int, nargs="*", help="fixed episodes instead of a random pick")
    sub.choices["episode"].add_argument("--episode", type=int, required=True)
    args = parser.parse_args()
    args.root = args.root.expanduser()

    data = run_samples(args) if args.mode == "samples" else run_episode(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **data, src_fps=markers.SRC_FPS, step=markers.STEP, pitch_mm=markers.MARKER_PITCH_MM)
    v = data["values"]
    print(
        f"{args.out}: {len(v)} frames, {v.shape[1]} markers, pitch {np.mean(data['pitch_px']):.1f}px "
        f"= {markers.MARKER_PITCH_MM}mm, lost {int(np.isnan(v[..., 0]).sum())} marker-frames"
    )


if __name__ == "__main__":
    main()
