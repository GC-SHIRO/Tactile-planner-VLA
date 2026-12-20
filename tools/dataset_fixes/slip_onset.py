"""Detect GelSight slip onset and calibrate the v3 phase-label rule.

The residual signal is the full-frame mean absolute grayscale difference between
frame ``k`` and frame ``k - lag`` at the source dataset's 42 Hz rate.  A slip
onset is the first frame in the final closed interval (G1), after ``skip``,
where ``persist`` consecutive residuals are at least ``theta``.  This module is
side-effect free for signal calculation; the CLI writes calibration artifacts.

Calibration example::

    python tools/dataset_fixes/slip_onset.py calibrate \
        --labels ~/Gelsight/dataset_lerobot/Cup_top_1216_phase_labels \
        --dataset ~/Gelsight/dataset_lerobot/Cup_top_1216 \
        --raw ~/Gelsight/datasets/Cup_top_1216/collect_data \
        --out /tmp/v3_build/calibration --workers 16 --lag 21
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

CLOSED = ("grasp_incomplete", "grasp_complete")


def closed_intervals(row: dict) -> list[tuple[int, int]]:
    """[start, end) of every grasp (consecutive grasp_incomplete / grasp_complete segments)."""
    out: list[list[int]] = []
    for s in row["segments"]:
        if s["phase"] in CLOSED:
            if out and out[-1][1] == s["start"]:
                out[-1][1] = s["end"]
            else:
                out.append([s["start"], s["end"]])
    return [(a, b) for a, b in out]


FPS = 42.0


@dataclass(frozen=True)
class EpisodeSpec:
    episode: int
    length: int
    raw_dir: str
    grasps: tuple[tuple[int, int], ...]


def residual_signal(raw_ep_dir: str | Path, length: int, lag: int = 21) -> np.ndarray:
    """Return ``s(k)`` for every 42 Hz frame, using the full image."""
    if lag < 0:
        raise ValueError("lag must be non-negative")
    frames: list[np.ndarray] = []
    directory = Path(raw_ep_dir)
    for k in range(length):
        path = directory / "gel1Img" / f"{k + 1}.jpg"
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        frames.append(gray.astype(np.float32, copy=False))
    if not frames:
        return np.empty(0, dtype=np.float32)
    out = np.empty(length, dtype=np.float32)
    out[0] = 0.0 if lag == 0 else np.abs(frames[0] - frames[0]).mean()
    for k in range(1, length):
        ref = max(k - lag, 0)
        out[k] = np.abs(frames[k] - frames[ref]).mean()
    return out


def first_persistent(signal: np.ndarray, start: int, end: int, theta: float, persist: int) -> int | None:
    """Find the first persistent threshold crossing in ``[start, end)``."""
    if persist < 1 or end <= start:
        return None
    last_start = end - persist
    for k in range(max(0, start), last_start + 1):
        if np.all(signal[k : k + persist] >= theta):
            return k
    return None


def _compute_one(args: tuple[int, str, int, int]) -> tuple[int, np.ndarray]:
    episode, raw_ep_dir, length, lag = args
    return episode, residual_signal(raw_ep_dir, length, lag)


def load_specs(labels_dir: Path, dataset_dir: Path, raw_root: Path) -> list[EpisodeSpec]:
    source = json.loads((dataset_dir / "xtrainer_sources.json").read_text(encoding="utf-8"))
    raw_dirs = {int(e["episode_index"]): e["raw_dir"] for e in source["episodes"]}
    rows = [json.loads(line) for line in (labels_dir / "phase_labels_approved.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    specs: list[EpisodeSpec] = []
    for row in rows:
        ep = int(row["dataset"]["episode"])
        if row.get("excluded"):
            continue
        if ep not in raw_dirs:
            raise KeyError(f"episode {ep}: missing xtrainer_sources entry")
        grasps = tuple(closed_intervals(row))
        if len(grasps) < 3:
            raise ValueError(f"episode {ep}: expected at least three grasps, got {grasps}")
        specs.append(EpisodeSpec(ep, int(row["dataset"]["length"]), str(raw_root / raw_dirs[ep]), grasps))
    return specs


def save_signals(specs: list[EpisodeSpec], out: Path, lag: int, workers: int) -> dict[int, np.ndarray]:
    out.mkdir(parents=True, exist_ok=True)
    args = [(s.episode, s.raw_dir, s.length, lag) for s in specs]
    signals: dict[int, np.ndarray] = {}
    if workers <= 1:
        iterator = map(_compute_one, args)
    else:
        with mp.Pool(processes=workers) as pool:
            iterator = pool.imap_unordered(_compute_one, args)
            for episode, signal in iterator:
                signals[episode] = signal
                print(f"signal episode={episode} frames={len(signal)}", flush=True)
            iterator = ()
    if workers <= 1:
        for episode, signal in iterator:
            signals[episode] = signal
            print(f"signal episode={episode} frames={len(signal)}", flush=True)
    if sorted(signals) != sorted(s.episode for s in specs):
        raise RuntimeError("not all residual signals were computed")
    arrays = {f"ep_{ep:03d}": sig for ep, sig in sorted(signals.items())}
    metadata = [{"episode": s.episode, "length": s.length, "raw_dir": s.raw_dir, "grasps": s.grasps} for s in specs]
    np.savez_compressed(out / "s.npz", **arrays, metadata_json=json.dumps(metadata, ensure_ascii=False))
    return signals


def threshold_candidates(signals: dict[int, np.ndarray], specs: list[EpisodeSpec]) -> tuple[list[float], dict[str, float]]:
    tail: list[np.ndarray] = []
    for spec in specs:
        g3 = spec.grasps[-3]
        mid = g3[0] + (g3[1] - g3[0]) // 2
        tail.append(signals[spec.episode][mid : g3[1]])
    values = np.concatenate(tail)
    qs = {str(q): float(np.quantile(values, q)) for q in (0.80, 0.90, 0.95, 0.99)}
    fixed = [float(x) for x in (5, 8, 10, 11, 11.5, 12, 12.25, 12.4, 12.45, 12.5, 12.55, 12.6, 12.65, 12.7, 12.75, 12.8, 12.9, 13, 15, 20, 25, 30, 40, 50)]
    candidates = sorted({round(v, 6) for v in [*qs.values(), *fixed] if v > 0})
    return candidates, {"min": float(values.min()), "median": float(np.median(values)), "max": float(values.max()), **{f"q{k}": v for k, v in qs.items()}}


def scan(signals: dict[int, np.ndarray], specs: list[EpisodeSpec], thresholds: Iterable[float], skips_s: Iterable[float], persists: Iterable[int]) -> list[dict]:
    rows: list[dict] = []
    for skip_s in skips_s:
        skip = int(round(skip_s * FPS))
        for persist in persists:
            for theta in thresholds:
                g1_onsets: list[int] = []
                g2_hits: list[int] = []
                earlier_hits: list[int] = []
                open_hits = 0
                open_total = 0
                for spec in specs:
                    signal = signals[spec.episode]
                    g1 = spec.grasps[-1]
                    onset = first_persistent(signal, g1[0] + skip, g1[1], theta, persist)
                    if onset is not None:
                        g1_onsets.append(onset)
                    g2 = spec.grasps[-2]
                    if first_persistent(signal, g2[0] + skip, g2[1], theta, persist) is not None:
                        g2_hits.append(spec.episode)
                    earlier = spec.grasps[:-2]
                    if any(first_persistent(signal, a + skip, b, theta, persist) is not None for a, b in earlier):
                        earlier_hits.append(spec.episode)
                    closed = set()
                    for a, b in spec.grasps:
                        closed.update(range(a, b))
                    for k, value in enumerate(signal):
                        if k not in closed:
                            open_total += 1
                            if value >= theta:
                                open_hits += 1
                onset_offsets = [onset - spec.grasps[-1][0] for spec in specs if (onset := first_persistent(signals[spec.episode], spec.grasps[-1][0] + skip, spec.grasps[-1][1], theta, persist)) is not None]
                done_lengths = [spec.grasps[-1][1] - onset for spec in specs if (onset := first_persistent(signals[spec.episode], spec.grasps[-1][0] + skip, spec.grasps[-1][1], theta, persist)) is not None]
                false_union = sorted(set(g2_hits) | set(earlier_hits))
                rows.append({
                    "skip_s": skip_s, "skip_frames": skip, "persist": persist, "theta": theta,
                    "coverage": len(g1_onsets) / len(specs), "found": len(g1_onsets), "episodes": len(specs),
                    "onset_min_s": min(onset_offsets) / FPS if onset_offsets else None,
                    "onset_median_s": float(np.median(onset_offsets)) / FPS if onset_offsets else None,
                    "onset_max_s": max(onset_offsets) / FPS if onset_offsets else None,
                    "done_min_s": min(done_lengths) / FPS if done_lengths else None,
                    "done_median_s": float(np.median(done_lengths)) / FPS if done_lengths else None,
                    "done_max_s": max(done_lengths) / FPS if done_lengths else None,
                    "g2_false_episodes": len(g2_hits), "g2_false_rate": len(g2_hits) / len(specs),
                    "earlier_false_episodes": len(earlier_hits), "earlier_false_rate": len(earlier_hits) / len(specs),
                    "union_false_episodes": len(false_union), "union_false_rate": len(false_union) / len(specs),
                    "open_threshold_hits": open_hits, "open_frames": open_total,
                    "g2_episode_list": g2_hits, "earlier_episode_list": earlier_hits,
                })
    return rows


def representative(rows: list[dict]) -> list[dict]:
    # Prefer coverage >=95%, low early false triggers, and a non-trivial done tail.
    valid = [r for r in rows if r["coverage"] >= 0.95 and r["done_min_s"] is not None and r["done_min_s"] >= 0.3]
    valid.sort(key=lambda r: (r["union_false_rate"], -r["coverage"], -r["done_median_s"]))
    return valid[:30] if valid else sorted(rows, key=lambda r: (-r["coverage"], r["union_false_rate"]))[:30]


def write_calibration(out: Path, specs: list[EpisodeSpec], signals: dict[int, np.ndarray], lag: int, workers: int) -> None:
    thresholds, tail_stats = threshold_candidates(signals, specs)
    rows = scan(signals, specs, thresholds, (0.25, 0.5, 0.75), (1, 2, 3, 5))
    reps = representative(rows)
    (out / "threshold_stats.json").write_text(json.dumps(tail_stats, indent=2), encoding="utf-8")
    (out / "calibration_representative.json").write_text(json.dumps(reps, indent=2), encoding="utf-8")
    with (out / "calibration.csv").open("w", newline="", encoding="utf-8") as f:
        fields = [k for k, v in rows[0].items() if not isinstance(v, list)]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{k: v for k, v in row.items() if k in fields} for row in rows])
    (out / "false_trigger_episodes.json").write_text(json.dumps({
        f"skip={r['skip_s']},persist={r['persist']},theta={r['theta']}": {
            "g2": r["g2_episode_list"], "g3_and_earlier": r["earlier_episode_list"]
        } for r in rows if r["g2_episode_list"] or r["earlier_episode_list"]
    }, indent=2), encoding="utf-8")
    record = {"created_at": datetime.now(timezone.utc).isoformat(), "episodes": len(specs), "fps": FPS, "lag": lag,
              "workers": workers, "threshold_candidates": thresholds, "tail_stats": tail_stats,
              "recommended_candidates": reps, "signal_file": str(out / "s.npz")}
    (out / "CALIBRATION.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


def run_calibrate(args: argparse.Namespace) -> None:
    labels, dataset, raw, out = map(lambda p: Path(p).expanduser(), (args.labels, args.dataset, args.raw, args.out))
    specs = load_specs(labels, dataset, raw)
    out.mkdir(parents=True, exist_ok=True)
    signals = save_signals(specs, out, args.lag, args.workers)
    write_calibration(out, specs, signals, args.lag, args.workers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    cal = sub.add_parser("calibrate", help="compute residuals and scan onset parameters")
    cal.add_argument("--labels", type=Path, required=True)
    cal.add_argument("--dataset", type=Path, required=True)
    cal.add_argument("--raw", type=Path, required=True)
    cal.add_argument("--out", type=Path, required=True)
    cal.add_argument("--lag", type=int, default=21)
    cal.add_argument("--workers", type=int, default=max(1, min(16, mp.cpu_count())))
    args = parser.parse_args()
    if args.command == "calibrate":
        run_calibrate(args)


if __name__ == "__main__":
    main()

