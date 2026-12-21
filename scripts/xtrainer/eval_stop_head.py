#!/usr/bin/env python
"""Offline evaluation of the Pi05 stop head on held-out episodes (doc/pi05_stop_head.md section 3).

1. Replays every frame of the held-out episodes through the checkpoint (prefix pass only, no denoising)
   and stores ``stop_prob`` next to the label and gripper state (``probs.npz``).
2. Scores the head per frame (AUC, done vs continue).
3. Simulates the robot: predictions only every ``interval`` frames (all phases of that grid), the same
   time-window rule as run_real.py (``stop_prob >= threshold`` held ``hold_s`` seconds), and compares the
   first trigger with the slip onset (first ``phase_index == 1`` frame): delay after onset, missed
   episodes, and false stops in the second-to-last grasp or earlier. Swept over threshold x hold x interval.

Held-out episodes default to the ones the checkpoint was trained without (train_pi05.py
--holdout-episodes, recorded as dataset.exclude_episodes in train_config.json).

    python scripts/xtrainer/eval_stop_head.py --checkpoint outputs/train/pi05_touch_stop/checkpoints/last/pretrained_model \\
        --dataset-root ~/Gelsight/dataset_lerobot/Cup_top_1216_phases_21hz_v3_tactile --output-dir outputs/eval/touch
    python scripts/xtrainer/eval_stop_head.py --probs outputs/eval/touch/probs.npz --output-dir outputs/eval/touch_regrid
    python scripts/xtrainer/eval_stop_head.py --compare outputs/eval/touch outputs/eval/no_touch
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LABEL_KEY = "phase_index"
GRIPPER_INDEX = 6
DEFAULT_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
DEFAULT_HOLDS = (0.0, 0.1, 0.2, 0.3, 0.5)
DEFAULT_INTERVALS = (4, 8, 16)


# ---------------------------------------------------------------- metrics (no model needed)


def roc_auc(labels, scores) -> float | None:
    """Area under the ROC curve (Mann-Whitney, ties count half); labels -1 are ignored."""
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    keep = labels >= 0
    labels, scores = labels[keep], scores[keep]
    positives, negatives = int((labels == 1).sum()), int((labels == 0).sum())
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    start = 0
    while start < len(scores):  # average ranks over ties
        end = start
        while end + 1 < len(scores) and sorted_scores[end + 1] == sorted_scores[start]:
            end += 1
        ranks[order[start:end + 1]] = (start + end) / 2 + 1
        start = end + 1
    return float((ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def grasp_intervals(gripper, threshold: float = 0.8, min_frames: int = 5) -> list[tuple[int, int]]:
    """``[start, end)`` frame ranges with the gripper closed (state below ``threshold``, 1 = open)."""
    closed = np.asarray(gripper) < threshold
    intervals, start = [], None
    for index, value in enumerate(np.r_[closed, False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            if index - start >= min_frames:
                intervals.append((start, index))
            start = None
    return intervals


def first_trigger(probs, fps: float, threshold: float, hold_s: float, interval: int, phase: int = 0) -> int | None:
    """Frame of the first stop under the run_real.py rule, with predictions every ``interval`` frames."""
    since = None
    for frame in range(phase, len(probs), interval):
        if probs[frame] < threshold:
            since = None
            continue
        if since is None:
            since = frame
        if (frame - since) / fps >= hold_s:
            return frame
    return None


def classify(trigger: int | None, onset: int | None, grasps: list[tuple[int, int]]) -> str:
    """``after_onset``, ``missed``, ``early_prev_grasp`` (second-to-last grasp) or ``early_earlier``."""
    if trigger is None:
        return "missed"
    if onset is None or trigger >= onset:
        return "after_onset"
    starts = [start for start, _ in grasps if start <= onset]
    if len(starts) >= 2 and trigger >= starts[-2]:
        return "early_prev_grasp"
    return "early_earlier"


def evaluate_grid(episodes: dict[int, dict], fps: float, thresholds, holds, intervals, *,
                  grasp_threshold: float = 0.8, grasp_min_frames: int = 5) -> list[dict]:
    """One row per (threshold, hold_s, interval); every phase of the request grid is one trial."""
    prepared = []
    for data in episodes.values():
        labels = np.asarray(data["labels"])
        onset = int(np.argmax(labels == 1)) if (labels == 1).any() else None
        prepared.append((np.asarray(data["probs"]), onset,
                         grasp_intervals(data["gripper"], grasp_threshold, grasp_min_frames)))
    rows = []
    for threshold, hold_s, interval in itertools.product(thresholds, holds, intervals):
        outcomes, delays = {"after_onset": 0, "missed": 0, "early_prev_grasp": 0, "early_earlier": 0}, []
        for probs, onset, grasps in prepared:
            for phase in range(interval):
                trigger = first_trigger(probs, fps, threshold, hold_s, interval, phase)
                outcome = classify(trigger, onset, grasps)
                outcomes[outcome] += 1
                if outcome == "after_onset" and onset is not None:
                    delays.append((trigger - onset) / fps)
        trials = sum(outcomes.values())
        delays = np.asarray(delays)
        rows.append({
            "threshold": threshold, "hold_s": hold_s, "interval": interval, "trials": trials,
            **{f"{name}_rate": count / trials for name, count in outcomes.items()},
            "false_stop_rate": (outcomes["early_prev_grasp"] + outcomes["early_earlier"]) / trials,
            "delay_s_mean": float(delays.mean()) if len(delays) else None,
            "delay_s_median": float(np.median(delays)) if len(delays) else None,
            "delay_s_p90": float(np.percentile(delays, 90)) if len(delays) else None,
        })
    return rows


def rank_rows(rows: list[dict]) -> list[dict]:
    """Fewest false stops, then fewest missed episodes, then the shortest median delay."""
    return sorted(rows, key=lambda r: (round(r["false_stop_rate"], 4), round(r["missed_rate"], 4),
                                       r["delay_s_median"] if r["delay_s_median"] is not None else np.inf))


def summarize(episodes: dict[int, dict], rows: list[dict], fps: float) -> dict:
    labels = np.concatenate([np.asarray(d["labels"]) for d in episodes.values()])
    probs = np.concatenate([np.asarray(d["probs"]) for d in episodes.values()])
    per_episode = {int(e): roc_auc(d["labels"], d["probs"]) for e, d in episodes.items()}
    return {"episodes": sorted(int(e) for e in episodes), "frames": int(len(labels)), "fps": fps,
            "done_frames": int((labels == 1).sum()), "ignored_frames": int((labels < 0).sum()),
            "auc": roc_auc(labels, probs), "auc_per_episode": per_episode, "best": rank_rows(rows)[:10]}


# ---------------------------------------------------------------- model replay


def heldout_episodes(checkpoint: Path) -> list[int] | None:
    config = Path(checkpoint) / "train_config.json"
    if not config.is_file():
        return None
    excluded = json.loads(config.read_text(encoding="utf-8")).get("dataset", {}).get("exclude_episodes")
    return sorted(int(e) for e in excluded) if excluded else None


def compute_probs(args, episodes: list[int]) -> tuple[dict[int, dict], float]:
    import torch
    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps

    from deploy.xtrainer.pi05_policy import PI05XTrainerPolicy

    adapter = PI05XTrainerPolicy(args.checkpoint, args.device, actions_per_chunk=1, base_model=args.base_model,
                                 tactile_bundle=args.tactile_bundle)
    policy, preprocessor = adapter.policy, adapter.preprocessor
    if not policy.config.stop_head:
        raise ValueError(f"{args.checkpoint} was trained without the stop head")
    root = Path(args.dataset_root).expanduser().resolve()
    meta = LeRobotDatasetMetadata(args.repo_id, root=root)
    if LABEL_KEY not in meta.features:
        raise ValueError(f"{root} has no {LABEL_KEY} labels")
    delta = resolve_delta_timestamps(policy.config, meta) or {}
    delta = {key: value for key, value in delta.items() if key != "action"} or None
    dataset = LeRobotDataset(args.repo_id, root=root, episodes=episodes, delta_timestamps=delta)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                                         num_workers=args.num_workers)
    keep = set(policy.config.input_features) | {"task"}
    collected: dict[int, dict[str, list]] = {}
    for batch in loader:
        inputs = {key: value for key, value in batch.items() if key in keep}
        with torch.no_grad():
            probs = policy.predict_stop_prob(preprocessor(inputs)).float().cpu().numpy()
        for i, episode in enumerate(batch["episode_index"].reshape(-1).tolist()):
            store = collected.setdefault(int(episode), {"frame": [], "probs": [], "labels": [], "gripper": []})
            store["frame"].append(int(batch["frame_index"].reshape(-1)[i]))
            store["probs"].append(float(probs[i]))
            store["labels"].append(int(batch[LABEL_KEY].reshape(-1)[i]))
            store["gripper"].append(float(batch["observation.state"][i, GRIPPER_INDEX]))
        print(f"\r{sum(len(s['frame']) for s in collected.values())}/{len(dataset)} frames", end="", flush=True)
    print()
    result = {}
    for episode, store in collected.items():
        order = np.argsort(store["frame"])
        result[episode] = {key: np.asarray(store[key])[order] for key in ("probs", "labels", "gripper")}
    return result, float(meta.fps)


def save_probs(path: Path, episodes: dict[int, dict], fps: float) -> None:
    arrays = {"fps": np.asarray(fps)}
    for episode, data in episodes.items():
        for key, value in data.items():
            arrays[f"{key}_{episode}"] = value
    np.savez_compressed(path, **arrays)


def load_probs(path: Path) -> tuple[dict[int, dict], float]:
    with np.load(path) as data:
        fps = float(data["fps"])
        episodes = sorted({int(name.rsplit("_", 1)[1]) for name in data.files if name.startswith("probs_")})
        return {e: {k: data[f"{k}_{e}"] for k in ("probs", "labels", "gripper")} for e in episodes}, fps


def plot_curves(directory: Path, episodes: dict[int, dict], fps: float, threshold: float) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing: no curves")
        return
    directory.mkdir(parents=True, exist_ok=True)
    for episode, data in episodes.items():
        t = np.arange(len(data["probs"])) / fps
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.fill_between(t, 0, 1, where=np.asarray(data["labels"]) == 1, color="#f2c94c", alpha=0.35, label="done label")
        ax.plot(t, data["gripper"], color="#828282", lw=1, label="gripper state")
        ax.plot(t, data["probs"], color="#2f80ed", lw=1.5, label="stop_prob")
        ax.axhline(threshold, color="#eb5757", lw=0.8, ls="--", label=f"threshold {threshold}")
        ax.set(xlabel="time (s)", ylim=(-0.02, 1.02), title=f"episode {episode}")
        ax.legend(loc="upper left", fontsize=7)
        fig.tight_layout()
        fig.savefig(directory / f"episode_{episode:03d}.png", dpi=110)
        plt.close(fig)


def compare(directories: list[Path]) -> str:
    lines = ["| run | AUC | threshold | hold_s | interval | false stop | missed | median delay s |",
             "|---|---|---|---|---|---|---|---|"]
    for directory in directories:
        summary = json.loads((Path(directory) / "summary.json").read_text(encoding="utf-8"))
        best = summary["best"][0]
        auc = summary["auc"]
        delay = best["delay_s_median"]
        lines.append(f"| {directory} | {auc:.3f} | {best['threshold']} | {best['hold_s']} | {best['interval']} | "
                     f"{best['false_stop_rate']:.3f} | {best['missed_rate']:.3f} | "
                     f"{'-' if delay is None else f'{delay:.2f}'} |" if auc is not None else f"| {directory} | - |")
    return "\n".join(lines)


def floats(text):
    return [float(v) for v in text.split(",") if v.strip()]


def ints(text):
    return [int(v) for v in text.split(",") if v.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, help="Stop-head checkpoint (pretrained_model directory)")
    parser.add_argument("--dataset-root", help="LeRobot dataset with phase_index labels")
    parser.add_argument("--repo-id", default="xtrainer/pi05")
    parser.add_argument("--episodes", help="Held-out episodes, e.g. '3,17,40-42' (default: the checkpoint's "
                                           "dataset.exclude_episodes)")
    parser.add_argument("--probs", type=Path, help="Reuse a probs.npz instead of running the model")
    parser.add_argument("--compare", type=Path, nargs="+", help="Print the best rows of earlier output directories")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--base-model", help="Pi05 base for a LoRA checkpoint")
    parser.add_argument("--tactile-bundle")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--thresholds", type=floats, default=list(DEFAULT_THRESHOLDS))
    parser.add_argument("--holds", type=floats, default=list(DEFAULT_HOLDS), help="Hold times in seconds")
    parser.add_argument("--intervals", type=ints, default=list(DEFAULT_INTERVALS),
                        help="Frames between robot requests (sequential --action-horizon or --rtc-request-every)")
    parser.add_argument("--grasp-threshold", type=float, default=0.8, help="Gripper state below this is a grasp")
    parser.add_argument("--grasp-min-frames", type=int, default=5)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)

    if args.compare:
        print(compare(args.compare))
        return
    if args.output_dir is None:
        parser.error("--output-dir is required")
    if args.probs:
        episodes, fps = load_probs(args.probs)
    else:
        if args.checkpoint is None or args.dataset_root is None:
            parser.error("--checkpoint and --dataset-root are required (or --probs)")
        from scripts.xtrainer.train_pi05 import parse_episode_list

        selected = parse_episode_list(args.episodes) if args.episodes else heldout_episodes(args.checkpoint)
        if not selected:
            parser.error("the checkpoint records no held-out episodes (train_pi05.py --holdout-episodes); "
                         "pass --episodes, knowing that episodes seen in training give optimistic numbers")
        episodes, fps = compute_probs(args, selected)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.probs:
        save_probs(args.output_dir / "probs.npz", episodes, fps)
    rows = evaluate_grid(episodes, fps, args.thresholds, args.holds, args.intervals,
                         grasp_threshold=args.grasp_threshold, grasp_min_frames=args.grasp_min_frames)
    with (args.output_dir / "grid.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rank_rows(rows))
    summary = summarize(episodes, rows, fps)
    summary.update(checkpoint=str(args.checkpoint) if args.checkpoint else None,
                   probs=str(args.probs) if args.probs else None)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not args.no_plots:
        plot_curves(args.output_dir / "curves", episodes, fps, summary["best"][0]["threshold"])
    print(f"AUC {summary['auc']}  frames {summary['frames']}  done {summary['done_frames']}")
    for row in summary["best"][:5]:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    print(f"Wrote {args.output_dir}")


if __name__ == "__main__":
    main()
