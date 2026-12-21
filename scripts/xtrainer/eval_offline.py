#!/usr/bin/env python
"""Offline action error and touch ablation of a Pi05 checkpoint on held-out episodes.

Runs the full action prediction on sampled frames through the serving adapter (PI05XTrainerPolicy: LoRA,
bundle sha256 checks) and compares the predicted chunk with the recorded one in physical units (rad;
gripper 0..1). A touch checkpoint is run once per condition, with everything but the touch window unchanged:

    own    the recorded window
    zero   an all-zero window. No real frame looks like this (Z is about 2.4 without contact), so a change
           shows that the model reads touch, not that it reads it correctly
    swap   a window from another held-out episode with the same gripper state (closed / open), any phase
    flip   a window from another held-out episode with the opposite phase_index label (closed gripper):
           stop_prob should follow the touch window if the stop decision uses touch

The denoising noise is fixed per (seed, episode, frame), so conditions and checkpoints differ only in what
is being compared. ``hold`` (repeat the current state) is a reference without any model. The printed tables
show joint 6 and the gripper (joints 1 to 5 were locked during recording); errors.csv has every joint.

    python scripts/xtrainer/eval_offline.py --checkpoint outputs/train/pi05_touch_stop/checkpoints/last/pretrained_model \\
        --dataset-root ~/Gelsight/dataset_lerobot/Cup_top_1216_phases_21hz_v3_tactile --output-dir outputs/eval_offline/touch
    python scripts/xtrainer/eval_offline.py --predictions outputs/eval_offline/touch/predictions.npz --horizons 32 \\
        --output-dir outputs/eval_offline/touch_h32
    python scripts/xtrainer/eval_offline.py --compare outputs/eval_offline/touch outputs/eval_offline/no_touch
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.xtrainer.eval_stop_head import GRIPPER_INDEX, LABEL_KEY, heldout_episodes, ints, roc_auc  # noqa: E402

TACTILE_KEY = "observation.tactile.gelsight"
CONDITIONS = ("own", "zero", "swap", "flip")
DEFAULT_HORIZONS = (8, 16, 50)
SEGMENTS = ("all", "continue", "done", "continue_closed", "continue_open")
DIMS = tuple(f"joint{i}" for i in range(1, 7)) + ("gripper",)
JOINT6 = 5


# ---------------------------------------------------------------- frame and window selection


def sample_rows(labels, frames, stride: int, done_stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows to evaluate and their weights (frames each row stands for); done frames are rare, so denser."""
    step = np.where(np.asarray(labels) == 1, done_stride, stride)
    rows = np.flatnonzero(np.asarray(frames) % step == 0)
    return rows, step[rows].astype(np.float64)


def frame_seed(seed: int, episode: int, frame: int) -> int:
    return (int(seed) << 44) + (int(episode) << 24) + int(frame)


def tactile_window(signal, episodes, row: int, window: int) -> np.ndarray:
    """The last ``window`` frames ending at ``row``, the episode's first frame repeated before its start."""
    start = int(np.searchsorted(episodes, episodes[row]))  # rows are sorted by episode
    return signal[np.clip(np.arange(row - window + 1, row + 1), start, None)]


def pick_donors(condition: str, rows, episodes, frames, labels, closed, seed: int) -> np.ndarray:
    """Row whose touch window replaces that of each evaluated row (always from another episode)."""
    donors = []
    for row in rows:
        pool = episodes != episodes[row]
        if condition == "swap":
            pool = pool & (closed == closed[row])
        elif condition == "flip":
            pool = pool & closed & (labels == (0 if labels[row] == 1 else 1))
        else:
            raise ValueError(f"{condition} has no donor window")
        candidates = np.flatnonzero(pool)
        if not len(candidates):
            raise ValueError(f"No donor window for condition {condition!r} (episode {episodes[row]}, "
                             f"frame {frames[row]}): it needs at least two suitable episodes")
        rng = np.random.default_rng([CONDITIONS.index(condition), seed, int(episodes[row]), int(frames[row])])
        donors.append(rng.choice(candidates))
    return np.asarray(donors, dtype=np.int64)


# ---------------------------------------------------------------- metrics (no model needed)


def conditions_of(data: dict) -> list[str]:
    return [c for c in CONDITIONS if f"pred_{c}" in data]


def segment_mask(data: dict, segment: str) -> np.ndarray:
    labels, closed = data["labels"], data["closed"].astype(bool)
    return {"all": np.ones(len(labels), bool), "continue": labels == 0, "done": labels == 1,
            "continue_closed": (labels == 0) & closed, "continue_open": (labels == 0) & ~closed}[segment]


def weighted_mae(difference, valid, weight) -> np.ndarray:
    """Mean ``|difference|`` ``[N,H,D]`` per dimension over the valid (not padded) steps."""
    w = valid * weight[:, None]
    return (np.abs(difference) * w[..., None]).sum((0, 1)) / w.sum()  # step 0 is never padded: w.sum() > 0


def error_rows(data: dict, horizons) -> list[dict]:
    """Action error per condition, segment and horizon.

    ``change_*`` is the mean change of the prediction against ``own``; ``episodes_worse_*`` counts the
    episodes whose error is larger than with ``own``.
    """
    predictions = {c: data[f"pred_{c}"] for c in conditions_of(data)}
    chunk = data["target"].shape[1]
    predictions["hold"] = np.repeat(data["state"][:, None], chunk, axis=1)
    rows = []
    for horizon in sorted({min(h, chunk) for h in horizons}):
        valid = ~data["pad"][:, :horizon].astype(bool)

        def mae(values, reference, selected, valid=valid, horizon=horizon):
            return weighted_mae(values[selected, :horizon] - reference[selected, :horizon], valid[selected],
                                data["weight"][selected])

        for segment in SEGMENTS:
            mask = segment_mask(data, segment)
            if not mask.any():
                continue
            per_episode = [mask & (data["episode"] == e) for e in np.unique(data["episode"][mask])]
            for name, prediction in predictions.items():
                error = mae(prediction, data["target"], mask)
                row = {"condition": name, "segment": segment, "horizon": horizon, "frames": int(mask.sum()),
                       "joints_mae": float(error[:6].mean()),
                       **{f"{dim}_mae": float(error[i]) for i, dim in enumerate(DIMS)},
                       "change_joint6": None, "change_gripper": None,
                       "episodes_worse_joint6": None, "episodes_worse_gripper": None, "episodes": len(per_episode)}
                if name not in ("own", "hold"):
                    own = predictions["own"]
                    change = mae(prediction, own, mask)
                    worse = np.array([mae(prediction, data["target"], m) > mae(own, data["target"], m)
                                      for m in per_episode])
                    row.update(change_joint6=float(change[JOINT6]), change_gripper=float(change[GRIPPER_INDEX]),
                               episodes_worse_joint6=int(worse[:, JOINT6].sum()),
                               episodes_worse_gripper=int(worse[:, GRIPPER_INDEX].sum()))
                rows.append(row)
    return rows


def stop_rows(data: dict) -> list[dict]:
    """stop_prob per condition: AUC, mean on continue / done frames, mean change against ``own``."""
    labels = data["labels"]

    def mean(values, label):
        selected = labels == label
        return float(values[selected].mean()) if selected.any() else None

    rows = []
    for name in conditions_of(data):
        if f"stop_{name}" not in data:
            continue
        probs = data[f"stop_{name}"]
        change = np.abs(probs - data["stop_own"])
        rows.append({"condition": name, "auc": roc_auc(labels, probs),
                     "stop_prob_continue": mean(probs, 0), "stop_prob_done": mean(probs, 1),
                     "change_continue": mean(change, 0), "change_done": mean(change, 1)})
    return rows


def format_table(rows: list[dict], columns) -> str:
    def cell(value):
        return "-" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    return "\n".join(lines + ["| " + " | ".join(cell(row[c]) for c in columns) + " |" for row in rows])


def compare(directories: list[Path], horizons) -> str:
    """``own`` errors of several checkpoints on identical frames; episode counts are against the first one."""
    runs = [load_predictions(Path(d) / "predictions.npz") for d in directories]
    first = runs[0]
    for directory, run in zip(directories[1:], runs[1:], strict=True):
        for key in ("episode", "frame", "target", "pad", "weight", "seed"):
            if not np.array_equal(first[key], run[key]):
                raise ValueError(f"{directory} and {directories[0]} differ in {key!r}: evaluate both checkpoints "
                                 "with the same dataset, --episodes, --stride, --done-stride and --seed")
    shared = {k: v for k, v in first.items() if not k.startswith(("pred_", "stop_"))}
    rows = []
    for index, (directory, run) in enumerate(zip(directories, runs, strict=True)):
        # Same arithmetic as the ablation: the first run is "own", this run takes the place of a condition.
        pair = shared | {"pred_own": first["pred_own"]} | ({"pred_swap": run["pred_own"]} if index else {})
        rows += [{"run": str(directory), **row} for row in error_rows(pair, horizons)
                 if row["condition"] == ("swap" if index else "own")]
    rows.sort(key=lambda r: (r["horizon"], SEGMENTS.index(r["segment"])))  # stable: runs keep their order
    text = format_table(rows, ("segment", "horizon", "run", "frames", "joint6_mae", "gripper_mae",
                               "episodes_worse_joint6", "episodes_worse_gripper", "episodes"))
    stops = [{"run": str(d), **row} for d, run in zip(directories, runs, strict=True)
             for row in stop_rows(run) if row["condition"] == "own"]
    if stops:
        text += "\n\n" + format_table(stops, ("run", "auc", "stop_prob_continue", "stop_prob_done"))
    return text


# ---------------------------------------------------------------- model replay


def predict(adapter, inputs: dict, noise) -> tuple[np.ndarray, np.ndarray | None]:
    """Physical-unit chunks ``[B,chunk,7]`` and stop_prob ``[B]`` (None without the stop head)."""
    import torch

    stop = None
    with torch.no_grad():
        batch = adapter.preprocessor(dict(inputs))
        if adapter.stop_head:
            actions, stop = adapter.policy.predict_action_chunk_with_stop(batch, noise=noise)
            stop = stop.float().cpu().numpy()
        else:
            actions = adapter.policy.predict_action_chunk(batch, noise=noise)
        actions = adapter.postprocessor(actions).float().cpu().numpy()
    if not np.isfinite(actions).all() or (stop is not None and not np.isfinite(stop).all()):
        raise ValueError("The checkpoint returned non-finite predictions")
    return actions, stop


def compute_predictions(args, selected: list[int]) -> dict:
    import torch
    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps

    from deploy.xtrainer.pi05_policy import PI05XTrainerPolicy

    root = Path(args.dataset_root).expanduser().resolve()
    meta = LeRobotDatasetMetadata(args.repo_id, root=root)
    if LABEL_KEY not in meta.features:
        raise ValueError(f"{root} has no {LABEL_KEY} labels")
    adapter = PI05XTrainerPolicy(args.checkpoint, args.device, actions_per_chunk=1, base_model=args.base_model,
                                 tactile_bundle=args.tactile_bundle)
    config = adapter.policy.config
    if not config.use_tactile and args.conditions not in (None, ["own"]):
        raise ValueError("The checkpoint was trained without touch: only the 'own' condition applies")
    conditions = args.conditions or (list(CONDITIONS) if config.use_tactile else ["own"])
    dataset = LeRobotDataset(args.repo_id, root=root, episodes=selected,
                             delta_timestamps=resolve_delta_timestamps(config, meta))

    columns = ["episode_index", "frame_index", LABEL_KEY, "observation.state"]
    table = dataset.hf_dataset.select_columns(columns + ([TACTILE_KEY] if config.use_tactile else []))
    table = table.with_format("numpy")[:]
    episodes, frames, labels = (np.asarray(table[k]).reshape(-1) for k in columns[:3])
    closed = np.asarray(table["observation.state"])[:, GRIPPER_INDEX] < args.grasp_threshold
    rows, weight = sample_rows(labels, frames, args.stride, args.done_stride)
    signal = np.asarray(table[TACTILE_KEY], dtype=np.float32) if config.use_tactile else None
    donors = {c: pick_donors(c, rows, episodes, frames, labels, closed, args.seed)
              for c in conditions if c in ("swap", "flip")}

    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, rows.tolist()), shuffle=False,
                                         batch_size=args.batch_size, num_workers=args.num_workers)
    keep = set(config.input_features) | {"task"}
    store: dict[str, list] = {}
    position = 0
    for batch in loader:
        chosen = rows[position:position + len(batch["episode_index"])]
        if ((batch["episode_index"].reshape(-1).numpy() != episodes[chosen]).any()
                or (batch["frame_index"].reshape(-1).numpy() != frames[chosen]).any()):
            raise RuntimeError("Dataset rows do not match the frame table")
        noise = torch.stack([
            torch.randn(config.chunk_size, config.max_action_dim,
                        generator=torch.Generator().manual_seed(frame_seed(args.seed, episodes[r], frames[r])))
            for r in chosen]).to(config.device)
        inputs = {key: value for key, value in batch.items() if key in keep}
        for condition in conditions:
            if config.use_tactile:
                own = batch[TACTILE_KEY].numpy()
                source = donors[condition][position:position + len(chosen)] if condition in donors else chosen
                window = np.stack([tactile_window(signal, episodes, r, config.tactile_window) for r in source])
                if condition == "own" and not np.array_equal(window, own):
                    raise RuntimeError("Rebuilt touch windows differ from the dataset's own windows")
                inputs[TACTILE_KEY] = torch.from_numpy(np.zeros_like(window) if condition == "zero" else window)
            actions, stop = predict(adapter, inputs, noise)
            store.setdefault(f"pred_{condition}", []).append(actions)
            if stop is not None:
                store.setdefault(f"stop_{condition}", []).append(stop)
        for name, key in (("target", "action"), ("pad", "action_is_pad"), ("state", "observation.state")):
            store.setdefault(name, []).append(batch[key].numpy())
        position += len(chosen)
        print(f"\r{position}/{len(rows)} frames x {len(conditions)} conditions", end="", flush=True)
    print()
    data = {key: np.concatenate(parts) for key, parts in store.items()}
    data.update(episode=episodes[rows], frame=frames[rows], labels=labels[rows], closed=closed[rows],
                weight=weight, seed=np.asarray(args.seed))
    for condition, donor in donors.items():
        data[f"donor_{condition}"] = np.stack([episodes[donor], frames[donor]], axis=1)
    return data


def load_predictions(path: Path) -> dict:
    with np.load(path) as data:
        return {name: data[name] for name in data.files}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, help="Fine-tuned checkpoint (pretrained_model directory)")
    parser.add_argument("--dataset-root", help="LeRobot dataset with phase_index labels")
    parser.add_argument("--repo-id", default="xtrainer/pi05")
    parser.add_argument("--episodes", help="Held-out episodes, e.g. '3,17,40-42' (default: the checkpoint's "
                                           "dataset.exclude_episodes)")
    parser.add_argument("--predictions", type=Path, help="Reuse a predictions.npz instead of running the model")
    parser.add_argument("--compare", type=Path, nargs="+", help="Compare earlier output directories (same frames)")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--base-model", help="Pi05 base for a LoRA checkpoint")
    parser.add_argument("--tactile-bundle")
    parser.add_argument("--conditions", type=lambda text: [v.strip() for v in text.split(",") if v.strip()],
                        help=f"Subset of {','.join(CONDITIONS)} (default: all with touch, else own)")
    parser.add_argument("--stride", type=int, default=5, help="Evaluate every N-th continue frame")
    parser.add_argument("--done-stride", type=int, default=1, help="Evaluate every N-th done frame")
    parser.add_argument("--horizons", type=ints, default=list(DEFAULT_HORIZONS),
                        help="Leading action steps to score (the robot executes only the first ones)")
    parser.add_argument("--seed", type=int, default=0, help="Denoising noise and donor windows")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--grasp-threshold", type=float, default=0.8, help="Gripper state below this is closed")
    args = parser.parse_args(argv)
    if not args.horizons or min(args.horizons) < 1 or args.stride < 1 or args.done_stride < 1 or args.seed < 0:
        parser.error("--horizons, --stride and --done-stride must be positive, --seed nonnegative")

    if args.compare:
        print(compare(args.compare, args.horizons))
        return
    if args.output_dir is None:
        parser.error("--output-dir is required")
    if args.predictions:
        data = load_predictions(args.predictions)
    else:
        if args.checkpoint is None or args.dataset_root is None:
            parser.error("--checkpoint and --dataset-root are required (or --predictions)")
        if args.conditions is not None:
            if not set(args.conditions) <= set(CONDITIONS) or "own" not in args.conditions:
                parser.error(f"--conditions must include 'own' and come from {','.join(CONDITIONS)}")
            args.conditions = [c for c in CONDITIONS if c in args.conditions]
        from scripts.xtrainer.train_pi05 import parse_episode_list

        selected = parse_episode_list(args.episodes) if args.episodes else heldout_episodes(args.checkpoint)
        if not selected:
            parser.error("the checkpoint records no held-out episodes (train_pi05.py --holdout-episodes); "
                         "pass --episodes, knowing that episodes seen in training give optimistic numbers")
        data = compute_predictions(args, selected)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.predictions:
        np.savez_compressed(args.output_dir / "predictions.npz", **data)
    errors, stops = error_rows(data, args.horizons), stop_rows(data)
    with (args.output_dir / "errors.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(errors[0]))
        writer.writeheader()
        writer.writerows(errors)
    summary = {"checkpoint": str(args.checkpoint) if args.checkpoint else None,
               "predictions": str(args.predictions) if args.predictions else None,
               "episodes": np.unique(data["episode"]).tolist(), "frames": int(len(data["frame"])),
               "done_frames": int((data["labels"] == 1).sum()), "seed": int(data["seed"]),
               "conditions": conditions_of(data), "errors": errors, "stop": stops}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    scored = sorted({row["horizon"] for row in errors})
    shown = next((h for h in scored if h >= 16), scored[-1])  # the others are in errors.csv
    print(format_table([row for row in errors if row["horizon"] == shown],
                       ("segment", "condition", "horizon", "frames", "joint6_mae", "gripper_mae", "change_joint6",
                        "change_gripper", "episodes_worse_joint6", "episodes_worse_gripper", "episodes")))
    if stops:
        print("\n" + format_table(stops, list(stops[0])))
    print(f"\nWrote {args.output_dir}")


if __name__ == "__main__":
    main()
