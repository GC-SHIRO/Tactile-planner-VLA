"""Write reviewed planner phase labels back into a LeRobot v3 dataset, optionally push it to the Hub.

Input is the side-car produced by ``tools/phase_annotator`` (``<root>_phase_labels``):
``phases.yaml`` and ``phase_labels_approved.jsonl`` (one approved episode per line, schema
``planner_phase/v1``, segments ``[start, end)`` in episode frame indices).

Output is a new dataset (the source is never modified):

* episodes that are not approved are removed with ``lerobot.datasets.dataset_tools.delete_episodes``
  (``--keep-unapproved`` keeps them and labels their frames ``-1`` instead);
* every frame gets ``phase_index`` (int64, shape ``[1]``), the ``id`` of its phase in ``phases.yaml``;
* ``meta/phase_labels.json`` records the phase table, the ``phases.yaml`` hash, the new -> source episode
  map, the raw recording folder of each episode and the review record.

``task_index`` is left as it is, so the Pi05 prompt stays the dataset task.

    conda activate xtrainer-pi05
    python tools/planner/phase_labels_to_lerobot.py \
        --root ~/Gelsight/dataset_lerobot/Cup_top_1216 \
        --output ~/Gelsight/dataset_lerobot/Cup_top_1216_phases \
        --repo-id <hf-user>/cup_top_1216_phases
    # after checking the output:
    python tools/planner/phase_labels_to_lerobot.py --push --output <same> --repo-id <same> [--public]
"""

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from lerobot.datasets.compute_stats import get_feature_stats
from lerobot.datasets.dataset_tools import add_features, delete_episodes
from lerobot.datasets.lerobot_dataset import LeRobotDataset

FEATURE = "phase_index"
SCHEMA = "planner_phase/v1"
UNLABELLED = -1


def load_labels(labels_dir: Path, phases_path: Path, src: LeRobotDataset):
    phases_bytes = phases_path.read_bytes()
    phases_sha = hashlib.sha256(phases_bytes).hexdigest()
    phases_cfg = yaml.safe_load(phases_bytes)
    if phases_cfg.get("schema") != SCHEMA:
        raise SystemExit(f"{phases_path}: schema {phases_cfg.get('schema')!r} != {SCHEMA}")
    phase_ids = {p["key"]: int(p["id"]) for p in phases_cfg["phases"]}

    labels: dict[int, dict] = {}
    for n, line in enumerate((labels_dir / "phase_labels_approved.jsonl").read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        ep = int(row["dataset"]["episode"])
        where = f"jsonl line {n} (episode {ep})"
        if row.get("schema") != SCHEMA or row.get("phases_sha256") != phases_sha:
            raise SystemExit(f"{where}: schema or phases_sha256 does not match {phases_path}")
        if row.get("review", {}).get("status", "approved") != "approved" or row.get("excluded"):
            raise SystemExit(f"{where}: not an approved, non-excluded label")
        if ep in labels:
            raise SystemExit(f"{where}: duplicate episode")
        if ep >= src.meta.total_episodes:
            raise SystemExit(f"{where}: dataset has {src.meta.total_episodes} episodes")
        length = int(src.meta.episodes[ep]["length"])
        if int(row["dataset"]["length"]) != length or float(row["dataset"]["fps"]) != float(src.meta.fps):
            raise SystemExit(f"{where}: length/fps {row['dataset']['length']}/{row['dataset']['fps']} "
                             f"!= dataset {length}/{src.meta.fps}")
        per_frame = np.full(length, UNLABELLED, dtype=np.int64)
        cursor = 0
        for seg in row["segments"]:
            start, end, key = int(seg["start"]), int(seg["end"]), seg["phase"]
            if start != cursor or end <= start or key not in phase_ids:
                raise SystemExit(f"{where}: bad segment {seg} (expected start {cursor})")
            per_frame[start:end] = phase_ids[key]
            cursor = end
        if cursor != length:
            raise SystemExit(f"{where}: segments end at {cursor}, episode has {length} frames")
        labels[ep] = {"frames": per_frame, "review": row.get("review"), "origin": row.get("origin")}
    if not labels:
        raise SystemExit("no approved labels")
    return phases_cfg, phases_sha, labels


def frame_values(dataset: LeRobotDataset, per_episode: dict[int, np.ndarray]) -> np.ndarray:
    """Values in the exact row order ``add_features`` walks: sorted data parquet files, rows as stored."""
    out = []
    for path in sorted((dataset.root / "data").glob("*/*.parquet")):
        df = pd.read_parquet(path, columns=["episode_index", "frame_index"])
        for ep, frame in zip(df["episode_index"].to_numpy(), df["frame_index"].to_numpy(), strict=True):
            out.append(per_episode[int(ep)][int(frame)])
    values = np.asarray(out, dtype=np.int64)
    if len(values) != dataset.meta.total_frames:
        raise SystemExit(f"{len(values)} data rows != total_frames {dataset.meta.total_frames}")
    return values


def build(args) -> None:
    root, output = args.root.expanduser(), args.output.expanduser()
    labels_dir = (args.labels or root.with_name(root.name + "_phase_labels")).expanduser()
    if output.exists():
        raise SystemExit(f"{output} already exists; remove it or choose another --output")
    src = LeRobotDataset(args.repo_id, root=root)
    if FEATURE in src.meta.features:
        raise SystemExit(f"{root} already has '{FEATURE}'")
    phases_cfg, phases_sha, labels = load_labels(labels_dir, args.phases or labels_dir / "phases.yaml", src)
    unapproved = sorted(set(range(src.meta.total_episodes)) - labels.keys())
    print(f"{len(labels)} approved, unapproved episodes: {unapproved}")

    tmp = output.with_name(output.name + ".tmp_deleted")
    if tmp.exists():
        shutil.rmtree(tmp)
    if unapproved and not args.keep_unapproved:
        kept = [e for e in range(src.meta.total_episodes) if e not in unapproved]
        base = delete_episodes(src, unapproved, output_dir=tmp, repo_id=args.repo_id)
    else:
        kept = list(range(src.meta.total_episodes))
        base = src
    episode_map = dict(enumerate(kept))  # new index -> source index
    per_episode = {
        new: labels[old]["frames"] if old in labels else np.full(int(src.meta.episodes[old]["length"]), UNLABELLED)
        for new, old in episode_map.items()
    }
    values = frame_values(base, per_episode)
    out = add_features(
        base,
        {FEATURE: (values, {"dtype": "int64", "shape": [1], "names": None})},
        output_dir=output,
        repo_id=args.repo_id,
    )
    if base is not src:
        shutil.rmtree(tmp)

    stats_path = output / "meta/stats.json"
    stats = json.loads(stats_path.read_text())
    labelled = values[values != UNLABELLED].reshape(-1, 1)
    stats[FEATURE] = {k: np.asarray(v).tolist() for k, v in get_feature_stats(labelled, axis=0, keepdims=False).items()}
    stats_path.write_text(json.dumps(stats, indent=4))

    sources = {}
    src_json = root / "xtrainer_sources.json"
    if src_json.exists():
        sources = {int(e["episode_index"]): e for e in json.loads(src_json.read_text())["episodes"]}
    meta = {
        "schema": "phase_labels_lerobot/v1",
        "feature": FEATURE,
        "unlabelled_value": UNLABELLED,
        "label_schema": SCHEMA,
        "phases_sha256": phases_sha,
        "phases": phases_cfg,
        "source_dataset": str(root),
        "source_labels": str(labels_dir),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "removed_source_episodes": [] if args.keep_unapproved else unapproved,
        "episodes": [
            {
                "episode_index": new,
                "source_episode_index": old,
                "raw_dir": sources.get(old, {}).get("raw_dir"),
                "review": labels.get(old, {}).get("review"),
                "origin": labels.get(old, {}).get("origin"),
            }
            for new, old in episode_map.items()
        ],
    }
    (output / "meta/phase_labels.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    verify(output, args.repo_id, labels, episode_map)


def verify(output: Path, repo_id: str, labels: dict[int, dict], episode_map: dict[int, int]) -> None:
    ds = LeRobotDataset(repo_id, root=output)
    data = pd.concat(
        pd.read_parquet(p, columns=["episode_index", "frame_index", FEATURE])
        for p in sorted((output / "data").glob("*/*.parquet"))
    )
    if len(data) != ds.meta.total_frames:
        raise SystemExit("row count mismatch after writing")
    for ep, group in data.groupby("episode_index"):
        old = episode_map[int(ep)]
        got = group.sort_values("frame_index")[FEATURE].to_numpy()
        if old in labels and not np.array_equal(got, labels[old]["frames"]):
            raise SystemExit(f"episode {ep} (source {old}): phase_index differs from the labels")
    sample = ds[len(ds) // 2]
    counts = data[FEATURE].value_counts().sort_index().to_dict()
    print(f"OK {output}: {ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames, fps {ds.meta.fps}, "
          f"{FEATURE} counts {counts}, sample keys {sorted(k for k in sample if not k.startswith('observation.images'))}")


def push(args) -> None:
    output = args.output.expanduser()
    ds = LeRobotDataset(args.repo_id, root=output)
    ds.push_to_hub(private=not args.public, tags=["xtrainer", "gelsight", "planner-phase"])
    print(f"pushed {output} -> https://huggingface.co/datasets/{args.repo_id} ({'public' if args.public else 'private'})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, help="source LeRobot v3 dataset (read only)")
    parser.add_argument("--labels", type=Path, help="phase label dir (default: <root>_phase_labels)")
    parser.add_argument("--phases", type=Path, help="phases.yaml (default: <labels>/phases.yaml)")
    parser.add_argument("--output", type=Path, required=True, help="new dataset directory")
    parser.add_argument("--repo-id", required=True, help="dataset id, e.g. <hf-user>/cup_top_1216_phases")
    parser.add_argument("--keep-unapproved", action="store_true", help="keep unapproved episodes, phase_index=-1")
    parser.add_argument("--push", action="store_true", help="upload an already written --output to the Hub")
    parser.add_argument("--public", action="store_true", help="with --push: make the Hub repo public")
    args = parser.parse_args()
    if args.push:
        push(args)
    elif args.root is None:
        parser.error("--root is required unless --push")
    else:
        build(args)


if __name__ == "__main__":
    main()
