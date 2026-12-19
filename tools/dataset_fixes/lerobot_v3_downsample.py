"""Downsample a LeRobot v3 video dataset in time: keep every N-th frame of each episode (default 42 -> 21 Hz).

The source is read only. A new dataset is written with ``LeRobotDataset.create`` / ``add_frame``:

* frames with ``frame_index % factor == 0`` are kept, per episode, so every episode starts at its
  original frame 0; ``fps`` becomes ``source_fps / factor`` and timestamps are ``k / new_fps``;
* every numeric feature (state, action, ``phase_index``, ...) and the task string are taken from the
  kept rows; videos are decoded sequentially and re-encoded (default h264 crf 18, like the converter);
* if a video stream ends early in an episode (e.g. a missing last frame), the episode is cut to the
  frames every stream has, and the cut is recorded; a missing frame in the middle is an error;
* ``meta/phase_labels.json`` and ``xtrainer_sources.json`` are copied, with the resampling recorded.

    conda activate xtrainer-pi05
    python tools/dataset_fixes/lerobot_v3_downsample.py \
        --root ~/Gelsight/dataset_lerobot/Cup_top_1216_phases \
        --output ~/Gelsight/dataset_lerobot/Cup_top_1216_phases_21hz \
        --repo-id ShiroAkiyama/cup_top_1216_phases_21hz
    # quick check on 2 episodes: add --limit 2 --output /tmp/ds_test
"""

import argparse
import glob
import json
import shutil
import tempfile
import time
from pathlib import Path

import av
import numpy as np
import pandas as pd

AUTO = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def episode_frames(path: Path, t0: float, fps: float, length: int, factor: int):
    """Yield (frame_index, HWC uint8) for the kept frames of one episode, in order."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        container.seek(int(max(t0 - 0.5, 0) / stream.time_base), stream=stream, backward=True)
        last = -1
        for frame in container.decode(stream):
            k = int(round((float(frame.pts * stream.time_base) - t0) * fps))
            if k < 0 or k == last:
                continue
            if k >= length:
                return
            last = k
            if k % factor == 0:
                yield k, frame.to_ndarray(format="rgb24")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="source LeRobot v3 dataset (read only)")
    parser.add_argument("--output", type=Path, required=True, help="new dataset directory")
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--factor", type=int, default=2, help="keep every N-th frame (42 Hz / 2 = 21 Hz)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N episodes (for a quick check)")
    parser.add_argument("--episodes", type=int, nargs="*", help="only these source episodes (for a quick check)")
    parser.add_argument("--vcodec", default="h264")
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", default="veryfast")
    parser.add_argument("--encoder-threads", type=int, default=4)
    args = parser.parse_args()

    from lerobot.configs import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root, target = args.root.expanduser().resolve(), args.output.expanduser().resolve()
    if target.exists():
        raise SystemExit(f"{target} already exists")
    if args.factor < 2:
        raise SystemExit("--factor must be >= 2")
    info = json.loads((root / "meta/info.json").read_text())
    src_fps = float(info["fps"])
    new_fps = src_fps / args.factor
    if new_fps != int(new_fps):
        raise SystemExit(f"{src_fps} / {args.factor} is not an integer fps")
    new_fps = int(new_fps)

    feats = info["features"]
    video_keys = [k for k, v in feats.items() if v["dtype"] == "video"]
    value_keys = [k for k, v in feats.items() if k not in AUTO and v["dtype"] not in ("video", "image")]
    features = {}
    for k in video_keys:
        features[k] = {"dtype": "video", "shape": tuple(feats[k]["shape"]), "names": feats[k]["names"]}
    for k in value_keys:
        features[k] = {"dtype": feats[k]["dtype"], "shape": tuple(feats[k]["shape"]), "names": feats[k]["names"]}

    tasks = pd.read_parquet(root / "meta/tasks.parquet")
    task_text = {int(r["task_index"]): str(t) for t, r in tasks.iterrows()}
    eps = pd.concat(pd.read_parquet(p) for p in sorted(glob.glob(str(root / "meta/episodes/*/*.parquet"))))
    eps = eps.sort_values("episode_index").reset_index(drop=True)
    data = pd.concat(pd.read_parquet(p) for p in sorted(glob.glob(str(root / "data/*/*.parquet"))))
    if args.episodes:
        eps = eps[eps.episode_index.isin(args.episodes)].reset_index(drop=True)
    if args.limit:
        eps = eps.head(args.limit)
    selected = eps["episode_index"].astype(int).tolist()
    print(f"{len(eps)} episodes, {src_fps:g} Hz -> {new_fps} Hz, videos {video_keys}, values {value_keys}", flush=True)

    target.parent.mkdir(parents=True, exist_ok=True)
    cuts, t_start = [], time.time()
    with tempfile.TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as tmp:
        staging = Path(tmp) / "dataset"
        ds = LeRobotDataset.create(
            repo_id=args.repo_id, root=staging, fps=new_fps, robot_type=info.get("robot_type"),
            features=features, use_videos=True, streaming_encoding=True,
            rgb_encoder=RGBEncoderConfig(vcodec=args.vcodec, crf=args.crf, preset=args.preset),
            encoder_threads=args.encoder_threads,
        )  # fmt: skip
        try:
            for _, ep in eps.iterrows():
                e, n = int(ep["episode_index"]), int(ep["length"])
                rows = data[data.episode_index == e].sort_values("frame_index").set_index("frame_index")
                if len(rows) != n or rows.index[0] != 0 or rows.index[-1] != n - 1:
                    raise SystemExit(f"episode {e}: data rows do not cover 0..{n - 1}")
                streams = {}
                for k in video_keys:
                    path = root / info["video_path"].format(
                        video_key=k, chunk_index=int(ep[f"videos/{k}/chunk_index"]),
                        file_index=int(ep[f"videos/{k}/file_index"]),
                    )  # fmt: skip
                    streams[k] = episode_frames(path, float(ep[f"videos/{k}/from_timestamp"]), src_fps, n, args.factor)
                kept = 0
                for expected in range(0, n, args.factor):
                    frame = {}
                    ended = []
                    for k, gen in streams.items():
                        got = next(gen, None)
                        if got is None:
                            ended.append(k)
                            continue
                        if got[0] != expected:
                            raise SystemExit(f"episode {e} {k}: expected frame {expected}, got {got[0]}")
                        frame[k] = got[1]
                    if ended:
                        cuts.append({"episode_index": e, "source_frame": expected, "streams": ended})
                        print(f"  episode {e}: {ended} end before source frame {expected}; cut there", flush=True)
                        break
                    row = rows.loc[expected]
                    for k in value_keys:
                        frame[k] = np.asarray(row[k], dtype=features[k]["dtype"]).reshape(features[k]["shape"])
                    frame["task"] = task_text[int(row["task_index"])]
                    ds.add_frame(frame)
                    kept += 1
                for gen in streams.values():
                    gen.close()
                ds.save_episode()
                done = selected.index(e) + 1
                print(f"[{done}/{len(selected)}] episode {e}: {n} -> {kept} frames ({time.time() - t_start:.0f} s)",
                      flush=True)  # fmt: skip
        except BaseException:
            ds.clear_episode_buffer()
            raise
        finally:
            ds.finalize()

        resample = {"source": str(root), "source_fps": src_fps, "fps": new_fps, "factor": args.factor,
                    "kept": f"frame_index % {args.factor} == 0 per episode", "cuts": cuts}
        phase_json = root / "meta/phase_labels.json"
        if phase_json.exists():
            meta = json.loads(phase_json.read_text(encoding="utf-8"))
            meta["resample"] = resample
            meta["episodes"] = [
                dict(m, episode_index=new) for new, m in enumerate(m for m in meta["episodes"] if m["episode_index"] in selected)
            ]
            (staging / "meta/phase_labels.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        sources = root / "xtrainer_sources.json"
        if sources.exists():
            shutil.copy2(sources, staging / "xtrainer_sources.json")
        (staging / "meta/resample.json").write_text(json.dumps(resample, indent=2), encoding="utf-8")
        staging.rename(target)

    out = LeRobotDataset(args.repo_id, root=target)
    print(f"OK {target}: {out.meta.total_episodes} episodes, {out.meta.total_frames} frames, fps {out.meta.fps}, "
          f"cuts {len(cuts)}, {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
