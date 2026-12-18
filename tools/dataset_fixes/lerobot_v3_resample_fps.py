"""Resample a LeRobot v3 dataset onto a new frame rate by nearest-frame sampling.

This keeps real time. A 42 Hz episode becomes the frames closest to 0, 1/21, 2/21, ...
seconds. It does not stretch the timeline the way ``lerobot_v3_refps.py`` does.

Only downsampling is supported: a higher target rate would repeat source frames. The result
is only correct if the input's ``meta/info.json`` fps is the real recording rate.

Usage:
    python tools/dataset_fixes/lerobot_v3_resample_fps.py --input DATASET --output DATASET_21HZ
"""
import argparse
import sys
from pathlib import Path

import numpy as np

# Written by LeRobot itself; callers of add_frame must not supply them.
AUTO_FEATURES = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
ROOT = Path(__file__).resolve().parents[2]


def sample_indices(num_frames, source_fps, target_fps):
    """Source frame for each output tick, including time 0 and not past the last source frame."""
    if num_frames < 1:
        raise ValueError("num_frames must be positive")
    if source_fps <= 0 or target_fps <= 0:
        raise ValueError("frame rates must be positive")
    if target_fps > source_fps:
        raise ValueError(
            f"target {target_fps:g} Hz is above source {source_fps:g} Hz; upsampling would repeat frames"
        )
    if num_frames == 1:
        return np.zeros(1, dtype=np.int64)
    last_time = (num_frames - 1) / float(source_fps)
    count = int(np.floor(last_time * float(target_fps) + 1e-9)) + 1
    times = np.arange(count, dtype=np.float64) / float(target_fps)
    indices = np.rint(times * float(source_fps)).astype(np.int64)
    return np.clip(indices, 0, num_frames - 1)


def _as_array(value):
    import torch

    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def to_hwc_uint8(image):
    """Dataset frames arrive as CHW float in [0, 1]. The writer stores HWC uint8."""
    array = _as_array(image)
    if array.ndim == 3 and array.shape[0] == 3:
        array = np.transpose(array, (1, 2, 0))
    if array.dtype != np.uint8:
        array = np.clip(np.rint(np.asarray(array, dtype=np.float32) * 255), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def user_features(info):
    return {key: value for key, value in info["features"].items() if key not in AUTO_FEATURES}


def _task_text(item):
    task = item["task"]
    if isinstance(task, str):
        return task
    text = getattr(task, "item", lambda: task)()
    return text if isinstance(text, str) else str(text)


def _frame(item, features):
    frame = {"task": _task_text(item)}
    for key, spec in features.items():
        value = _as_array(item[key])
        if spec["dtype"] in {"image", "video"}:
            value = to_hwc_uint8(value)
        else:
            value = np.asarray(value, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"])
        frame[key] = value
    return frame


def convert(args):
    sys.path.insert(0, str(ROOT / "src"))
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    source_root = Path(args.input).resolve()
    target = Path(args.output).resolve()
    if not (source_root / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"Not a LeRobot dataset: {source_root}")
    if target.exists():
        raise FileExistsError(f"Output must be a new directory: {target}")
    if args.fps <= 0 or int(args.fps) != args.fps:
        raise ValueError("--fps must be a positive integer")
    target_fps = int(args.fps)

    source = LeRobotDataset(repo_id=args.repo_id or source_root.name, root=source_root)
    info = source.meta.info
    if info.get("codebase_version") != "v3.0":
        raise ValueError(f"Expected LeRobot v3.0, got {info.get('codebase_version')}")
    source_fps = float(info["fps"])
    if target_fps > source_fps:
        raise ValueError(
            f"Source is {source_fps:g} Hz; resampling to {target_fps} Hz would repeat frames. "
            "Only downsampling is supported."
        )
    features = user_features(info)
    video_info = next((spec.get("info") for spec in features.values() if spec.get("dtype") == "video"), None)
    encoder = RGBEncoderConfig(
        vcodec="libx264", pix_fmt="yuv420p", g=2, crf=18, preset="veryfast",
    ) if video_info is not None else None

    output = LeRobotDataset.create(
        repo_id=args.repo_id or f"{source_root.name}_{target_fps}hz",
        fps=target_fps,
        features=features,
        root=target,
        robot_type=info.get("robot_type"),
        use_videos=any(spec.get("dtype") == "video" for spec in features.values()),
        streaming_encoding=encoder is not None,
        rgb_encoder=encoder,
        video_files_size_in_mb=info.get("video_files_size_in_mb"),
        data_files_size_in_mb=info.get("data_files_size_in_mb"),
    )
    episodes = source.meta.episodes
    total_in = total_out = 0
    try:
        for episode_index in range(source.meta.total_episodes):
            row = episodes[episode_index]
            start = int(row["dataset_from_index"])
            end = int(row["dataset_to_index"])
            chosen = sample_indices(end - start, source_fps, target_fps)
            for local_index in chosen:
                output.add_frame(_frame(source[start + int(local_index)], features))
            output.save_episode()
            total_in += end - start
            total_out += len(chosen)
            print(f"[{episode_index + 1}/{source.meta.total_episodes}] "
                  f"{end - start} -> {len(chosen)} frames", flush=True)
    finally:
        output.finalize()
    print(f"Wrote {target} at {target_fps} Hz ({total_in} -> {total_out} frames, source {source_fps:g} Hz)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Local LeRobot v3 dataset root")
    parser.add_argument("--output", required=True, help="New directory for the resampled dataset")
    parser.add_argument("--fps", type=float, default=21, help="Target frame rate, at most the source rate (default: 21)")
    parser.add_argument("--repo-id", help="Repo id stored in the output metadata")
    convert(parser.parse_args())


if __name__ == "__main__":
    main()
