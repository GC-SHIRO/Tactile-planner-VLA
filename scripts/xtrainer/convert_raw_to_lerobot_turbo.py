#!/usr/bin/env python
"""Convert X-Trainer raw recordings to v3 using parallel reads and in-memory video encoding.

Same layouts, options and output as ``convert_raw_to_lerobot.py`` (see its docstring), videos only. With
``--tactile`` the GelSight values of each episode are computed in a process pool ahead of the frames.
"""
import argparse
import multiprocessing
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.xtrainer.convert_raw_to_lerobot import (  # noqa: E402
    CAMERAS, JOINT_NAMES, TACTILE_KEY, add_common_arguments, build_features, check_frame, episode_tactile,
    load_contract, options, read_frame, scan, write_sources)

__all__ = ["CAMERAS", "JOINT_NAMES", "convert", "parse_args"]


def ordered_frames(pool, episode, observations, task, prefetch, layout):
    """Bound decoded frames in memory while yielding the original numeric order."""
    observations = iter(observations)
    pending = deque()
    try:
        for _ in range(prefetch):
            path = next(observations, None)
            if path is None:
                break
            pending.append(pool.submit(read_frame, episode, path, task, layout))
        while pending:
            yield pending.popleft().result()
            path = next(observations, None)
            if path is not None:
                pending.append(pool.submit(read_frame, episode, path, task, layout))
    finally:
        for future in pending:
            future.cancel()


def convert(args):
    opts = options(args)
    source, target = Path(args.raw_root).expanduser().resolve(), Path(args.output).expanduser().resolve()
    if not source.is_dir():
        raise NotADirectoryError(source)
    if source == target or source in target.parents or target in source.parents:
        raise ValueError("Output must be separate from the raw source, not its parent or child")
    if target.exists():
        raise FileExistsError(f"Output must be a new directory: {target}")
    if min(args.fps, args.workers, args.prefetch, args.encoder_threads, args.encoder_queue_size,
           args.tactile_workers) <= 0:
        raise ValueError("fps, workers, prefetch, encoder limits and tactile workers must be positive")
    if not args.task.strip() or not 0 <= args.crf <= 51:
        raise ValueError("task must be non-empty and crf must be between 0 and 51")
    layout, episodes = scan(source, opts)
    contract = load_contract(opts) if opts.tactile else None

    from lerobot.configs import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    target.parent.mkdir(parents=True, exist_ok=True)
    # spawn: forking after LeRobot / reader threads started can deadlock the children
    tactile_pool = (ProcessPoolExecutor(args.tactile_workers, mp_context=multiprocessing.get_context("spawn"))
                    if opts.tactile else None)
    try:
        tactile_jobs = [tactile_pool.submit(episode_tactile, episode, observations, layout.gelsight_dir, contract)
                        for episode, observations in episodes] if tactile_pool else None
        with tempfile.TemporaryDirectory(prefix=".xtrainer-turbo-", dir=target.parent) as temporary:
            staging = Path(temporary) / "dataset"
            dataset = None
            features = None
            try:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    for index, (episode, observations) in enumerate(episodes):
                        tactile = tactile_jobs[index].result() if tactile_jobs else None
                        frames = ordered_frames(pool, episode, observations, args.task, args.prefetch, layout)
                        for t, frame in enumerate(frames):
                            if tactile is not None:
                                frame[TACTILE_KEY] = tactile[t]
                            if dataset is None:
                                features = build_features(layout, frame, video=True, tactile=opts.tactile)
                                dataset = LeRobotDataset.create(
                                    repo_id=args.repo_id, root=staging, fps=args.fps, robot_type=layout.robot_type,
                                    features=features, use_videos=True, streaming_encoding=True,
                                    rgb_encoder=RGBEncoderConfig(vcodec=args.vcodec, crf=args.crf, preset=args.preset),
                                    encoder_threads=args.encoder_threads,
                                    encoder_queue_maxsize=args.encoder_queue_size)
                            check_frame(frame, features, f"{episode.name} frame {observations[t].stem}")
                            dataset.add_frame(frame)
                        dataset.save_episode()
                        print(f"[{index + 1}/{len(episodes)}] {episode.name}: {len(observations)} frames",
                              flush=True)
            except BaseException:
                if dataset is not None:
                    dataset.clear_episode_buffer()
                raise
            finally:
                if dataset is not None:
                    dataset.finalize()
            write_sources(staging, source, layout, opts, args.fps, args.task, episodes)
            staging.rename(target)
    finally:
        if tactile_pool is not None:
            tactile_pool.shutdown(cancel_futures=True)
    print(f"Created LeRobot v3 dataset: {target} ({len(episodes)} {layout.name} episodes)")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--workers", type=int, default=4, help="Parallel raw frame reader threads")
    parser.add_argument("--prefetch", type=int, default=16, help="Maximum pending decoded frames (all cameras each)")
    parser.add_argument("--encoder-threads", type=int, default=2)
    parser.add_argument("--encoder-queue-size", type=int, default=16)
    parser.add_argument("--tactile-workers", type=int, default=4, help="Processes computing GelSight values")
    parser.add_argument("--vcodec", default="h264",
                        help="LeRobot codec name (h264 as in the standard dataset; libsvtav1 is smaller but slower)")
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", default="fast", choices=["ultrafast", "superfast", "veryfast", "faster",
                                                              "fast", "medium", "slow", "slower", "veryslow"])
    return parser.parse_args(argv)


if __name__ == "__main__":
    convert(parse_args())
