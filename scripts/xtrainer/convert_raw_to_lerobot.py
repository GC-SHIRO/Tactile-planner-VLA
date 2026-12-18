"""Convert trusted X-Trainer pickle recordings to a local LeRobot v3 dataset."""
import argparse
import pickle
from pathlib import Path

import numpy as np
from PIL import Image

# Raw recordings still store the dual-arm 14-vector. This version keeps the left arm:
# indices 0–5 joints, index 6 gripper. GelSight is stored as the sensor wrote it.
RAW_DIM = 14
LEFT_DIM = 7
IMAGE_FOLDERS = (("top", "topImg"), ("left_wrist", "leftImg"))
DEFAULT_GEL_DIR = "gel1Img"
GEL_SHAPE = (240, 320, 3)  # height, width, channels; 320×240 as the sensor outputs it
JOINT_NAMES = [f"left_joint{i}.pos" for i in range(1, 7)] + ["left_gripper.pos"]


def gel_folder(name):
    if name != Path(name).name or name in {"", ".", ".."}:
        raise ValueError(f"Gel directory must be a single folder name, got {name!r}")
    return name


def camera_folders(gel_dir=DEFAULT_GEL_DIR):
    """Image key order is the Pi05 prefix order: top, left wrist, GelSight."""
    return (*IMAGE_FOLDERS, ("gelsight", gel_folder(gel_dir)))


def vector(value, label):
    array = np.asarray(value, dtype=np.float32)
    if array.shape != (RAW_DIM,) or not np.isfinite(array).all():
        raise ValueError(f"{label}: expected {RAW_DIM} finite values, got {array.shape}")
    left = array[:LEFT_DIM].copy()
    if left[6] < 0 or left[6] > 1:
        raise ValueError(f"{label}: left gripper at index 6 must be in [0, 1]")
    return left


def read_image(episode, folder, stem):
    matches = [episode / folder / f"{stem}{ext}" for ext in (".jpg", ".jpeg", ".png")]
    path = next((path for path in matches if path.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Missing {folder} image for {stem}")
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB")).copy()


def read_frame(episode, observation, task, gel_dir=DEFAULT_GEL_DIR):
    # Only load recordings from a trusted source: pickle can execute Python code.
    with observation.open("rb") as handle:
        raw = pickle.load(handle)
    frame = {"observation.state": vector(raw["joint_positions"], str(observation)),
             "action": vector(raw["control"], str(observation)), "task": task}
    for name, folder in camera_folders(gel_dir):
        image = read_image(episode, folder, observation.stem)
        if name == "gelsight" and image.shape != GEL_SHAPE:
            raise ValueError(
                f"{observation}: gelsight must be 320×240 RGB (height, width, channels)="
                f"{GEL_SHAPE}, got {image.shape}"
            )
        frame[f"observation.images.{name}"] = image
    return frame


def convert(args):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    source, target = Path(args.raw_root).resolve(), Path(args.output).resolve()
    if not source.is_dir():
        raise NotADirectoryError(source)
    if target.exists():
        raise FileExistsError(f"Output must be a new directory: {target}")
    if args.fps <= 0 or not args.task.strip():
        raise ValueError("fps must be positive and task must be non-empty")
    episodes = []
    for episode in sorted(source.iterdir()):
        if not episode.is_dir():
            continue
        frames = sorted((episode / "observation").glob("*.pkl"),
                        key=lambda p: int(p.stem))
        if not frames:
            continue
        ids = [int(p.stem) for p in frames]
        if any(b != a + 1 for a, b in zip(ids, ids[1:])):
            raise ValueError(f"Missing observation frames in {episode}; cannot assume constant fps")
        episodes.append((episode, frames))
    if not episodes:
        raise ValueError("No episodes with observation/*.pkl found")
    folders = camera_folders(args.gel_dir)
    first = read_frame(episodes[0][0], episodes[0][1][0], args.task, args.gel_dir)
    features = {key: {"dtype": "float32", "shape": (LEFT_DIM,), "names": JOINT_NAMES}
                for key in ("action", "observation.state")}
    for name, _folder in folders:
        key = f"observation.images.{name}"
        features[key] = {"dtype": "image" if args.images else "video",
                         "shape": first[key].shape, "names": ["height", "width", "channels"]}
    dataset = LeRobotDataset.create(repo_id=args.repo_id, root=target, fps=args.fps,
                                     robot_type="xtrainer", features=features,
                                     use_videos=not args.images)
    try:
        for episode, frames in episodes:
            for observation in frames:
                frame = read_frame(episode, observation, args.task, args.gel_dir)
                for name, _folder in folders:
                    key = f"observation.images.{name}"
                    if frame[key].shape != features[key]["shape"]:
                        raise ValueError(f"Image resolution changed: {observation}, {name}")
                dataset.add_frame(frame)
            dataset.save_episode()
    finally:
        dataset.finalize()
    print(f"Converted {len(episodes)} episodes to {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repo-id", default="xtrainer/pi05")
    parser.add_argument("--task", required=True)
    parser.add_argument("--fps", type=int, required=True,
                        help="Real recording rate of the raw frames (X-trainer collector: 21)")
    parser.add_argument("--images", action="store_true", help="Store images instead of encoded videos")
    parser.add_argument("--gel-dir", default=DEFAULT_GEL_DIR,
                        help="Episode subdirectory of GelSight RGB frames (default: gel1Img)")
    convert(parser.parse_args())


if __name__ == "__main__":
    main()
