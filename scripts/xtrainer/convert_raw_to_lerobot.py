"""Convert trusted X-Trainer pickle recordings to a local LeRobot v3 dataset.

Two raw layouts, told apart by each episode's ``meta.json``:

* ``xtrainer-single-arm-gelsight/1`` (X-Trainer-Data-tui, e.g. Cup_top_1216): left arm only, 7 values
  (``left_joint1..6.pos``, ``left_gripper.pos``), cameras ``topImg`` -> ``top`` and ``leftImg`` -> ``left_wrist``
  (saved already rotated / cropped by the collector), GelSight JPEGs in ``gel1Img``. The GelSight images are not
  written as a video; ``--tactile`` adds ``observation.tactile.gelsight`` (float32 ``[63, 3]``, see
  ``configs/xtrainer/tactile.json``) computed from them exactly like ``add_tactile_to_dataset.py``: the reference is
  the episode's first kept frame and every kept frame is tracked in one step from it.
* no ``meta.json`` (older dual-arm recordings): 14 values and ``top``, ``left_wrist``, ``right_wrist``.

All episodes of one conversion must have the same layout. ``--stride N`` keeps raw frames 0, N, 2N, ... of every
episode (numeric order); give ``--fps`` for the kept rate. Cup_top_1216 was recorded at about 42 Hz, so the
standard 21 Hz dataset is ``--stride 2 --fps 21``:

    python scripts/xtrainer/convert_raw_to_lerobot_turbo.py \
        --raw-root ~/Gelsight/datasets/Cup_top_1216/collect_data --output <new dir> \
        --task "Tighten the cup lid." --stride 2 --fps 21 --tactile --exclude 20261217191640

Writes ``xtrainer_sources.json`` next to ``meta/`` (episode -> raw folder), read by the phase-label tools.
Only convert recordings from a trusted source: pickle can execute Python code.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SINGLE_ARM_FORMAT = "xtrainer-single-arm-gelsight/1"
TACTILE_KEY = "observation.tactile.gelsight"
DEFAULT_CONTRACT = REPO / "configs/xtrainer/tactile.json"
LEFT_JOINT_NAMES = [f"left_joint{i}.pos" for i in range(1, 7)] + ["left_gripper.pos"]
JOINT_NAMES = LEFT_JOINT_NAMES + [f"right_joint{i}.pos" for i in range(1, 7)] + ["right_gripper.pos"]


@dataclass(frozen=True)
class Layout:
    name: str
    joint_names: tuple[str, ...]
    gripper_indices: tuple[int, ...]
    cameras: dict  # LeRobot camera name -> raw folder
    robot_type: str
    gelsight_dir: str | None = None

    @property
    def dof(self) -> int:
        return len(self.joint_names)


DUAL_ARM = Layout("xtrainer-dual-arm", tuple(JOINT_NAMES), (6, 13),
                  {"top": "topImg", "left_wrist": "leftImg", "right_wrist": "rightImg"}, "xtrainer")
SINGLE_ARM = Layout(SINGLE_ARM_FORMAT, tuple(LEFT_JOINT_NAMES), (6,),
                    {"top": "topImg", "left_wrist": "leftImg"}, "xtrainer_left_gelsight", gelsight_dir="gel1Img")
CAMERAS = DUAL_ARM.cameras  # kept for older callers


@dataclass(frozen=True)
class Options:
    stride: int = 1
    tactile: bool = False
    exclude: tuple[str, ...] = ()
    contract: Path = DEFAULT_CONTRACT


def options(args) -> Options:
    """Options with defaults for callers that build an argparse namespace by hand."""
    return Options(stride=int(getattr(args, "stride", 1) or 1), tactile=bool(getattr(args, "tactile", False)),
                   exclude=tuple(getattr(args, "exclude", None) or ()),
                   contract=Path(getattr(args, "contract", None) or DEFAULT_CONTRACT))


def episode_meta(episode: Path) -> dict | None:
    path = episode / "meta.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def detect_layout(episode: Path) -> Layout:
    meta = episode_meta(episode)
    if meta is None:
        return DUAL_ARM
    if meta.get("format") != SINGLE_ARM_FORMAT:
        raise ValueError(f"{episode}: unsupported raw format {meta.get('format')!r}")
    if meta.get("arm") != "left" or int(meta.get("dof", 0)) != SINGLE_ARM.dof:
        raise ValueError(f"{episode}: expected the left arm with {SINGLE_ARM.dof} values, got "
                         f"arm={meta.get('arm')!r} dof={meta.get('dof')!r}")
    dirs = {stream.get("dir") for stream in meta.get("streams", {}).values()}
    missing = set(SINGLE_ARM.cameras.values()) - dirs
    if missing:
        raise ValueError(f"{episode}: meta.json streams lack {sorted(missing)}")
    return SINGLE_ARM


def vector(value, label, layout: Layout = DUAL_ARM):
    array = np.asarray(value, dtype=np.float32)
    if array.shape != (layout.dof,) or not np.isfinite(array).all():
        raise ValueError(f"{label}: expected {layout.dof} finite values, got {array.shape}")
    grippers = array[list(layout.gripper_indices)]
    if np.any(grippers < 0) or np.any(grippers > 1):
        raise ValueError(f"{label}: grippers at indices {list(layout.gripper_indices)} must be in [0, 1]")
    return array


def image_path(episode: Path, folder: str, stem: str) -> Path:
    matches = [episode / folder / f"{stem}{ext}" for ext in (".jpg", ".jpeg", ".png")]
    path = next((path for path in matches if path.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Missing {folder} image for {episode.name} frame {stem}")
    return path


def read_frame(episode, observation, task, layout: Layout = DUAL_ARM):
    # Only load recordings from a trusted source: pickle can execute Python code.
    with observation.open("rb") as handle:
        raw = pickle.load(handle)
    frame = {"observation.state": vector(raw["joint_positions"], str(observation), layout),
             "action": vector(raw["control"], str(observation), layout), "task": task}
    for name, folder in layout.cameras.items():
        with Image.open(image_path(episode, folder, observation.stem)) as image:
            frame[f"observation.images.{name}"] = np.asarray(image.convert("RGB")).copy()
    return frame


def scan(source: Path, opts: Options) -> tuple[Layout, list[tuple[Path, list[Path]]]]:
    """(layout, [(episode dir, kept observation pickles)]) in folder order."""
    if opts.stride < 1:
        raise ValueError("stride must be positive")
    folders = sorted(p for p in source.iterdir() if p.is_dir())
    unknown = sorted(set(opts.exclude) - {p.name for p in folders})
    if unknown:
        raise ValueError(f"--exclude names no episode folder: {unknown}")
    layout, episodes = None, []
    for episode in folders:
        if episode.name in opts.exclude:
            continue
        observations = sorted((episode / "observation").glob("*.pkl"), key=lambda p: int(p.stem))
        if not observations:
            continue
        ids = [int(p.stem) for p in observations]
        if any(b != a + 1 for a, b in zip(ids, ids[1:])):
            raise ValueError(f"Missing observation frames in {episode}; cannot assume constant fps")
        found = detect_layout(episode)
        if layout is None:
            layout = found
        elif found != layout:
            raise ValueError(f"{episode.name} is {found.name}, earlier episodes are {layout.name}")
        folders_to_count = list(layout.cameras.values()) + ([layout.gelsight_dir] if layout.gelsight_dir else [])
        if layout is SINGLE_ARM:
            for folder in folders_to_count:
                count = sum(1 for _ in (episode / folder).glob("*.jpg"))
                if count != len(ids):
                    raise ValueError(f"{episode.name}: {folder} has {count} images, observation has {len(ids)}")
        episodes.append((episode, observations[::opts.stride]))
    if not episodes:
        raise ValueError("No episodes with observation/*.pkl found")
    if opts.tactile and layout.gelsight_dir is None:
        raise ValueError(f"--tactile needs GelSight images; {layout.name} recordings have none")
    return layout, episodes


def load_contract(opts: Options):
    from deploy.xtrainer.real.hardware import gelsight_markers

    return gelsight_markers.load_contract(opts.contract)


def episode_tactile(episode: Path, observations: list[Path], gelsight_dir: str, contract) -> np.ndarray:
    """float32 [len(observations), 63, 3] for the kept frames; reference = first kept frame."""
    from scripts.xtrainer.add_tactile_to_dataset import encode_episode

    paths = [image_path(episode, gelsight_dir, p.stem) for p in observations]
    try:
        return encode_episode(paths, contract)[0]
    except Exception as exc:
        raise RuntimeError(f"GelSight encoding failed for {episode.name}: {exc}") from exc


def build_features(layout: Layout, first: dict, *, video: bool, tactile: bool) -> dict:
    features = {key: {"dtype": "float32", "shape": (layout.dof,), "names": list(layout.joint_names)}
                for key in ("action", "observation.state")}
    if tactile:
        from deploy.xtrainer.real.hardware.gelsight_markers import NUM_POINTS

        features[TACTILE_KEY] = {"dtype": "float32", "shape": (NUM_POINTS, 3), "names": ["marker", "channel"]}
    for name in layout.cameras:
        key = f"observation.images.{name}"
        features[key] = {"dtype": "video" if video else "image", "shape": first[key].shape,
                         "names": ["height", "width", "channels"]}
    return features


def check_frame(frame: dict, features: dict, label: str) -> None:
    for key, feature in features.items():
        if key.startswith("observation.images.") and frame[key].shape != feature["shape"]:
            raise ValueError(f"Image resolution changed: {label}, {key}")
    if TACTILE_KEY in features:
        value = frame[TACTILE_KEY]
        if value.shape != features[TACTILE_KEY]["shape"] or not np.isfinite(value).all():
            raise ValueError(f"Bad GelSight values: {label}")


def write_sources(target: Path, source: Path, layout: Layout, opts: Options, fps: int, task: str,
                  episodes: list[tuple[Path, list[Path]]]) -> None:
    records = []
    for index, (episode, kept) in enumerate(episodes):
        meta = episode_meta(episode) or {}
        records.append({"episode_index": index, "raw_dir": episode.name, "frames": len(kept),
                        "raw_frames": [int(kept[0].stem), int(kept[-1].stem)], "started": meta.get("started"),
                        "task": meta.get("task"), "axis_lock": meta.get("axis_lock")})
    content = {"raw_root": str(source), "format": layout.name, "fps": fps, "stride": opts.stride, "task": task,
               "excluded": sorted(opts.exclude), "tactile": opts.tactile, "episodes": records}
    if opts.tactile:
        content["tactile_contract_sha256"] = load_contract(opts).sha256
    (target / "xtrainer_sources.json").write_text(json.dumps(content, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")


def convert(args):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    opts = options(args)
    source, target = Path(args.raw_root).expanduser().resolve(), Path(args.output).expanduser().resolve()
    if not source.is_dir():
        raise NotADirectoryError(source)
    if source == target or source in target.parents or target in source.parents:
        raise ValueError("Output must be separate from the raw source, not its parent or child")
    if target.exists():
        raise FileExistsError(f"Output must be a new directory: {target}")
    if args.fps <= 0 or not args.task.strip():
        raise ValueError("fps must be positive and task must be non-empty")
    layout, episodes = scan(source, opts)
    contract = load_contract(opts) if opts.tactile else None
    first = read_frame(episodes[0][0], episodes[0][1][0], args.task, layout)
    features = build_features(layout, first, video=not args.images, tactile=opts.tactile)
    dataset = LeRobotDataset.create(repo_id=args.repo_id, root=target, fps=args.fps,
                                    robot_type=layout.robot_type, features=features,
                                    use_videos=not args.images)
    try:
        for episode, observations in episodes:
            tactile = (episode_tactile(episode, observations, layout.gelsight_dir, contract)
                       if opts.tactile else None)
            for t, observation in enumerate(observations):
                frame = read_frame(episode, observation, args.task, layout)
                if tactile is not None:
                    frame[TACTILE_KEY] = tactile[t]
                check_frame(frame, features, str(observation))
                dataset.add_frame(frame)
            dataset.save_episode()
    finally:
        dataset.finalize()
    if target.is_dir():
        write_sources(target, source, layout, opts, args.fps, args.task, episodes)
    print(f"Converted {len(episodes)} {layout.name} episodes to {target}")


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repo-id", default="xtrainer/pi05")
    parser.add_argument("--task", required=True)
    parser.add_argument("--fps", type=int, default=30, help="Frame rate of the kept frames (after --stride)")
    parser.add_argument("--stride", type=int, default=1,
                        help="Keep raw frames 0, N, 2N, ... of each episode (Cup_top_1216: 2 with --fps 21)")
    parser.add_argument("--tactile", action="store_true",
                        help=f"Add {TACTILE_KEY} from the GelSight JPEGs (single-arm recordings only)")
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT, help="GelSight contract (tactile.json)")
    parser.add_argument("--exclude", nargs="*", default=[], metavar="RAW_DIR",
                        help="Episode folders to leave out (e.g. ones that failed review)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--images", action="store_true", help="Store images instead of encoded videos")
    convert(parser.parse_args())


if __name__ == "__main__":
    main()
