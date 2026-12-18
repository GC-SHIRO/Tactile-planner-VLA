"""Save the three camera images exactly as Pi05 receives them, next to training frames.

Opens only the top and left-wrist RealSense cameras and the GelSight (no arms, no grippers). The live images go through the
same transform run_real / run_real_planner apply before sending to the policy
(``policy_images``), so the output shows what the model actually sees.

    python tools/capture_policy_cameras.py --dataset ~/dataset/Box_280 --episode 0 --time 12 \
        --out outputs/xtrainer/camera_check.jpg

Top row: live (policy input). Bottom row: the same cameras in the training dataset.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CAMS = ("top", "left_wrist", "gelsight")


def load_run_real():
    spec = importlib.util.spec_from_file_location("run_real", ROOT / "scripts/xtrainer/run_real.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up while the class is built
    spec.loader.exec_module(module)
    return module


def live_images(args) -> dict[str, np.ndarray]:
    from deploy.xtrainer.real.hardware.gelsight_camera import GelSightCamera
    from deploy.xtrainer.real.hardware.realsense_camera import build_xtrainer_cameras

    run_real = load_run_real()
    cameras = build_xtrainer_cameras(top_serial=args.top_serial, left_wrist_serial=args.left_wrist_serial)
    cameras.pop("right_wrist")
    cameras["gelsight"] = GelSightCamera(source=args.gel_camera)
    try:
        observation = {}
        for name, camera in cameras.items():
            camera.connect()
            observation[camera.config.observation_key] = camera.read_rgb()
    finally:
        for camera in cameras.values():
            camera.close()
    return run_real.policy_images(observation)


def dataset_images(root: Path, episode: int, t: float) -> dict[str, np.ndarray]:
    import pandas as pd

    eps = pd.concat(pd.read_parquet(f) for f in sorted(root.glob("meta/episodes/*/*.parquet")))
    row = eps.set_index("episode_index").loc[episode]
    info = json.loads((root / "meta/info.json").read_text())
    fps = info["fps"]
    out = {}
    for cam in CAMS:
        key = f"videos/observation.images.{cam}/"
        path = root / f"videos/observation.images.{cam}/chunk-{int(row[key + 'chunk_index']):03d}/file-{int(row[key + 'file_index']):03d}.mp4"
        start = float(row[key + "from_timestamp"]) + min(t, row["length"] / fps - 0.1)
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(path), "-frames:v", "1",
                              "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        height, width, _ = info["features"][f"observation.images.{cam}"]["shape"]
        out[cam] = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--time", type=float, default=12.0, help="seconds into the episode for the training frame")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/xtrainer/camera_check.jpg")
    from deploy.xtrainer.real.hardware.realsense_camera import LEFT_WRIST_CAMERA_SERIAL, TOP_CAMERA_SERIAL
    ap.add_argument("--top-serial", default=TOP_CAMERA_SERIAL)
    ap.add_argument("--left-wrist-serial", default=LEFT_WRIST_CAMERA_SERIAL)
    ap.add_argument("--gel-camera", default=0, type=lambda v: int(v) if v.isdigit() else v,
                    help="GelSight OpenCV source, same as run_real --gel-camera")
    args = ap.parse_args()

    live = "live (policy input)"
    rows = [(live, live_images(args)),
            (f"train ep{args.episode} t={args.time:g}s", dataset_images(args.dataset.expanduser(), args.episode, args.time))]
    w, h = 320, 240
    sheet = Image.new("RGB", (w * len(CAMS), h * len(rows)))
    for r, (label, images) in enumerate(rows):
        for c, cam in enumerate(CAMS):
            tile = Image.fromarray(images[cam]).resize((w, h))
            ImageDraw.Draw(tile).text((4, 4), f"{label} | {cam}", fill="yellow")
            sheet.paste(tile, (c * w, r * h))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, quality=90)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
