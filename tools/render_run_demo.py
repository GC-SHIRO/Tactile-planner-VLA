"""Demo video of one recorded real run (``run_real.py --record-video``).

    python tools/render_run_demo.py outputs/xtrainer/runs/<UTC> [--out demo.mp4]

Top row: left wrist (with the planned motion of the active action chunk), top camera, GelSight with the
marker displacement arrows. Below: joint 6, gripper and stop probability on one time axis with a cursor.
Needs numpy, OpenCV, Pillow and an ffmpeg binary with libx264; no robot, no GPU.

GelSight arrows are dropped where tracking is ambiguous (more than TRACK_LIMIT of the marker pitch) or
disagrees with the neighbours, and all of them when that hits many markers, as in a slip. This is for
display only: the policy received the unfiltered values.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deploy.xtrainer.real.hardware import gelsight_markers  # noqa: E402

W, H, VIEW_Y, VIEW_W, VIEW_H = 1920, 1080, 70, 640, 480
X0, X1 = 120, W - 40
BG, INK, MUTED, GRID, SHADE = (25,) * 3, (239,) * 3, (156,) * 3, (48,) * 3, (38,) * 3
BLUE, FAINT, RED, ORANGE = (51, 140, 237), (52, 74, 98), (230, 80, 80), (255, 170, 40)
GREEN = (46, 160, 90)
END_HOLD_S = 3.0  # the last frame stays on screen this long
# GelSight arrows
Z_MAX, ARROW_GAIN, TRACK_LIMIT, OUTLIER_PX, LOST_FRACTION = 35.0, 3.0, 0.6, 7.0, 0.25
# Planned motion on the left wrist view (640x480). J6+ turns the gripper clockwise in this image in both
# mounts (measured from the scene rotation between frames). The arc is drawn around the lid centre, at
# ``arc_at`` degrees (90 = below the lid, 270 = above, image y pointing down); the gripper arrows sit beside
# the finger pads. Measure a new layout after remounting the camera (doc/real_run_tuning.md).
PLAN_HORIZON_S, PLAN_ANGLE_GAIN = 0.5, 2.0
PLAN_LAYOUTS = {
    # Real runs from 2026-12-22: lid centre (346, 285), radius 84 px (Hough, 80 frames of run 20261222T075059Z).
    "mount_1222": {"centre": (346, 285), "radius": 115, "arc_at": 270, "fingers_x": (180, 510), "fingers_y": 275},
    # Training data Cup_top_1216 (collected 2026-12-17): the lid sits at the top of the image.
    "dataset_1217": {"centre": (352, 90), "radius": 128, "arc_at": 90, "fingers_x": (195, 515), "fingers_y": 168},
}
DEFAULT_PLAN_LAYOUT = "mount_1222"
END_TEXT = {"stop_head": "ended by the stop head", "operator_stop": "stopped by the operator",
            "max_steps": "step limit reached", "interrupted": "interrupted", "error": "ended by an error"}
TURBO = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0, ::-1]


def load_font(size: int):
    for path in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def read_jsonl(path: Path) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:  # last line of a run that was killed
            break
    return records


def polyline(image, points, color, width):
    cv2.polylines(image, [np.round(np.asarray(points) * 16).astype(np.int32)], False, color, width, cv2.LINE_AA, 4)


def reliable_markers(displacement: np.ndarray, cells: np.ndarray, pitch: float) -> np.ndarray:
    """Which marker displacements (px) to draw; all False when tracking broke down (a slip)."""
    ok = np.isfinite(displacement).all(axis=1)
    norm = np.linalg.norm(np.nan_to_num(displacement), axis=1)
    good = ok & (norm <= TRACK_LIMIT * pitch)
    keep = good.copy()
    for i in np.flatnonzero(good):
        near = good & (np.abs(cells - cells[i]).max(axis=1) == 1)
        if near.sum() < 2:
            keep[i] = False
        else:
            keep[i] = np.linalg.norm(displacement[i] - np.median(displacement[near], axis=0)) <= OUTLIER_PX
    if 1 - keep.mean() > LOST_FRACTION:
        keep[:] = False
    return keep


class Run:
    """Frames and control log of a run folder, with times in seconds from the first frame."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        frames = read_jsonl(folder / "frames.jsonl")
        if not frames:
            raise SystemExit(f"No recorded frames in {folder}")
        t0 = frames[0]["t"]
        self.frame_t = np.array([f["t"] - t0 for f in frames])
        self.latest = {}  # source -> newest available image at every recorded sample (-1: none yet)
        for name in self.info["sources"]:
            have = [f["frame"] if name in f["sources"] else -1 for f in frames]
            self.latest[name] = np.maximum.accumulate(have)
        self.hz = float(self.info["hz"])
        log = read_jsonl(folder / "control.jsonl")
        events = lambda *names: [r for r in log if r["event"] in names]  # noqa: E731
        sent = events("control_step", "stop_release")
        self.action_t = np.array([r.get("send_started_monotonic", r.get("monotonic")) - t0 for r in sent])
        self.action = np.array([r["applied_action"] for r in sent]).reshape(-1, 7)
        self.step = np.array([r.get("control_timestep", -1) for r in sent])
        checks = events("stop_check")
        self.stop_t = np.array([r["monotonic"] - t0 for r in checks])
        self.stop_prob = np.array([r["stop_prob"] for r in checks])
        self.chunks = [(r["monotonic"] - t0, r["control_timestep"], np.array(r["actions"]))
                       for r in events("action_chunk")]
        ends = events("stop_triggered", "operator_stop")
        self.end_t = ends[0]["monotonic"] - t0 if ends else None
        self.end_is_stop_head = bool(ends) and ends[0]["event"] == "stop_triggered"
        reasons = events("run_end")
        self.reason = reasons[-1]["reason"] if reasons else "error"
        self.duration = max(float(self.frame_t[-1]), 1 / self.hz)
        reference = folder / "reference.png"
        self.reference = None
        if reference.exists():
            self.reference = gelsight_markers.build_reference(cv2.imread(str(reference))[:, :, ::-1].copy())

    def image(self, source: str, t: float) -> np.ndarray | None:
        if source not in self.latest:
            return None
        frame = self.latest[source][max(0, np.searchsorted(self.frame_t, t + 1e-6, side="right") - 1)]
        if frame < 0:
            return None
        bgr = cv2.imread(str(self.folder / "frames" / source / f"{frame:06d}.jpg"))
        return None if bgr is None else bgr[:, :, ::-1].copy()

    def plan(self, t: float):
        """(chunk number, planned J6 change in deg, planned gripper change) over the next PLAN_HORIZON_S."""
        if self.end_t is not None and t >= self.end_t:
            return None
        active = [i for i, chunk in enumerate(self.chunks) if chunk[0] <= t]
        sent = np.flatnonzero((self.action_t <= t) & (self.step >= 0))
        if not active or not len(sent):
            return None
        _, first, actions = self.chunks[active[-1]]
        now = int(np.clip(self.step[sent[-1]] - first, 0, len(actions) - 1))
        later = min(now + round(PLAN_HORIZON_S * self.hz), len(actions) - 1)
        change = actions[later] - actions[now]
        return active[-1] + 1, float(np.degrees(change[5])), float(change[6])


def draw_gelsight(run: Run, rgb: np.ndarray) -> tuple[np.ndarray, bool]:
    out = cv2.resize(rgb, (VIEW_W, VIEW_H), interpolation=cv2.INTER_CUBIC)
    if run.reference is None:
        return out, False
    values, _ = gelsight_markers.encode(run.reference, rgb)
    keep = reliable_markers(values[:, :2], run.reference.cells, run.reference.pitch_px)
    scale = VIEW_W / rgb.shape[1]
    fixed = lambda p: tuple(int(round(v * 16)) for v in p)  # noqa: E731
    for centre, (dx, dy, z) in zip(run.reference.centers[keep], values[keep]):
        start, move = (centre + 0.5) * scale, np.array([dx, dy]) * ARROW_GAIN * scale
        color = tuple(int(c) for c in TURBO[int(np.clip(np.nan_to_num(z) / Z_MAX, 0, 1) * 255)])
        length = np.hypot(*move)
        if length < 3:
            cv2.circle(out, fixed(start), 3 * 16, color, -1, cv2.LINE_AA, 4)
            continue
        for width, c in ((5, (0, 0, 0)), (3, color)):
            cv2.arrowedLine(out, fixed(start), fixed(start + move), c, width, cv2.LINE_AA, 4, min(0.45, 9 / length))
    return out, not keep.any()


def draw_plan(image: np.ndarray, turn_deg: float, gripper: float, layout: dict) -> None:
    def arrow(points, tip):
        points = np.asarray(points, float)
        d = points[-1] - points[-2]
        d /= np.hypot(*d)
        side = np.array([-d[1], d[0]]) * tip * 0.65
        head = np.round(np.stack([points[-1] + d * tip, points[-1] + side, points[-1] - side]) * 16).astype(np.int32)
        polyline(image, points, (0, 0, 0), 13)
        cv2.polylines(image, [head], True, (0, 0, 0), 6, cv2.LINE_AA, 4)
        polyline(image, points, ORANGE, 8)
        cv2.fillPoly(image, [head], ORANGE, cv2.LINE_AA, 4)

    if abs(turn_deg) >= 2:
        (cx, cy), radius = layout["centre"], layout["radius"]
        angle = np.radians(layout["arc_at"] + np.linspace(-0.5, 0.5, 40) * turn_deg * PLAN_ANGLE_GAIN)
        arrow(np.stack([cx + radius * np.cos(angle), cy + radius * np.sin(angle)], 1), 20)
    if abs(gripper) >= 0.06:
        length, inwards = 15 + 55 * min(abs(gripper), 1), -np.sign(gripper)
        y = layout["fingers_y"]
        for x, direction in zip(layout["fingers_x"], (inwards, -inwards)):
            arrow([(x - direction * length / 2, y), (x + direction * length / 2, y)], 18)


def chart(run: Run, color, title: str) -> np.ndarray:
    """The static part of every frame, with the curves in ``color``."""
    x = lambda t: X0 + (X1 - X0) * np.clip(np.asarray(t) / run.duration, 0, 1)  # noqa: E731
    j6 = np.degrees(run.action[:, 5])
    low, high = (np.floor(j6.min() / 10) * 10, np.ceil(j6.max() / 10) * 10) if len(j6) else (0, 10)
    rows = [("Joint 6 target (deg)", 610, 150, run.action_t, j6, low, max(high, low + 10)),
            ("Gripper opening (1 = open, 0 = closed)", 812, 85, run.action_t, run.action[:, 6], 0, 1),
            ("Stop probability", 950, 85, run.stop_t, run.stop_prob, 0, 1)]
    image = np.full((H, W, 3), BG, np.uint8)
    closed = np.flatnonzero(np.diff(np.r_[0, (run.action[:, 6] < 0.5).astype(int), 0]))
    labels = []
    for name, y, h, t, v, low, high in rows:
        level = lambda u, y=y, h=h, low=low, high=high: y + h - (np.asarray(u) - low) / (high - low) * h  # noqa: E731
        for a, b in zip(closed[::2], closed[1::2]):
            end = run.action_t[min(b, len(run.action_t) - 1)]
            image[y:y + h, int(x(run.action_t[a])):int(x(end))] = SHADE
        for u in np.linspace(low, high, 3):
            cv2.line(image, (X0, int(level(u))), (X1, int(level(u))), GRID, 1)
            labels.append((X0 - 10, float(level(u)), f"{u:g}"))
        points = np.stack([x(t), level(v)], 1) if len(t) else np.empty((0, 2))
        if len(points) > 1:
            polyline(image, points, color, 3)
        if name == "Stop probability":
            for p in points:
                cv2.circle(image, tuple(int(round(c * 16)) for c in p), 4 * 16, color, -1, cv2.LINE_AA, 4)
            if run.info.get("stop_threshold") is not None:
                line = int(level(run.info["stop_threshold"]))
                cv2.line(image, (X0, line), (X1, line), MUTED, 1)
        if run.end_t is not None:
            cv2.line(image, (int(x(run.end_t)), y), (int(x(run.end_t)), y + h), RED, 2)
    pil = Image.fromarray(image)
    draw = ImageDraw.Draw(pil)
    for name, y, *_ in rows:
        draw.text((X0, y - 27), name, font=load_font(18), fill=INK)
    for px, py, text in labels:
        draw.text((px, py), text, font=load_font(15), fill=MUTED, anchor="rm")
    if run.info.get("stop_threshold") is not None:
        draw.text((X1, 950 - 27), f"threshold {run.info['stop_threshold']:g}", font=load_font(16), fill=MUTED, anchor="ra")
    every = next((s for s in (1, 2, 5, 10, 20, 60) if run.duration / s <= 12), 120)
    for s in range(0, int(run.duration) + 1, every):
        draw.text((float(x(s)), 1048), f"{s} s", font=load_font(15), fill=MUTED, anchor="ma")
    if run.end_t is not None:
        left = float(x(run.end_t)) > W / 2
        draw.text((float(x(run.end_t)) + (-8 if left else 8), 614),
                  "Stop triggered" if run.end_is_stop_head else "Operator stop",
                  font=load_font(18), fill=RED, anchor="ra" if left else "la")
    names = (f"Left wrist camera + planned motion (next {PLAN_HORIZON_S:g} s)", "Top camera",
             f"GelSight: arrows = dx, dy ({ARROW_GAIN:g}x), colour = Z" if "gelsight" in run.latest else "GelSight: not used")
    for i, name in enumerate(names):
        draw.text((i * VIEW_W + 12, 38), name, font=load_font(19), fill=INK)
    draw.text((12, 6), title, font=load_font(19), fill=MUTED)
    return np.array(pil)


def render(folder: Path, out: Path, plan_layout: str = DEFAULT_PLAN_LAYOUT, end_hold_s: float = END_HOLD_S) -> None:
    layout = PLAN_LAYOUTS[plan_layout]
    run = Run(folder)
    title = "   |   ".join([f"Autonomous run {datetime.fromtimestamp(run.info['started_unix']):%Y-%m-%d %H:%M}",
                            str(run.info.get("task", "")), END_TEXT.get(run.reason, run.reason)])
    bright, faint = chart(run, BLUE, title), chart(run, FAINT, title)
    bar = np.repeat(TURBO[::-2][:, None], 12, axis=1)
    overlay = {"font": load_font(15), "fill": INK, "stroke_width": 2, "stroke_fill": (0, 0, 0)}
    clock_font, pill_font = load_font(22), load_font(18)

    def frame(index: int) -> bytes:
        t = min(index / run.hz, run.duration)
        cursor = int(X0 + (X1 - X0) * min(t / run.duration, 1))
        image = faint.copy()
        image[575:, :cursor] = bright[575:, :cursor]
        cv2.line(image, (cursor, 600), (cursor, 1040), INK, 2)
        plan, lost = run.plan(t), False
        for i, source in enumerate(("left_wrist", "top", "gelsight")):
            view = run.image(source, t)
            if view is None:
                continue
            if source == "gelsight":
                view, lost = draw_gelsight(run, view)
            else:
                view = cv2.resize(view, (VIEW_W, VIEW_H))
                if source == "left_wrist" and plan:
                    draw_plan(view, plan[1], plan[2], layout)
            image[VIEW_Y:VIEW_Y + VIEW_H, i * VIEW_W:(i + 1) * VIEW_W] = view
        if "gelsight" in run.latest:
            image[VIEW_Y + 20:VIEW_Y + 20 + len(bar), W - 30:W - 18] = bar
        pil = Image.fromarray(image)
        draw = ImageDraw.Draw(pil)
        if "gelsight" in run.latest:
            draw.text((W - 36, VIEW_Y + 20), f"Z {Z_MAX:g}", anchor="rm", **overlay)
            draw.text((W - 36, VIEW_Y + 20 + len(bar)), "0", anchor="rm", **overlay)
        if lost and run.reference is not None:
            draw.text((2 * VIEW_W + 12, VIEW_Y + VIEW_H - 28), "Large gel deformation: marker tracking unreliable", **overlay)
        if plan:
            number, turn, gripper = plan
            state = "closing" if gripper <= -0.06 else "opening" if gripper >= 0.06 else "hold"
            draw.text((12, VIEW_Y + VIEW_H - 52), f"Action chunk {number}", **overlay)
            draw.text((12, VIEW_Y + VIEW_H - 28), f"J6 {turn:+.0f} deg   gripper {state}", **overlay)
        draw.text((X1, 6), f"{t:5.1f} s", font=clock_font, fill=INK, anchor="ra")
        if run.end_t is not None and t >= run.end_t:
            status, color = "STOP", RED
        elif index / run.hz > run.duration:  # hold after a run that ended without a stop
            status, color = "ENDED", MUTED
        else:
            status, color = "INFERRING", GREEN
        draw.rounded_rectangle([W - 270, 5, W - 130, 33], 8, fill=color)
        draw.text((W - 200, 19), status, font=pill_font, fill=(255, 255, 255), anchor="mm")
        return np.asarray(pil).tobytes()

    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found")
    cv2.setNumThreads(1)
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", f"{run.hz:g}", "-i", "-", "-c:v", "libx264", "-preset", "fast", "-threads", "6",
         "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    recorded = int(run.duration * run.hz) + 1
    with ThreadPoolExecutor(8) as pool:
        for first in range(0, recorded, 32):  # bounded, so frames never pile up in memory
            for data in pool.map(frame, range(first, min(recorded, first + 32))):
                ffmpeg.stdin.write(data)
    last = frame(recorded)  # the final picture, held
    hold = round(max(0.0, end_hold_s) * run.hz)
    for _ in range(hold):
        ffmpeg.stdin.write(last)
    total = recorded + hold
    ffmpeg.stdin.close()
    if ffmpeg.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(f"{out}: {total} frames, {total / run.hz:.1f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="default: RUN_DIR/demo.mp4")
    parser.add_argument("--plan-layout", choices=sorted(PLAN_LAYOUTS), default=DEFAULT_PLAN_LAYOUT,
                        help="where the planned-motion arrows go on the wrist view (depends on the camera mount)")
    parser.add_argument("--end-hold", type=float, default=END_HOLD_S, help="seconds the last frame stays on screen")
    args = parser.parse_args()
    render(args.run_dir, args.out or args.run_dir / "demo.mp4", args.plan_layout, args.end_hold)


if __name__ == "__main__":
    main()
