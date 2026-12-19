"""Video from ``extract.py episode`` output: raw | masked diff + arrows coloured by Z | time series.

    python3 tools/gelsight_visualize/render_video.py /tmp/gel/ep53.npz /tmp/gel/ep53_gelsight_21hz.mp4

Needs numpy, matplotlib and an ffmpeg binary with libx264. Colour/grey limits are fixed for the whole
video so frames are comparable.
"""

import argparse
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

CORNER_BOX = (45, 40)
ARROW_GAIN = 3.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("npz", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--zmax", type=float, default=35.0, help="Z colour limit")
    parser.add_argument("--diff-max", type=float, default=60.0, help="grey limit of the diff image")
    parser.add_argument("--fps", type=float, default=None, help="playback rate (default: real time, 21)")
    args = parser.parse_args()
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found")

    d = np.load(args.npz)
    values, diff, rgb = d["values"], d["diff"], d["rgb"]
    centers, cells = d["centers"][0], d["cells"][0]
    src_fps, step, pitch_mm = int(d["src_fps"]), int(d["step"]), float(d["pitch_mm"])
    mm = pitch_mm / float(d["pitch_px"][0])
    ep = int(d["episode"][0])
    frames = d["frame"]
    t = frames / src_fps
    fps = args.fps or src_fps / step
    mag = np.linalg.norm(values[..., :2], axis=2)
    corner = int(np.where((cells == (0, 0)).all(axis=1))[0][0])

    fig = plt.figure(figsize=(14, 7.2), dpi=100)
    grid = fig.add_gridspec(2, 2, height_ratios=[4, 1.1], hspace=0.35, wspace=0.12)
    a_raw, a_diff, a_ts = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    im_raw = a_raw.imshow(rgb[0])
    im_diff = a_diff.imshow(diff[0].astype(np.float32), cmap="gray", vmin=0, vmax=args.diff_max)
    zeros = np.zeros(len(centers))
    quiver = a_diff.quiver(
        centers[:, 0], centers[:, 1], zeros, zeros, zeros, cmap="turbo", clim=(0, args.zmax),
        angles="xy", scale_units="xy", scale=1 / ARROW_GAIN, width=0.006,
    )  # fmt: skip
    fig.colorbar(quiver, ax=a_diff, fraction=0.035, pad=0.02).set_label("Z = mean ||I-I0|| around marker")
    for ax in (a_raw, a_diff):
        ax.add_patch(Rectangle((0, 0), *CORNER_BOX, fill=False, ec="red", lw=1.2, ls="--"))
        ax.set_xticks(range(0, 321, 40))
        ax.set_yticks(range(0, 241, 40))
        ax.set_xlabel("x (px)")
        ax.set_ylabel("y (px)")
    c = centers[corner]
    note = a_diff.annotate(
        "", tuple(c), xytext=(c[0] + 30, c[1] + 25), color="red", fontsize=8,
        arrowprops={"arrowstyle": "-", "color": "red", "lw": 0.8},
    )  # fmt: skip
    a_ts.plot(t, np.nanmean(mag, axis=1) * mm, color="tab:blue", lw=1, label="mean |d| (mm)")
    a_ts.set_ylabel("mm")
    a_z = a_ts.twinx()
    a_z.plot(t, np.nanmedian(values[..., 2], axis=1), color="tab:orange", lw=1, label="median Z")
    a_z.set_ylabel("Z (grey)")
    a_ts.set_xlim(0, t[-1])
    a_ts.set_xlabel("t (s)")
    a_ts.grid(alpha=0.3)
    a_ts.legend(*[sum(x, []) for x in zip(a_ts.get_legend_handles_labels(), a_z.get_legend_handles_labels())],
                loc="upper right", fontsize=8)  # fmt: skip
    cursor = a_ts.axvline(0, color="red", lw=1)
    title = fig.suptitle("")

    width, height = fig.canvas.get_width_height()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{width}x{height}",
         "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(args.out)],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    for k in range(len(frames)):
        v = values[k]
        ok = ~np.isnan(v[:, 0])
        im_raw.set_data(rgb[k])
        im_diff.set_data(diff[k].astype(np.float32))
        quiver.set_UVC(np.where(ok, v[:, 0], 0), np.where(ok, v[:, 1], 0), v[:, 2])
        note.set_text(f"corner (r0,c0)\nd=({v[corner, 0]:.1f},{v[corner, 1]:.1f})px Z={v[corner, 2]:.1f}")
        cursor.set_xdata([t[k], t[k]])
        a_raw.set_title(f"raw GelSight   frame {int(frames[k])} (21Hz idx {k})", fontsize=10)
        a_diff.set_title(
            f"|I-I0| markers masked, arrows (dx,dy)x{ARROW_GAIN:g}, color=Z   "
            f"max|d|={np.nanmax(mag[k]) * mm:.2f}mm  Zmax={np.nanmax(v[:, 2]):.1f}",
            fontsize=9,
        )
        title.set_text(
            f"episode {ep}   t={t[k]:.2f}s / {t[-1]:.1f}s   (21 Hz, ref = frame 0, x right / y down, "
            f"1px = {mm:.3f}mm, red box = broken corner)"
        )
        fig.canvas.draw()
        ffmpeg.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit(f"ffmpeg failed with {ffmpeg.returncode}")
    print(f"{args.out}: {len(frames)} frames at {fps:g} fps")


if __name__ == "__main__":
    main()
