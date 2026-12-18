"""Grid figure from ``extract.py samples`` output: raw frame | masked diff + (dx, dy) arrows coloured by Z.

    python3 tools/gelsight_visualize/plot_samples.py /tmp/gel/samples.npz /tmp/gel/samples.png

Needs numpy and matplotlib only.
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

CORNER_BOX = (45, 40)  # broken corner of this gel (see markers.py)
ARROW_GAIN = 3.0


def style_axes(ax):
    ax.add_patch(Rectangle((0, 0), *CORNER_BOX, fill=False, ec="red", lw=1.2, ls="--"))
    ax.set_xticks(range(0, 321, 40))
    ax.set_yticks(range(0, 241, 40))
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("npz", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--zmax", type=float, default=None, help="Z colour limit (default: p99 of all samples)")
    args = parser.parse_args()

    d = np.load(args.npz)
    values, diff, rgb = d["values"], d["diff"].astype(np.float32), d["rgb"]
    centers, cells, pitch = d["centers"], d["cells"], d["pitch_px"]
    src_fps, step, pitch_mm = int(d["src_fps"]), int(d["step"]), float(d["pitch_mm"])
    n = len(values)
    zmax = args.zmax or float(np.nanpercentile(values[..., 2], 99))
    rows = math.ceil(n / 2)
    fig, axes = plt.subplots(rows, 4, figsize=(22, 4.2 * rows), dpi=90, squeeze=False)
    quiver = None
    for k in range(n):
        a_raw, a_diff = axes[k // 2, 2 * (k % 2)], axes[k // 2, 2 * (k % 2) + 1]
        c, v = centers[k], values[k]
        ok = ~np.isnan(v[:, 0])
        mm = pitch_mm / pitch[k]
        mag = np.linalg.norm(v[:, :2], axis=1)
        fid = int(d["frame"][k])
        a_raw.imshow(rgb[k])
        a_raw.set_title(
            f"ep {int(d['episode'][k])}  frame {fid} (21Hz idx {fid // step})  t={fid / src_fps:.2f}s", fontsize=10
        )
        a_diff.imshow(diff[k], cmap="gray", vmin=0, vmax=np.nanpercentile(diff[k], 99.5))
        quiver = a_diff.quiver(
            c[ok, 0], c[ok, 1], v[ok, 0], v[ok, 1], v[ok, 2], cmap="turbo", clim=(0, zmax),
            angles="xy", scale_units="xy", scale=1 / ARROW_GAIN, width=0.006,
        )  # fmt: skip
        a_diff.scatter(c[~ok, 0], c[~ok, 1], marker="x", c="red", s=30)
        a_diff.set_title(
            f"|I-I0| markers masked, arrows (dx,dy)x{ARROW_GAIN:g}, color=Z   lost={int((~ok).sum())}/{len(c)}\n"
            f"max|d|={np.nanmax(mag):.1f}px={np.nanmax(mag) * mm:.2f}mm  "
            f"mean|d|={np.nanmean(mag) * mm:.2f}mm  Zmax={np.nanmax(v[:, 2]):.1f}",
            fontsize=9,
        )
        for ax in (a_raw, a_diff):
            style_axes(ax)
        i = int(np.where((cells[k] == (0, 0)).all(axis=1))[0][0])
        a_diff.annotate(
            f"corner (r0,c0)\nd=({v[i, 0]:.1f},{v[i, 1]:.1f})px\nZ={v[i, 2]:.1f}", tuple(c[i]),
            xytext=(c[i, 0] + 30, c[i, 1] + 28), color="red", fontsize=7,
            arrowprops={"arrowstyle": "-", "color": "red", "lw": 0.8},
        )  # fmt: skip
    for ax in axes.flat[2 * n :]:
        ax.axis("off")
    bar = fig.colorbar(quiver, ax=axes, shrink=0.4, pad=0.01)
    bar.set_label("Z = mean ||I - I0|| around marker (grey levels, marker pixels excluded)")
    fig.suptitle(
        f"GelSight marker encoding, {n} samples on the 21 Hz grid; ref = episode frame 0; x right, y down; "
        f"pitch {np.mean(pitch):.1f}px = {pitch_mm}mm; red dashed box = broken corner",
        fontsize=13,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print(args.out)


if __name__ == "__main__":
    main()
