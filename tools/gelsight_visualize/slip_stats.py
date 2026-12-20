"""How often does one-step marker tracking (the dataset rule) pick the wrong marker? Plan A3, step 1.

The dataset tracks every 21 Hz frame in one step from the episode's reference frame. When the gel slips, a marker
can end up more than half a pitch (~0.9 mm) away from its reference position and LK + snapping lands on the
neighbouring marker. This script compares that with incremental tracking over every recorded GelSight frame
(~42 Hz rows, the sensor itself gives ~25 new images/s; byte-identical repeats are skipped), which only has to
follow the motion between two consecutive images:

    # needs the four-phase v1 phase_index (phase 2/3 = released): Cup_top_1216_phases_21hz, deleted from 118 on
    # 2026-12-20; the Hub copy is no longer public. Rebuild it from Cup_top_1216_phase_labels with
    # tools/planner/phase_labels_to_lerobot.py + tools/dataset_fixes/lerobot_v3_downsample.py. The two-state v3 dataset has no phase 2/3.
    python tools/gelsight_visualize/slip_stats.py --root ~/Gelsight/dataset_lerobot/Cup_top_1216_phases_21hz \
        --raw ~/Gelsight/datasets/Cup_top_1216/collect_data --cache /tmp/te_slip/cache \
        --out /tmp/te_slip/slip_stats.json --workers 16

Per kept frame t (raw JPEG ``factor * t + 1``): ``one`` = one-step displacement [63, 2] px (same as the dataset),
``inc`` = incremental displacement, ``step`` = largest per-marker move between two consecutive new images since the
previous kept frame. A marker is mismatched when ``|one - inc| > pitch / 2``. Incremental tracking is itself unsure
when ``step > pitch / 2`` (fast slip); those frames are counted separately. Drift of the incremental track is
measured on no-contact frames, where the true displacement is ~0.

Only reads the datasets. Needs numpy, opencv, pandas (the ``xtrainer-pi05`` env).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from deploy.xtrainer.real.hardware import gelsight_markers as gm  # noqa: E402

GRIPPER_INDEX = 6
CLOSED = 0.5  # gripper below: grasping
OPEN = 0.9  # gripper above and phase 2/3: no contact
NOC_PHASES = (2, 3)
MARGIN = 10  # frames dropped around gripper changes for the no-contact set
ANCHOR_MAX = 0.25  # re-anchor only where the one-step track is clearly near rest (pitch fraction)
CLEAN = 0.25  # a grasp is resolved when the incremental residual after release is below this (pitch fraction)
RAW_GEL_DIR = "gel1Img"


def read_gray(path: Path) -> tuple[np.ndarray, np.ndarray, bytes]:
    data = path.read_bytes()
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), hashlib.md5(data).digest()


def lk_step(g0: np.ndarray, g1: np.ndarray, points: np.ndarray, blobs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Track ``points`` from g0 to g1 like ``gm.encode`` (same LK parameters, snapped to blobs)."""
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(
        g0, g1, points.astype(np.float32).reshape(-1, 1, 2), None, winSize=(gm.LK_WIN, gm.LK_WIN),
        maxLevel=gm.LK_LEVELS, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 0.01))
    tracked = tracked.reshape(-1, 2).astype(np.float64)
    ok = status.reshape(-1).astype(bool)
    if len(blobs):
        d = np.linalg.norm(blobs[None, :, :] - tracked[:, None, :], axis=2)
        j = d.argmin(axis=1)
        near = d[np.arange(len(tracked)), j] < gm.SNAP_RADIUS
        tracked[near] = blobs[j[near]]
    return tracked, ok


def analyse_episode(ep: int, gel: Path, n: int, factor: int, anchor: np.ndarray) -> dict:
    """``anchor[t]``: kept frame t is a no-contact frame. There the incremental track is first compared with the
    reference (``residual``, true displacement ~0) and then re-anchored to the one-step result, so every grasp is
    tracked from a clean start."""
    raw_count = len(list(gel.glob("*.jpg")))
    last = min(raw_count, factor * (n - 1) + 1)
    rgb0, g_prev, md5_prev = read_gray(gel / "1.jpg")
    ref = gm.build_reference(rgb0)
    gm.check_reference(ref)
    pos = ref.centers.astype(np.float64).copy()
    one = np.full((n, gm.NUM_POINTS, 2), np.nan, np.float32)
    inc = np.zeros((n, gm.NUM_POINTS, 2), np.float32)
    step = np.zeros(n, np.float32)
    lost = np.zeros(n, np.int16)
    residual = np.full(n, np.nan, np.float32)
    repeats = 0
    one[0] = 0
    window_step, window_lost = 0.0, 0
    for k in range(2, last + 1):  # raw JPEG numbers
        rgb, g, md5 = read_gray(gel / f"{k}.jpg")
        if md5 == md5_prev:
            repeats += 1
        else:
            blobs, _ = gm.detect_markers(rgb)
            new, ok = lk_step(g_prev, g, pos, blobs)
            moved = np.linalg.norm(new - pos, axis=1)
            window_step = max(window_step, float(np.nanmax(np.where(ok, moved, 0))))
            window_lost = max(window_lost, int((~ok).sum()))
            pos = np.where(ok[:, None], new, pos)
            g_prev, md5_prev = g, md5
        if (k - 1) % factor == 0:
            t = (k - 1) // factor
            inc[t] = pos - ref.centers
            values, _ = gm.encode(ref, rgb)
            one[t] = values[:, :2]
            step[t] = window_step
            lost[t] = window_lost
            if anchor[t]:
                residual[t] = float(np.linalg.norm(inc[t], axis=1).max())
                if np.linalg.norm(one[t], axis=1).max() < ANCHOR_MAX * ref.pitch_px:
                    pos = ref.centers + one[t].astype(np.float64)
            window_step, window_lost = 0.0, 0
    return {"ep": ep, "one": one, "inc": inc, "step": step, "lost": lost, "residual": residual,
            "pitch": float(ref.pitch_px),
            "repeats": repeats, "raw_frames": last}


def load_dataset(root: Path) -> tuple[pd.DataFrame, dict[int, str], int]:
    files = sorted((root / "data").glob("*/*.parquet"))
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state", "phase_index"])
                    for f in files], ignore_index=True)
    df["gripper"] = df["observation.state"].map(lambda s: float(s[GRIPPER_INDEX]))
    df["phase"] = df["phase_index"].map(lambda p: int(np.asarray(p).reshape(-1)[0]))
    labels = json.loads((root / "meta/phase_labels.json").read_text(encoding="utf-8"))
    raw_dirs = {int(e["episode_index"]): e["raw_dir"] for e in labels["episodes"]}
    resample = root / "meta/resample.json"
    factor = int(json.loads(resample.read_text())["factor"]) if resample.exists() else 1
    return df.sort_values(["episode_index", "frame_index"]), raw_dirs, factor


def no_contact(grip: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Open gripper in a release phase, at least MARGIN frames from any other frame; never frame 0."""
    noc = (grip > OPEN) & np.isin(phase, NOC_PHASES)
    keep = noc.copy()
    for a, b in runs(~noc):
        keep[max(a - MARGIN, 0):min(b + MARGIN, len(noc))] = False
    keep[0] = False
    return keep


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of the True runs."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return list(zip(edges[::2], edges[1::2]))


def _job(ep, gel, n, factor, anchor, cache):
    out = cache / f"ep_{ep:03d}.npz"
    if out.exists():
        return ep, 0.0
    t0 = time.time()
    r = analyse_episode(ep, gel, n, factor, anchor)
    np.savez_compressed(out, **r)
    return ep, time.time() - t0


def grasp_windows(grip: np.ndarray, noc: np.ndarray) -> list[tuple[int, int, int | None]]:
    """(start, end, check): a closed run of the gripper extended to the next no-contact frame ``check``."""
    out = []
    for a, b in runs(grip < CLOSED):
        later = np.flatnonzero(noc[b:])
        check = int(b + later[0]) if later.size else None
        out.append((a, check if check is not None else len(grip), check))
    return out


def statistics(df: pd.DataFrame, cache: Path) -> dict:
    per_episode, tables = [], []
    totals = {"grasps": 0, "resolved": 0, "unresolved": 0, "no_release_check": 0,
              "resolved_with_one_step_error": 0}
    last = {"resolved": 0, "unresolved": 0, "no_release_check": 0, "resolved_with_one_step_error": 0}
    for ep, g in df.groupby("episode_index"):
        r = np.load(cache / f"ep_{ep:03d}.npz")
        pitch = float(r["pitch"])
        half = pitch / 2
        grip, phase = g["gripper"].to_numpy(), g["phase"].to_numpy()
        noc = no_contact(grip, phase)
        gap = np.linalg.norm(r["one"] - r["inc"], axis=2)
        wrong = (gap > half) | ~np.isfinite(gap)  # [n, 63]: one-step and incremental disagree
        one_far = np.linalg.norm(r["one"], axis=2) > 0.4 * pitch  # near the ambiguity limit
        status = np.full(len(g), "outside", object)
        windows = grasp_windows(grip, noc)
        ep_rec = {"episode": int(ep), "frames": int(len(g)), "grasps": len(windows), "resolved": 0,
                  "unresolved": 0, "one_step_error_frames": 0, "unresolved_frames": 0}
        for k, (a, b, check) in enumerate(windows):
            is_last = k == len(windows) - 1
            if check is None:
                kind = "no_release_check"
            elif r["residual"][check] < CLEAN * pitch:
                kind = "resolved"
            else:
                kind = "unresolved"
            status[a:b] = kind
            totals["grasps"] += 1
            totals[kind] += 1
            if is_last:
                last[kind] += 1
            if kind == "resolved":
                ep_rec["resolved"] += 1
                err = int(wrong[a:b].any(axis=1).sum())
                ep_rec["one_step_error_frames"] += err
                if err:
                    totals["resolved_with_one_step_error"] += 1
                    if is_last:
                        last["resolved_with_one_step_error"] += 1
            elif kind == "unresolved":
                ep_rec["unresolved"] += 1
                ep_rec["unresolved_frames"] += int(b - a)
        tables.append(pd.DataFrame({"ep": ep, "phase": phase, "status": status, "n_wrong": wrong.sum(axis=1),
                                    "one_far": one_far.any(axis=1), "fast": r["step"] > half,
                                    "last": np.isin(np.arange(len(g)), np.arange(*windows[-1][:2])) if windows
                                    else np.zeros(len(g), bool)}))
        ep_rec["residual_pitch_max"] = round(float(np.nanmax(r["residual"]) / pitch), 3) if noc.any() else None
        per_episode.append(ep_rec)
    t = pd.concat(tables, ignore_index=True)
    resolved = t.status == "resolved"

    def share(mask):
        mask = np.asarray(mask)
        return {"frames": int(mask.sum()), "one_step_error": round(float((t.n_wrong[mask] > 0).mean()), 4)
                if mask.any() else None,
                "one_step_error_ge5_markers": round(float((t.n_wrong[mask] >= 5).mean()), 4) if mask.any() else None}

    return {
        "frames": int(len(t)), "episodes": len(per_episode),
        "grasps": totals, "last_grasp": last,
        "frames_by_status": {k: int(v) for k, v in t.status.value_counts().items()},
        "one_step_error_in_resolved_grasps": {
            "all": share(resolved), "last_grasp": share(resolved & t["last"]),
            "other_grasps": share(resolved & ~t["last"]),
            "by_phase": {int(p): share(resolved & (t.phase == p)) for p in sorted(t.phase.unique())}},
        "disagreement_outside_grasps": share(t.status == "outside"),
        "one_step_over_0.4_pitch_frames": {k: int((t.one_far & (t.status == k)).sum()) for k in t.status.unique()},
        "fast_step_frames": int(t.fast.sum()),
        "per_episode": per_episode,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="LeRobot dataset with phase_labels.json")
    parser.add_argument("--raw", type=Path, required=True, help="raw collect_data directory")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--episodes", type=int, nargs="*", help="only these episodes (default all)")
    args = parser.parse_args()
    df, raw_dirs, factor = load_dataset(args.root)
    if args.episodes:
        df = df[df.episode_index.isin(args.episodes)]
    args.cache.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(_job, ep, args.raw / raw_dirs[ep] / RAW_GEL_DIR, len(g), factor,
                               no_contact(g["gripper"].to_numpy(), g["phase"].to_numpy()), args.cache)
                   for ep, g in df.groupby("episode_index")]
        for i, f in enumerate(as_completed(futures), 1):
            ep, s = f.result()
            print(f"[{i}/{len(futures)} {time.time() - t0:.0f}s] episode {ep} {s:.1f}s", flush=True)
    summary = statistics(df, args.cache)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=int), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_episode"}, indent=2, ensure_ascii=False,
                     default=int))


if __name__ == "__main__":
    main()
