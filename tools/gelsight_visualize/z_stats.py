"""Z statistics for the GelSight contract: per-marker baseline, deadband, broken-corner bias and scale s_z.

Two steps in one command:

1. encode (skipped for episodes already in ``--cache``): decode every GelSight frame of every episode, take
   frame 0 as the reference, run ``markers.encode`` and save ``<cache>/ep_XXX.npz`` with
   ``values`` float32 [n, 63, 3] (dx_px, dy_px, Z), ``phase``, ``gripper``, ``frame_mad`` (mean |I_t - I_{t-1}|
   over all pixels and channels of the decoded RGB, NaN for frame 0), ``centers``, ``cells``, ``pitch_px``.
2. statistics over the whole cache -> printed tables and a JSON summary (``--out``).

    # needs the four-phase v1 phase_index (phase 2/3 = released): Cup_top_1216_phases_21hz, deleted from 118 on
    # 2026-12-20; the Hub copy is no longer public. Rebuild it from Cup_top_1216_phase_labels with
    # tools/planner/phase_labels_to_lerobot.py + tools/dataset_fixes/lerobot_v3_downsample.py. The two-state v3 dataset has no phase 2/3.
    python tools/gelsight_visualize/z_stats.py --root ~/Gelsight/dataset_lerobot/Cup_top_1216_phases_21hz \
        --raw ~/Gelsight/datasets/Cup_top_1216/collect_data \
        --cache /tmp/te_zstats/cache --out /tmp/te_zstats/z_stats.json --workers 16
    # same statistics on the recorded JPEGs instead of the dataset video (one lossy step less)
    python tools/gelsight_visualize/z_stats.py ... --source raw --cache /tmp/te_zstats/cache_raw \
        --out /tmp/te_zstats/z_stats_raw.json

Frame sets (episode-local frame index t):
- no contact: phase 2 or 3, gripper > NOC_GRIPPER, t > 0 (frame 0 is the reference, Z = 0 by construction),
  and at least MARGIN frames away from any change of ``phase_index``;
- contact: phase 0 or 1, gripper < CONTACT_GRIPPER, same margin.
- repeat: the recorded GelSight JPEG of this frame is byte-identical (md5) to the previous frame's JPEG. Needs
  ``--raw`` (the ``collect_data`` directory; episodes are mapped through ``meta/phase_labels.json`` ``raw_dir``,
  21 Hz frame t <-> ``gel1Img/{factor * t + 1}.jpg`` with ``factor`` from ``meta/resample.json``). The dataset
  video was re-encoded, so decoded repeats are not identical and ``frame_mad`` cannot tell them apart reliably;
  without ``--raw`` the fallback is ``frame_mad < REPEAT_MAD``. Every statistic is reported for all frames and
  for repeats removed ("dedup").

Needs numpy, opencv, av, pandas (the ``xtrainer-pi05`` env).
"""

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import markers  # noqa: E402

GRIPPER_INDEX = 6  # observation.state[6]: ~0 closed, ~0.97 open
NOC_GRIPPER = 0.9
CONTACT_GRIPPER = 0.5
NOC_PHASES = (2, 3)  # release_continue, release_end
CONTACT_PHASES = (0, 1)  # grasp_incomplete, grasp_complete
# frames dropped on each side of a phase change; GelSight Z lags the phase change by up to 9 frames
MARGIN = 10
LAG_SEARCH = (-15, 40)  # frames around a closed/open change searched for the Z step
# median-over-markers Z below / above which the gel counts as released / pressed
LAG_OFF_Z, LAG_ON_Z = 6.0, 8.0
REPEAT_MAD = 0.5  # grey levels, fallback repeat test without --raw (unreliable, see docstring)
RAW_GEL_DIR = "gel1Img"
RAW_FIRST_INDEX = 1  # raw JPEGs are numbered from 1
MISTRACK_PX = 16.0  # half a marker pitch
CORNER = 0  # broken corner point (row 0, col 0)
TARGET_P99 = 0.7  # contact-point Z p99 after scaling (Sharpa active taxels: median 0.343, p99 0.729)
SHARPA_ACTIVE_MEDIAN = 0.343
SHARPA_NONZERO_FRACTION = 0.08
QS = (0.5, 0.95, 0.99, 0.999)
DEADBAND_QS = (0.99, 0.995, 0.999)


# ---------------------------------------------------------------- encode


def _raw_repeat(raw_gel: Path, n: int, factor: int) -> np.ndarray:
    """[n] bool: the JPEG behind 21 Hz frame t is byte-identical to the one behind frame t-1."""
    digests = []
    for t in range(n):
        path = raw_gel / f"{factor * t + RAW_FIRST_INDEX}.jpg"
        digests.append(hashlib.md5(path.read_bytes()).hexdigest())
    return np.array([False] + [digests[t] == digests[t - 1] for t in range(1, n)])


def _raw_frames(raw_gel: Path, n: int, factor: int) -> dict[int, np.ndarray]:
    out = {}
    for t in range(n):
        bgr = cv2.imread(str(raw_gel / f"{factor * t + RAW_FIRST_INDEX}.jpg"))
        if bgr is None:
            raise FileNotFoundError(raw_gel / f"{factor * t + RAW_FIRST_INDEX}.jpg")
        out[t] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return out


def _encode_episode(
    root: Path,
    fps: float,
    row: dict,
    lowdim: pd.DataFrame,
    out: Path,
    raw_gel: Path | None,
    factor: int,
    source: str,
) -> str:
    t_start = time.time()
    n = int(row["length"])
    if source == "raw":
        frames = _raw_frames(raw_gel, n, factor)
    else:
        frames = markers.decode_frames(root, row, fps=fps, step=1)
    if sorted(frames) != list(range(n)):
        raise RuntimeError(f"episode {row['episode_index']}: decoded {len(frames)} of {n} frames")
    ref = markers.build_reference(frames[0])
    try:
        markers.check_reference(ref)
    except ValueError as e:
        raise RuntimeError(f"episode {row['episode_index']}: {e}") from e
    values = np.empty((n, 63, 3), np.float32)
    mad = np.full(n, np.nan, np.float32)
    prev = None
    for t in range(n):
        rgb = frames[t]
        values[t] = markers.encode(ref, rgb)[0]
        if prev is not None:
            mad[t] = np.abs(rgb.astype(np.int16) - prev.astype(np.int16)).mean()
        prev = rgb
    if len(lowdim) != n or not np.array_equal(lowdim["frame_index"].to_numpy(), np.arange(n)):
        raise RuntimeError(f"episode {row['episode_index']}: parquet rows do not match the video length")
    extra = {} if raw_gel is None else {"raw_repeat": _raw_repeat(raw_gel, n, factor)}
    np.savez(
        out,
        **extra,
        values=values,
        phase=lowdim["phase_index"].to_numpy(np.int64),
        gripper=np.stack(lowdim["observation.state"].to_numpy())[:, GRIPPER_INDEX].astype(np.float32),
        frame_mad=mad,
        centers=ref.centers,
        cells=ref.cells,
        pitch_px=np.float64(ref.pitch_px),
    )
    return f"episode {row['episode_index']:3d}: {n} frames in {time.time() - t_start:.0f}s"


def encode_all(root: Path, cache: Path, workers: int, raw: Path | None, source: str) -> None:
    """Encode every episode that is not in the cache yet, one process per episode."""
    cache.mkdir(parents=True, exist_ok=True)
    fps = float(json.loads((root / "meta/info.json").read_text())["fps"])
    resample = root / "meta/resample.json"
    factor = int(json.loads(resample.read_text())["factor"]) if resample.exists() else 1
    raw_dirs = {}
    if raw is not None:
        labels = json.loads((root / "meta/phase_labels.json").read_text())
        raw_dirs = {int(e["episode_index"]): raw / e["raw_dir"] / RAW_GEL_DIR for e in labels["episodes"]}
    table = markers.episode_table(root)
    data = pd.concat(pd.read_parquet(p) for p in sorted((root / "data").glob("*/*.parquet")))
    todo = [ep for ep in table.index if not (cache / f"ep_{ep:03d}.npz").exists()]
    if source == "raw" and raw is None:
        raise ValueError("--source raw needs --raw")
    print(
        f"encode: {len(table)} episodes, {len(todo)} to do, fps {fps}, source {source}, {workers} workers",
        flush=True,
    )
    t_start = time.time()
    with ProcessPoolExecutor(workers) as pool:
        jobs = {}
        for ep in todo:
            lowdim = data[data["episode_index"] == ep].sort_values("frame_index")
            row = table.loc[ep].to_dict()
            out = cache / f"ep_{ep:03d}.npz"
            jobs[
                pool.submit(_encode_episode, root, fps, row, lowdim, out, raw_dirs.get(ep), factor, source)
            ] = ep
        for i, job in enumerate(as_completed(jobs), 1):
            print(f"[{i}/{len(todo)} {time.time() - t_start:.0f}s] {job.result()}", flush=True)


# ---------------------------------------------------------------- statistics


def load_cache(cache: Path) -> dict[str, np.ndarray]:
    """Concatenate the cached episodes; ``margin`` marks frames within MARGIN of a phase change."""
    parts = {
        k: [] for k in ("values", "phase", "gripper", "mad", "raw_repeat", "episode", "t", "n", "margin")
    }
    files = sorted(cache.glob("ep_*.npz"))
    if not files:
        raise FileNotFoundError(f"no ep_*.npz in {cache}")
    for f in files:
        d = np.load(f)
        n = len(d["phase"])
        phase = d["phase"]
        change = np.flatnonzero(np.diff(phase) != 0)  # change between t and t+1
        near = np.zeros(n, bool)
        for c in change:
            near[max(c + 1 - MARGIN, 0) : c + 1 + MARGIN] = True  # MARGIN frames on each side of the boundary
        parts["values"].append(d["values"])
        parts["phase"].append(phase)
        parts["gripper"].append(d["gripper"])
        parts["mad"].append(d["frame_mad"])
        parts["raw_repeat"].append(d["raw_repeat"] if "raw_repeat" in d else np.full(n, -1, np.int8))
        parts["episode"].append(np.full(n, int(f.stem[3:])))
        parts["t"].append(np.arange(n))
        parts["n"].append(np.full(n, n))
        parts["margin"].append(near)
    return {k: np.concatenate(v) for k, v in parts.items()}


def q(x: np.ndarray, qs=QS) -> list[float]:
    """Quantiles as a list of floats (NaN for an empty array)."""
    return [float(v) for v in np.quantile(x, qs)] if x.size else [float("nan")] * len(qs)


def r3(x):
    """Round floats to 4 decimals, recursively, for the JSON summary."""
    if isinstance(x, dict):
        return {k: r3(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r3(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 4)
    if isinstance(x, np.integer):
        return int(x)
    return x


def per_point_q(z: np.ndarray, qs=QS) -> np.ndarray:
    """z [N, 63] -> [len(qs), 63]."""
    return np.quantile(z, qs, axis=0)


def summarise_points(arr: np.ndarray) -> dict:
    """63 per-point values -> corner, others' median / min / max."""
    others = np.delete(arr, CORNER)
    return {
        "corner": float(arr[CORNER]),
        "others_median": float(np.median(others)),
        "others_min": float(others.min()),
        "others_max": float(others.max()),
        "others_argmax": int(np.delete(np.arange(63), CORNER)[others.argmax()]),
    }


def analyse(data: dict, keep: np.ndarray) -> dict:
    """All statistics on the frames where ``keep`` is True."""
    z = data["values"][..., 2]
    disp = np.hypot(data["values"][..., 0], data["values"][..., 1])
    ok_z = ~np.isnan(z).any(1)
    base = keep & ok_z & ~data["margin"]
    noc = base & np.isin(data["phase"], NOC_PHASES) & (data["gripper"] > NOC_GRIPPER) & (data["t"] > 0)
    con = base & np.isin(data["phase"], CONTACT_PHASES) & (data["gripper"] < CONTACT_GRIPPER)
    allf = keep & ok_z
    res: dict = {
        "frames": {
            "kept": int(keep.sum()),
            "z_nan_frames": int((keep & ~ok_z).sum()),
            "no_contact": int(noc.sum()),
            "contact": int(con.sum()),
            "neither": int((allf & ~noc & ~con).sum()),
        }
    }
    zn, zc, za = z[noc], z[con], z[allf]

    # 2. no-contact distribution per point
    pq = per_point_q(zn)
    res["no_contact_per_point"] = {f"p{100 * qq:g}": summarise_points(pq[i]) for i, qq in enumerate(QS)}
    res["no_contact_per_point_lists"] = {f"p{100 * qq:g}": pq[i].tolist() for i, qq in enumerate(QS)}
    res["no_contact_pooled_62"] = dict(
        zip([f"p{100 * qq:g}" for qq in QS], q(np.delete(zn, CORNER, 1).ravel()))
    )

    eps = np.unique(data["episode"][noc])
    ep_med = np.stack([np.median(z[noc & (data["episode"] == e)], 0) for e in eps])  # [E, 63]
    first = data["t"] < data["n"] / 3
    last = data["t"] >= 2 * data["n"] / 3
    drift = []
    for e in eps:
        m = noc & (data["episode"] == e)
        if (m & first).sum() >= 10 and (m & last).sum() >= 10:
            drift.append(np.median(z[m & last], 0) - np.median(z[m & first], 0))
    drift = np.stack(drift)
    res["episode_spread"] = {
        "episodes": len(eps),
        "per_point_std_across_episode_medians": summarise_points(ep_med.std(0)),
        "pattern_corr_episode_vs_pooled_62": dict(
            zip(
                ["min", "p5", "median", "p95", "max"],
                q(
                    np.array(
                        [
                            np.corrcoef(np.delete(m, CORNER), np.delete(np.median(zn, 0), CORNER))[0, 1]
                            for m in ep_med
                        ]
                    ),
                    (0, 0.05, 0.5, 0.95, 1),
                ),
            )
        ),
        "per_point_range_across_episode_medians": summarise_points(ep_med.max(0) - ep_med.min(0)),
        "episode_median_of_62_points": dict(
            zip(
                ["min", "p5", "median", "p95", "max"],
                q(np.median(np.delete(ep_med, CORNER, 1), 1), (0, 0.05, 0.5, 0.95, 1)),
            )
        ),
        "corner_episode_median": dict(
            zip(["min", "p5", "median", "p95", "max"], q(ep_med[:, CORNER], (0, 0.05, 0.5, 0.95, 1)))
        ),
    }
    res["drift_last_minus_first_third"] = {
        "episodes": len(drift),
        "median_over_episodes": summarise_points(np.median(drift, 0)),
        "episode_mean_over_62_points": dict(
            zip(
                ["min", "p5", "median", "p95", "max"],
                q(np.delete(drift, CORNER, 1).mean(1), (0, 0.05, 0.5, 0.95, 1)),
            )
        ),
    }

    # 3. baselines
    b_point = np.median(zn, 0)
    b_glob62 = float(np.median(np.delete(zn, CORNER, 1)))
    b_glob63 = float(np.median(zn))
    baselines = {
        "global_63": np.full(63, b_glob63),
        "global_62_plus_corner_bias": np.r_[b_point[CORNER], np.full(62, b_glob62)],
        "per_point": b_point,
    }
    res["baseline"] = {
        "global_63": b_glob63,
        "global_62": b_glob62,
        "corner_median": float(b_point[CORNER]),
        "corner_excess_over_others_median": float(b_point[CORNER] - np.median(np.delete(b_point, CORNER))),
        "corner_excess_over_global_62": float(b_point[CORNER] - b_glob62),
        "per_point": b_point.tolist(),
    }
    cmp = {}
    for name, b in baselines.items():
        r = zn - b
        pp99 = np.quantile(r, 0.99, 0)
        cmp[name] = {
            "pooled_residual": dict(
                zip(["p50", "p99", "p99.5", "p99.9"], q(r.ravel(), (0.5, 0.99, 0.995, 0.999)))
            ),
            "per_point_median_residual": summarise_points(np.median(r, 0)),
            "per_point_p99_residual": summarise_points(pp99),
            "per_point_p99_residual_spread": float(pp99.max() - pp99.min()),
        }
    res["baseline_comparison"] = cmp

    # 4. deadband, 5. scale, 6. non-zero fraction -- for every baseline option
    out = {}
    for name, b in baselines.items():
        rn, rc, ra = zn - b, zc - b, za - b
        rows = {}
        cands = {f"global_p{100 * qq:g}": float(np.quantile(rn, qq)) for qq in DEADBAND_QS}
        cands.update({f"per_point_p{100 * qq:g}": np.quantile(rn, qq, 0) for qq in DEADBAND_QS})
        cands.update({f"fixed_{v:g}": float(v) for v in (1.0, 1.5, 2.0, 3.0)})
        for cname, d in cands.items():
            yn, yc, ya = np.maximum(rn - d, 0), np.maximum(rc - d, 0), np.maximum(ra - d, 0)
            act = yc[yc > 0]
            s_z = float(np.quantile(act, 0.99) / TARGET_P99) if act.size else float("nan")
            ep_p99 = []
            for e in np.unique(data["episode"][con]):
                ye = yc[data["episode"][con] == e]
                if (ye > 0).sum() >= 100:
                    ep_p99.append(np.quantile(ye[ye > 0], 0.99))
            rows[cname] = {
                "deadband": float(np.mean(d)) if np.ndim(d) else float(d),
                "deadband_corner": float(d[CORNER]) if np.ndim(d) else float(d),
                "no_contact_nonzero_fraction": float((yn > 0).mean()),
                "no_contact_nonzero_fraction_corner": float((yn[:, CORNER] > 0).mean()),
                "contact_active_fraction_soft": float((yc > 0).mean()),
                "contact_active_fraction_without_deadband": float((rc > 0).mean()),
                "contact_raw_residual_median": float(np.median(rc)),
                "contact_active_median": float(np.median(act)) if act.size else float("nan"),
                "contact_active_p99": float(np.quantile(act, 0.99)) if act.size else float("nan"),
                "contact_active_p999": float(np.quantile(act, 0.999)) if act.size else float("nan"),
                "contact_active_max": float(act.max()) if act.size else float("nan"),
                "episode_active_p99": dict(
                    zip(["min", "p5", "median", "p95", "max"], q(np.array(ep_p99), (0, 0.05, 0.5, 0.95, 1)))
                ),
                "s_z": s_z,
                "scaled_contact_active_median": float(np.median(act) / s_z) if act.size else float("nan"),
                "clip_fraction_contact_point_frames": float((yc / s_z > 1).mean()),
                "clip_fraction_contact_active": float((act / s_z > 1).mean()) if act.size else float("nan"),
                "clip_fraction_all_point_frames": float((ya / s_z > 1).mean()),
                "nonzero_fraction_all_point_frames": float((ya > 0).mean()),
                "nonzero_fraction_no_contact": float((yn > 0).mean()),
            }
        out[name] = rows
    res["deadband_scale"] = out

    # 7. sanity: mis-tracked frames, corner in contact
    maxd = np.nanmax(np.where(np.isnan(disp), -1, disp), 1)
    lost = np.isnan(disp).any(1)
    mis = maxd > MISTRACK_PX
    zc_mean = z.mean(1)
    res["mistrack"] = {
        "frames_maxdisp_gt_16px_contact": int((con & mis).sum()),
        "frames_maxdisp_gt_16px_no_contact": int((noc & mis).sum()),
        "frames_any_marker_lost_contact": int((con & lost).sum()),
        "frames_any_marker_lost_no_contact": int((noc & lost).sum()),
        "contact_meanZ_quantiles_maxdisp_le_16": q(zc_mean[con & ~mis], (0.5, 0.9, 0.99)),
        "contact_meanZ_quantiles_maxdisp_gt_16": q(zc_mean[con & mis], (0.5, 0.9, 0.99)),
        "no_contact_meanZ_quantiles_maxdisp_le_16": q(zc_mean[noc & ~mis], (0.5, 0.9, 0.99)),
        "no_contact_meanZ_quantiles_maxdisp_gt_16": q(zc_mean[noc & mis], (0.5, 0.9, 0.99)),
        "contact_maxdisp_quantiles": q(maxd[con], (0.5, 0.9, 0.99)),
        "no_contact_maxdisp_quantiles": q(maxd[noc], (0.5, 0.9, 0.99, 0.999)),
    }
    others_c = np.delete(zc, CORNER, 1)
    res["corner_contact"] = {
        "corner_contact_Z": dict(zip(["p50", "p90", "p99"], q(zc[:, CORNER], (0.5, 0.9, 0.99)))),
        "others_contact_Z": dict(zip(["p50", "p90", "p99"], q(others_c.ravel(), (0.5, 0.9, 0.99)))),
        "neighbours_1_9_10_contact_Z": dict(
            zip(["p50", "p90", "p99"], q(zc[:, [1, 9, 10]].ravel(), (0.5, 0.9, 0.99)))
        ),
        "corner_contact_minus_baseline_p50": float(np.median(zc[:, CORNER]) - b_point[CORNER]),
        "neighbours_contact_minus_baseline_p50": float(np.median(zc[:, [1, 9, 10]] - b_point[[1, 9, 10]])),
    }
    res["contact_raw_Z"] = dict(zip(["p50", "p90", "p99", "p99.9"], q(zc.ravel(), (0.5, 0.9, 0.99, 0.999))))
    res["contact_raw_Z_per_point_median"] = np.median(zc, 0).tolist()
    return res


def print_tables(summary: dict) -> None:
    """Print the key numbers of the summary."""
    for tag in ("all", "dedup"):
        a = summary[tag]
        print(f"\n===== {tag} frames =====")
        print("frames:", a["frames"])
        print("no-contact per point (corner | others median [min, max]):")
        for k, v in a["no_contact_per_point"].items():
            print(
                f"  {k:6s} {v['corner']:7.3f} | {v['others_median']:6.3f} [{v['others_min']:.3f}, {v['others_max']:.3f}]"
            )
        print("pooled 62:", {k: round(v, 3) for k, v in a["no_contact_pooled_62"].items()})
        es = a["episode_spread"]
        print("episode spread: std of episode medians", r3(es["per_point_std_across_episode_medians"]))
        print(
            "  episode median (62 pts):",
            r3(es["episode_median_of_62_points"]),
            "corner:",
            r3(es["corner_episode_median"]),
        )
        print("drift last-first third:", r3(a["drift_last_minus_first_third"]))
        print("baseline:", r3({k: v for k, v in a["baseline"].items() if k != "per_point"}))
        for name, c in a["baseline_comparison"].items():
            print(
                f"  {name:28s} pooled {r3(c['pooled_residual'])}  per-point p99 corner {c['per_point_p99_residual']['corner']:.3f} "
                f"others [{c['per_point_p99_residual']['others_min']:.3f}, {c['per_point_p99_residual']['others_max']:.3f}]"
            )
        for name in ("global_62_plus_corner_bias", "per_point"):
            print(f"deadband/scale with baseline {name}:")
            print(
                f"  {'cand':18s} {'d':>6s} {'nocNZ':>7s} {'conAct':>7s} {'actMed':>7s} {'actP99':>7s} {'s_z':>7s} "
                f"{'medSc':>6s} {'clipC':>7s} {'clipAll':>8s} {'nzAll':>7s}"
            )
            for cname, r in a["deadband_scale"][name].items():
                print(
                    f"  {cname:18s} {r['deadband']:6.3f} {r['no_contact_nonzero_fraction']:7.4f} "
                    f"{r['contact_active_fraction_soft']:7.4f} {r['contact_active_median']:7.3f} {r['contact_active_p99']:7.3f} "
                    f"{r['s_z']:7.3f} {r['scaled_contact_active_median']:6.3f} {r['clip_fraction_contact_point_frames']:7.4f} "
                    f"{r['clip_fraction_all_point_frames']:8.5f} {r['nonzero_fraction_all_point_frames']:7.4f}"
                )
        print("mistrack:", r3(a["mistrack"]))
        print("corner in contact:", r3(a["corner_contact"]))


def transition_lag(cache: Path) -> dict:
    """Frames from a closed/open phase change to the Z step (3 frames in a row past the threshold)."""
    lags = {"release": [], "grasp": []}
    for f in sorted(cache.glob("ep_*.npz")):
        d = np.load(f)
        closed = np.isin(d["phase"], CONTACT_PHASES)
        z = np.median(d["values"][..., 2], 1)
        n = len(z)
        for c in np.flatnonzero(np.diff(closed.astype(int)) != 0) + 1:
            release = bool(closed[c - 1])
            for j in range(max(c + LAG_SEARCH[0], 0), min(c + LAG_SEARCH[1], n - 2)):
                w = z[j : j + 3]
                if (release and (w < LAG_OFF_Z).all()) or (not release and (w > LAG_ON_Z).all()):
                    lags["release" if release else "grasp"].append(j - c)
                    break
    out = {}
    for k, v in lags.items():
        v = np.array(v)
        out[k] = {
            "events": len(v),
            "quantiles_p0_p5_p50_p95_p100": q(v, (0, 0.05, 0.5, 0.95, 1)),
            "counts": {int(a): int(b) for a, b in zip(*np.unique(v, return_counts=True))},
        }
    return out


def statistics(cache: Path, out: Path) -> None:
    """Statistics step: all frames and repeats removed, printed and written to ``out``."""
    data = load_cache(cache)
    mad = data["mad"]
    finite = mad[np.isfinite(mad)]
    edges = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 1e9]
    have_raw = bool((data["raw_repeat"] != -1).all())
    repeat = data["raw_repeat"].astype(bool) if have_raw else np.isfinite(mad) & (mad < REPEAT_MAD)
    raw_rep = data["raw_repeat"].astype(bool)
    mad_by_repeat = (
        {
            "raw_repeat": q(mad[raw_rep], (0.05, 0.5, 0.95)),
            "raw_distinct": q(mad[~raw_rep & np.isfinite(mad)], (0.05, 0.5, 0.95)),
        }
        if have_raw
        else None
    )
    summary = {
        "settings": {
            "noc": f"phase in {NOC_PHASES}, gripper > {NOC_GRIPPER}, t > 0, >= {MARGIN} frames from a phase change",
            "contact": f"phase in {CONTACT_PHASES}, gripper < {CONTACT_GRIPPER}, >= {MARGIN} frames from a phase change",
            "repeat": "raw JPEG md5 equals previous frame's" if have_raw else f"frame_mad < {REPEAT_MAD}",
            "mistrack_px": MISTRACK_PX,
            "target_p99": TARGET_P99,
        },
        "dataset": {
            "episodes": int(len(np.unique(data["episode"]))),
            "frames": int(len(data["phase"])),
            "phase_counts": {int(k): int(v) for k, v in zip(*np.unique(data["phase"], return_counts=True))},
            "margin_frames": int(data["margin"].sum()),
            "repeat_frames": int(repeat.sum()),
            "repeat_fraction": float(repeat.mean()),
            "frame_mad_quantiles_p5_p50_p95": mad_by_repeat,
            "frame_mad_histogram": {
                f"{a:g}-{b:g}": int(((finite >= a) & (finite < b)).sum())
                for a, b in zip(edges[:-1], edges[1:])
            },
            "z_lag_after_phase_change": transition_lag(cache),
        },
        "all": analyse(data, np.ones(len(mad), bool)),
        "dedup": analyse(data, ~repeat),
    }
    print("dataset:", summary["dataset"])
    print_tables(summary)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r3(summary), indent=1))
    print(f"\nwrote {out}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, required=True, help="LeRobot v3 dataset root")
    parser.add_argument("--cache", type=Path, required=True, help="per-episode .npz cache directory")
    parser.add_argument("--out", type=Path, required=True, help="JSON summary")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--raw", type=Path, help="raw collect_data directory, for exact repeat detection")
    parser.add_argument(
        "--source",
        choices=("video", "raw"),
        default="video",
        help="encode the dataset video (default, what training sees) or the recorded JPEGs (needs --raw; "
        "one lossy step, closer to a live sensor)",
    )
    parser.add_argument("--stats-only", action="store_true", help="skip the encode step, use the cache as is")
    args = parser.parse_args()
    root, cache = args.root.expanduser(), args.cache.expanduser()
    if not args.stats_only:
        encode_all(root, cache, args.workers, args.raw.expanduser() if args.raw else None, args.source)
    statistics(cache, args.out.expanduser())


if __name__ == "__main__":
    main()
