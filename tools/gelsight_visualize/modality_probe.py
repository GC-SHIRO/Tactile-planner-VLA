"""Compare LingBot-Touch modality routes for GelSight with linear probes on the frozen latent.

Reads the per-episode cache of ``z_stats.py`` (``values`` = [dx_px, dy_px, Z] per marker and frame,
episode frame 0 as reference), applies the contract in ``configs/xtrainer/tactile.json`` (Z zero
point and deadband, rotation to canonical axes, scales), encodes 16-frame windows with the frozen
encoder for each route and fits linear probes with episode-grouped cross-validation:

    visuotactile + z     Z only, positions divided by 12.2 mm
    magnetic     + xyz   [X, Y, Z], positions divided by 10.2 mm

Baselines on the same windows: the last frame's scaled signal (Z only, and X/Y/Z) and the window's
per-point mean and last-minus-first difference. A route is only worth its cost if it beats them.

Probe tasks (labels from the dataset parquet):

    contact      gripper closed (phase 0/1, gripper < 0.5) vs open (phase 2/3, gripper > 0.9),
                 10 frames away from a phase change; a sanity check, Z alone solves it
    stroke_end   phase 1 grasp_complete vs phase 0 grasp_incomplete, gripper closed, no margin.
                 Every grasp is ~36 frames of phase 0 followed by 6-7 frames of phase 1 (the stroke
                 is done, release next), so a margin would remove all of phase 1. This is the
                 decision the policy has to take from touch; Z lags the phase by 4-5 frames, so
                 expect it to be hard
    phase        4-way phase_index on every anchor frame
    twist        joint-6 speed over the next 3 frames (state[5]), gripper closed; ridge R^2

    # $R needs the four-phase v1 phase_index (phase 2/3 = released): Cup_top_1216_phases_21hz, deleted from 118 on
    # 2026-12-20; the Hub copy is no longer public. Rebuild it from Cup_top_1216_phase_labels with
    # tools/planner/phase_labels_to_lerobot.py + tools/dataset_fixes/lerobot_v3_downsample.py. The two-state v3 dataset has no phase 2/3.
    python tools/gelsight_visualize/z_stats.py --root $R --raw $RAW --cache /tmp/gel_z_raw \
        --out /tmp/gel_z_raw/summary.json --source raw --workers 16
    PYTHONPATH=src python tools/gelsight_visualize/modality_probe.py --root $R --cache /tmp/gel_z_raw \
        --bundle checkpoints/lingbot-touch-tiny --out /tmp/gel_probe.json

Needs torch, LingBot-Touch (``pip install --no-deps -e third_party/lingbot-touch``) and the
``lerobot`` source on PYTHONPATH (for ``lerobot.policies.pi05.tactile``). No scikit-learn.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lerobot.policies.pi05.tactile import (
    build_tactile_input,
    encode_tactile,
    load_tactile_encoder,
    scaled_clip_fraction,
)

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from deploy.xtrainer.real.hardware import gelsight_markers  # noqa: E402
ROUTES = (("visuotactile", "z"), ("magnetic", "xyz"))
WINDOW = 16
MARGIN = 10
TWIST_AHEAD = 3
JOINT6 = 5  # observation.state[5] = joint 6 (wrist rotation)
GRIPPER = 6
FOLDS = 5
L2_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


# ---------------------------------------------------------------- data


def load_contract(path: Path) -> dict:
    c = json.loads(path.read_text(encoding="utf-8"))
    zero = gelsight_markers.load_contract(path)  # Z zero point and mm conversion, shared with the conversion
    rows, cols = c["layout"]["grid_rows_cols"]
    pitch = c["layout"]["marker_pitch_mm"]
    r, k = np.divmod(np.arange(rows * cols), cols)
    uv0 = np.stack([(k - cols // 2) * pitch, (r - rows // 2) * pitch, np.zeros(rows * cols)], 1)
    rotation = np.asarray(c["geometry"]["calibration"]["rotation"], float)
    return {
        "zero": zero,
        "pitch_mm": float(pitch),
        "scales": [float(s) for s in c["signal"]["scales_xyz"]],
        "rotation": rotation,
        "pos_mm": uv0 @ rotation.T,  # canonical positions in mm, before dividing by the radius
        "radius": {k: float(v) for k, v in c["geometry"]["radius_mm_by_modality"].items()},
        "sha256": c["encoder"]["bundle_sha256"],
        "config_sha256": c["encoder"]["bundle_config_sha256"],
        "latent_dim": int(c["encoder"]["latent_dim"]),
        "tubelet": int(c["encoder"]["tubelet_size"]),
        "finger": "index",
    }


def zero_signal(values: np.ndarray, pitch_px: float, contract: dict) -> tuple[np.ndarray, int]:
    """[n,63,3] raw [dx_px, dy_px, Z] -> stored units [dx_mm, dy_mm, Z'] (contract zero point).

    Lost markers (NaN) are counted and read as 0 here; the dataset conversion refuses them instead.
    """
    lost = int(np.isnan(values).any(-1).sum())
    return gelsight_markers.to_stored(np.nan_to_num(values, nan=0.0), pitch_px, contract["zero"]), lost


def load_episodes(root: Path, cache: Path, contract: dict) -> list[dict]:
    data = pd.concat(pd.read_parquet(p) for p in sorted((root / "data").glob("*/*.parquet")))
    episodes = []
    for f in sorted(cache.glob("ep_*.npz")):
        ep = int(f.stem[3:])
        d = np.load(f)
        low = data[data["episode_index"] == ep].sort_values("frame_index")
        state = np.stack(low["observation.state"].to_numpy()).astype(np.float32)
        phase = low["phase_index"].to_numpy(np.int64)
        if len(state) != len(d["phase"]) or not np.array_equal(phase, d["phase"]):
            raise RuntimeError(f"episode {ep}: cache and parquet disagree")
        signal, lost = zero_signal(d["values"], float(d["pitch_px"]), contract)
        n = len(phase)
        near = np.zeros(n, bool)
        for c in np.flatnonzero(np.diff(phase) != 0):
            near[max(c + 1 - MARGIN, 0) : c + 1 + MARGIN] = True
        j6 = state[:, JOINT6]
        twist = np.full(n, np.nan, np.float32)
        twist[: n - TWIST_AHEAD] = j6[TWIST_AHEAD:] - j6[: n - TWIST_AHEAD]
        episodes.append(
            {"episode": ep, "signal": signal, "lost": lost, "phase": phase, "gripper": state[:, GRIPPER],
             "near": near, "twist": twist}
        )
    return episodes


def anchors(episodes: list[dict], stride: int) -> pd.DataFrame:
    rows = []
    for i, e in enumerate(episodes):
        for t in range(WINDOW - 1, len(e["phase"]), stride):
            rows.append(
                {"i": i, "episode": e["episode"], "t": t, "phase": e["phase"][t], "gripper": e["gripper"][t],
                 "near": e["near"][t], "twist": e["twist"][t]}
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- features


def windows(episodes: list[dict], idx: pd.DataFrame) -> np.ndarray:
    return np.stack([episodes[i]["signal"][t - WINDOW + 1 : t + 1] for i, t in zip(idx["i"], idx["t"])])


def encode_route(encoder, sig: np.ndarray, contract: dict, modality: str, measurement: str, batch: int) -> dict:
    pos = contract["pos_mm"] / contract["radius"][modality]
    mask = np.ones(sig.shape[2], bool)
    kw = dict(
        pos_xyz=torch.tensor(pos, dtype=torch.float32), coverage_mask=torch.tensor(mask),
        rotation=torch.tensor(contract["rotation"], dtype=torch.float32), measurement=measurement,
        scales_xyz=contract["scales"],
    )
    mean_all, mean_last, clip = [], [], []
    for s in range(0, len(sig), batch):
        x = torch.from_numpy(sig[s : s + batch])
        out = encode_tactile(
            encoder, build_tactile_input(x, finger=contract["finger"], modality=modality, **kw)
        )
        latent = out.latent.float()  # [B,N,C]
        time_id = out.address.time_id
        last = time_id == time_id.max()
        mean_all.append(latent.mean(1).cpu())
        mean_last.append(latent[:, last].mean(1).cpu())
        clip.append(
            scaled_clip_fraction(
                x, rotation=kw["rotation"], coverage_mask=kw["coverage_mask"], measurement=measurement,
                scales_xyz=contract["scales"],
            )
            * len(x)
        )
    return {
        "features": torch.cat([torch.cat(mean_all), torch.cat(mean_last)], 1).numpy(),
        "tokens": int(latent.shape[1]),
        "clip_fraction": float(sum(clip) / len(sig)),
    }


def baselines(sig: np.ndarray, contract: dict) -> dict[str, np.ndarray]:
    canon = sig @ contract["rotation"].T / np.asarray(contract["scales"], np.float32)
    last, first, mean = canon[:, -1], canon[:, 0], canon.mean(1)
    flat = lambda a: a.reshape(len(a), -1)  # noqa: E731
    return {
        "raw_last_z": last[..., 2],
        "raw_last_xyz": flat(last),
        "raw_window_xyz": np.concatenate([flat(mean), flat(last - first)], 1),
    }


# ---------------------------------------------------------------- probes


def _standardise(xtr: torch.Tensor, xte: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mu, sd = xtr.mean(0), xtr.std(0).clamp_min(1e-6)
    return (xtr - mu) / sd, (xte - mu) / sd


def _logreg(x: torch.Tensor, y: torch.Tensor, classes: int, l2: float) -> torch.Tensor:
    w = torch.zeros(x.shape[1] + 1, classes, dtype=x.dtype, device=x.device, requires_grad=True)
    xb = torch.cat([x, torch.ones(len(x), 1, dtype=x.dtype, device=x.device)], 1)
    counts = torch.bincount(y, minlength=classes).clamp_min(1).to(x.dtype)
    weight = (len(y) / (classes * counts))[y]  # class-balanced
    opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.cross_entropy(xb @ w, y, reduction="none") * weight).mean()
        loss = loss + l2 * (w[:-1] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach()


def _balanced_accuracy(pred: torch.Tensor, y: torch.Tensor, classes: int) -> float:
    return float(np.mean([(pred[y == c] == c).float().mean().item() for c in range(classes) if (y == c).any()]))


def _auc(score: torch.Tensor, y: torch.Tensor) -> float:
    order = torch.argsort(score)
    ranks = torch.empty_like(score)
    ranks[order] = torch.arange(1, len(score) + 1, dtype=score.dtype, device=score.device)
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def folds_by_episode(groups: np.ndarray, k: int) -> list[np.ndarray]:
    eps = np.unique(groups)
    rng = np.random.default_rng(0)
    rng.shuffle(eps)
    return [np.isin(groups, part) for part in np.array_split(eps, k)]


def probe_classify(x: np.ndarray, y: np.ndarray, groups: np.ndarray, device: str) -> dict:
    classes = int(y.max()) + 1
    X = torch.tensor(x, dtype=torch.float64, device=device)
    Y = torch.tensor(y, dtype=torch.long, device=device)
    best = None
    for l2 in L2_GRID:  # choose L2 on the pooled out-of-fold score; report all
        preds = torch.empty(len(Y), dtype=torch.long, device=device)
        scores = torch.empty(len(Y), dtype=X.dtype, device=device)
        for test in folds_by_episode(groups, FOLDS):
            te = torch.tensor(test, device=device)
            xtr, xte = _standardise(X[~te], X[te])
            w = _logreg(xtr, Y[~te], classes, l2)
            logits = torch.cat([xte, torch.ones(len(xte), 1, dtype=X.dtype, device=device)], 1) @ w
            preds[te] = logits.argmax(1)
            scores[te] = logits[:, -1] - logits[:, 0] if classes == 2 else logits.max(1).values
        r = {"l2": l2, "balanced_accuracy": _balanced_accuracy(preds, Y, classes)}
        if classes == 2:
            r["auc"] = _auc(scores, Y)
        if best is None or r["balanced_accuracy"] > best["balanced_accuracy"]:
            best = r
    return best


def probe_regress(x: np.ndarray, y: np.ndarray, groups: np.ndarray, device: str) -> dict:
    X = torch.tensor(x, dtype=torch.float64, device=device)
    Y = torch.tensor(y, dtype=torch.float64, device=device)
    best = None
    for l2 in (1e-1, 1.0, 1e1, 1e2, 1e3):
        pred = torch.empty_like(Y)
        for test in folds_by_episode(groups, FOLDS):
            te = torch.tensor(test, device=device)
            xtr, xte = _standardise(X[~te], X[te])
            ytr = Y[~te]
            xb = torch.cat([xtr, torch.ones(len(xtr), 1, dtype=X.dtype, device=device)], 1)
            reg = l2 * torch.eye(xb.shape[1], dtype=X.dtype, device=device)
            reg[-1, -1] = 0
            w = torch.linalg.solve(xb.T @ xb + reg, xb.T @ ytr)
            pred[te] = torch.cat([xte, torch.ones(len(xte), 1, dtype=X.dtype, device=device)], 1) @ w
        r2 = float(1 - ((pred - Y) ** 2).sum() / ((Y - Y.mean()) ** 2).sum())
        if best is None or r2 > best["r2"]:
            best = {"l2": l2, "r2": r2}
    return best


def tasks(idx: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray, str]]:
    closed = (idx["phase"].isin([0, 1]) & (idx["gripper"] < 0.5)).to_numpy()
    opened = (idx["phase"].isin([2, 3]) & (idx["gripper"] > 0.9)).to_numpy()
    far = ~idx["near"].to_numpy()
    phase = idx["phase"].to_numpy()
    twist = idx["twist"].to_numpy()
    contact = (closed | opened) & far
    stroke = closed.copy()
    tw = closed & ~np.isnan(twist)
    return {
        "contact": (contact, closed[contact].astype(np.int64), "classify"),
        "stroke_end": (stroke, (phase[stroke] == 1).astype(np.int64), "classify"),
        "phase": (np.ones(len(idx), bool), phase, "classify"),
        "twist": (tw, twist[tw], "regress"),
    }


# ---------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="LeRobot v3 dataset root (21 Hz)")
    parser.add_argument("--cache", type=Path, required=True, help="z_stats.py cache (--source raw)")
    parser.add_argument("--bundle", type=Path, required=True, help="LingBot-Touch bundle directory")
    parser.add_argument("--contract", type=Path, default=REPO / "configs/xtrainer/tactile.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=2, help="anchor every N-th frame")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    t0 = time.time()

    contract = load_contract(args.contract)
    encoder = load_tactile_encoder(
        args.bundle, expected_sha256=contract["sha256"], expected_config_sha256=contract["config_sha256"],
        device=args.device, window=WINDOW, expected_latent_dim=contract["latent_dim"],
        expected_tubelet_size=contract["tubelet"],
    )
    episodes = load_episodes(args.root.expanduser(), args.cache.expanduser(), contract)
    idx = anchors(episodes, args.stride)
    sig = windows(episodes, idx)
    print(f"{len(episodes)} episodes, {len(idx)} windows {sig.shape}, "
          f"lost marker-frames {sum(e['lost'] for e in episodes)}", flush=True)

    features, routes = baselines(sig, contract), {}
    for modality, measurement in ROUTES:
        r = encode_route(encoder, sig, contract, modality, measurement, args.batch)
        name = f"{modality}_{measurement}"
        features[name] = r.pop("features")
        routes[name] = r
        print(f"{name}: {routes[name]} ({time.time() - t0:.0f}s)", flush=True)

    groups = idx["episode"].to_numpy()
    results = {}
    for task, (keep, y, kind) in tasks(idx).items():
        if kind == "classify" and len(np.unique(y)) < 2:
            raise RuntimeError(f"probe task {task}: only one class among {int(keep.sum())} windows")
        results[task] = {"windows": int(keep.sum()), "classes": np.bincount(y).tolist() if kind == "classify" else None}
        for name, x in features.items():
            fn = probe_classify if kind == "classify" else probe_regress
            results[task][name] = fn(x[keep], y, groups[keep], args.device)
            print(f"{task:10s} {name:18s} {results[task][name]}", flush=True)

    summary = {
        "dataset": str(args.root), "cache": str(args.cache), "bundle": str(args.bundle),
        "windows": int(len(idx)), "stride": args.stride, "window_frames": WINDOW, "margin": MARGIN,
        "folds": FOLDS, "routes": routes, "feature_dims": {k: int(v.shape[1]) for k, v in features.items()},
        "results": results, "seconds": round(time.time() - t0, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1))
    print(f"wrote {args.out} in {summary['seconds']}s")


if __name__ == "__main__":
    main()
