"""Build planner SFT data from the subtask-labelled Box_280 dataset.

Every sample is one autosteer query, rendered by the deployment code itself
(``VlmPlanner.build_messages``) so training and inference prompts are identical.
Images are written once as PNG under ``<out>/frames``; messages point at them.

    python tools/planner/make_planner_sft.py --root ~/dataset/Box_280 --out ~/planner/sft_v1
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from planner_common import DEFAULT_PROMPT, DONE, EpisodeVideo, load_dataset, load_settings, make_planner, \
    set_assessments, subtask_query  # noqa: E402

DUMMY = np.zeros((1, 1, 3), dtype=np.uint8)


def query_frames(length: int, fps: float, interval: float, latency: tuple[float, float], rng: random.Random,
                 done_tail_s: float) -> list[int]:
    """Frame of every regular query, as the autosteer loop would hit them.

    Queries inside the last ``done_tail_s`` seconds are dropped: that window is the "done" scene
    (box closed, arms pulled back), so labelling it "in progress" would contradict the done samples.
    """
    frames, t = [], rng.uniform(0.0, 0.5)
    while True:
        f = round(t * fps)
        if f >= length - 1:
            break
        if not frames or f > frames[-1]:
            frames.append(f)
        t += interval + rng.uniform(*latency)
    while frames and (length - 1 - frames[-1]) / fps < done_tail_s:
        frames.pop()
    return frames


def done_frames(length: int, fps: float, done_tail_s: float, n: int, rng: random.Random) -> list[int]:
    """The last frame plus ``n - 1`` other distinct frames from the last ``done_tail_s`` seconds."""
    tail = max(0, round(done_tail_s * fps))
    pool = list(range(max(0, length - 1 - tail), length - 1))
    return sorted(rng.sample(pool, min(max(n - 1, 0), len(pool)))) + [length - 1]


def scene_text(kind: str, prev: str | None, cur: str, end_states: dict[str, str]) -> str:
    if kind == "none":
        return "任务开始，还没有执行任何步骤"
    if kind == "in progress":
        return f"当前步骤尚未完成，还没有达到：{end_states[prev]}"
    if kind == "completed":
        return f"上一步已完成：{end_states[prev]}"
    return f"最后一步已完成：{end_states[prev]}，所有步骤都已完成"


def episode_samples(planner, settings, ep, fps, frames: list[int], dones: list[int], tag: str) -> list[dict]:
    """Samples for one pass over one episode.

    ``frames`` are the regular query frames; each frame in ``dones`` becomes one "done" sample that
    follows the last regular query (same history, different image), like the deployed loop would see
    if it happened to query at that moment.
    """
    labels = ep.labels
    regular = [(f, labels[f]) for f in frames]
    seq = regular + [(df, DONE) for df in dones]
    targets: list[dict] = []
    samples = []
    for j, (f, label) in enumerate(seq):
        k = min(j, len(regular))  # every done sample sits right after the last regular query
        prev = seq[k - 1][1] if k else None
        if label == DONE:
            kind = DONE
        elif k == 0:
            kind = "none"
        elif label == prev:
            kind = "in progress"
        else:
            kind = "completed"
        cmd = "completed" if kind == DONE else kind
        target = {"scene": scene_text(kind, prev, label, settings.end_states), "previous_command": cmd,
                  "instruction": label}
        lo = max(0, k - settings.history)
        hist = seq[lo:k]
        set_assessments(planner, [{"scene": targets[j]["scene"], "verdict": targets[j]["previous_command"]}
                                  for j in range(lo, k)])
        dummy = {key: DUMMY for key in settings.camera_keys}
        query = subtask_query(settings.goal, tuple((dummy, lab) for _, lab in hist))
        task = prev if k else settings.goal
        messages = planner.build_messages(dict(dummy), query, task)
        image_paths = [frame_path(ep.index, key, hf) for hf, _ in hist for key in settings.camera_keys]
        image_paths += [frame_path(ep.index, key, f) for key in settings.camera_keys]
        messages = attach_images(messages, image_paths)
        samples.append({
            "id": f"{tag}_ep{ep.index:03d}_q{j:03d}",
            "episode": ep.index,
            "frame": f,
            "t": round(f / fps, 3),
            "kind": kind,
            "label": label,
            "prev_label": prev,
            "messages": messages,
            "target": json.dumps(target, ensure_ascii=False),
        })
        targets.append(target)
    return samples


def frame_path(ep: int, camera_key: str, f: int) -> str:
    name = camera_key.rsplit(".", 1)[-1]
    return f"frames/ep{ep:03d}/{name}/{f:05d}.png"


def attach_images(messages: list[dict], paths: list[str]) -> list[dict]:
    """Swap the placeholder PIL images (in prompt order) for frame paths."""
    it = iter(paths)
    out = []
    for m in messages:
        if isinstance(m["content"], list):
            blocks = [{"type": "image", "image": next(it)} if b.get("type") == "image" else b for b in m["content"]]
            out.append({"role": m["role"], "content": blocks})
        else:
            out.append(m)
    left = list(it)
    if left:
        raise RuntimeError(f"{len(left)} images were not placed in the prompt (camera_key mismatch?)")
    return out


def _dump(args) -> tuple[int, int]:
    ep, fps, frames, out, camera_keys = args
    videos = {key: EpisodeVideo(ep, fps, key) for key in camera_keys}
    written = 0
    try:
        for f in sorted(set(frames)):
            for key in camera_keys:
                p = out / frame_path(ep.index, key, f)
                if p.exists():
                    continue
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_suffix(".tmp.png")
                Image.fromarray(videos[key].get(f)).save(tmp, compress_level=3)
                tmp.replace(p)
                written += 1
    finally:
        for video in videos.values():
            video.close()
    return ep.index, written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="LeRobot v3 dataset with subtask labels")
    ap.add_argument("--prompt", default=str(DEFAULT_PROMPT))
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--train-passes", type=int, default=3, help="query timelines per training episode")
    ap.add_argument("--val-passes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--episodes", type=int, nargs="*", help="only these episodes (for a quick test)")
    # Box_280 recordings end ~1-2 s after the arms let go of the closed box (checked on a contact sheet
    # of the last 8 s of random train episodes): only the last ~1 s reliably looks finished.
    ap.add_argument("--done-tail-s", type=float, default=1.0,
                    help="last N seconds of an episode count as the finished scene (no 'in progress' there)")
    ap.add_argument("--done-samples", type=int, default=3,
                    help="'done' samples per pass, on distinct frames of the done tail (v1 used 1: last frame)")
    args = ap.parse_args()

    settings = load_settings(args.prompt)
    ds = load_dataset(args.root, settings.camera_keys)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    allowed = set(settings.instructions)
    for ep in ds.episodes.values():
        bad = set(ep.labels) - allowed
        if bad:
            raise SystemExit(f"episode {ep.index} has labels outside the allowed instructions: {bad}")

    ep_ids = sorted(ds.episodes)
    if args.episodes:
        ep_ids = [e for e in ep_ids if e in set(args.episodes)]
    rng = random.Random(args.seed)
    shuffled = ep_ids[:]
    rng.shuffle(shuffled)
    n_val = max(1, round(len(shuffled) * args.val_frac))
    val_eps, train_eps = sorted(shuffled[:n_val]), sorted(shuffled[n_val:])

    planner = make_planner(settings, client=object())
    splits = {"train": (train_eps, args.train_passes), "val": (val_eps, args.val_passes)}
    need: dict[int, set[int]] = {}
    stats = {}
    for split, (eps, passes) in splits.items():
        samples = []
        for e in eps:
            ep = ds.episodes[e]
            for p in range(passes):
                prng = random.Random(f"{args.seed}-{split}-{e}-{p}")
                frames = query_frames(ep.length, ds.fps, settings.interval_s, settings.latency_s, prng,
                                      args.done_tail_s)
                dones = done_frames(ep.length, ds.fps, args.done_tail_s, args.done_samples, prng)
                samples += episode_samples(planner, settings, ep, ds.fps, frames, dones, f"{split}{p}")
        for s in samples:
            need.setdefault(s["episode"], set()).update(
                int(Path(b["image"]).stem) for m in s["messages"] if isinstance(m["content"], list)
                for b in m["content"] if b.get("type") == "image")
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as fh:
            for s in samples:
                fh.write(json.dumps(s, ensure_ascii=False) + "\n")
        kinds = Counter(s["kind"] for s in samples)
        idx = {t: i for i, t in enumerate(settings.instructions)}
        jumps = sum(1 for s in samples if s["kind"] == "completed" and idx[s["label"]] - idx[s["prev_label"]] > 1)
        backs = sum(1 for s in samples if s["kind"] == "completed" and idx[s["label"]] < idx[s["prev_label"]])
        per_label = Counter(str(idx.get(s["label"], s["label"])) for s in samples)
        stats[split] = {"episodes": len(eps), "samples": len(samples), "kinds": dict(kinds),
                        "multi_step_switches": jumps, "backward_switches": backs,
                        "labels": dict(sorted(per_label.items()))}
        print(f"[{split}] {json.dumps(stats[split], ensure_ascii=False)}")

    manifest = {
        "root": str(Path(args.root).expanduser().resolve()),
        "fps": ds.fps,
        "seed": args.seed,
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "train_passes": args.train_passes,
        "val_passes": args.val_passes,
        "done_tail_s": args.done_tail_s,
        "done_samples": args.done_samples,
        "settings": settings.to_json(),
        "stats": stats,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    jobs = [(ds.episodes[e], ds.fps, sorted(fs), out, settings.camera_keys) for e, fs in sorted(need.items())]
    total = sum(len(j[2]) for j in jobs)
    print(f"decoding {total} frames from {len(jobs)} episodes with {args.workers} workers ...")
    done = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (e, written) in enumerate(pool.map(_dump, jobs), start=1):
            done += written
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} episodes, {done} new frames")
    print(f"done -> {out}")



if __name__ == "__main__":
    main()
