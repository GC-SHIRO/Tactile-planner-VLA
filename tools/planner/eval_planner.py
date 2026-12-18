"""Offline closed-loop evaluation of a served planner on held-out episodes.

Replays each validation episode on its recorded time axis and runs the deployment planner
(``VlmPlanner`` over the OpenAI API) the way autosteer does: query, apply the reply, wait
interval + the measured latency, query again. The history holds the planner's own past
replies, not labels. The recording does not wait for the planner, so switch delays are
conservative.

    python tools/planner/eval_planner.py --root ~/dataset/Box_280 --split ~/planner/sft_v1/manifest.json \
        --api-base http://localhost:8000/v1 --out ~/planner/eval/v1

Prompt parity check (local chat-template token count vs. vLLM's prompt_tokens on SFT samples):

    python tools/planner/eval_planner.py parity --data ~/planner/sft_v1 --model ~/models/Qwen3.5-4B \
        --api-base http://localhost:8000/v1
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from planner_common import DEFAULT_PROMPT, DONE, EpisodeVideo, PlannerSession, load_dataset, load_settings, \
    make_planner  # noqa: E402

COLORS = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7", "#9c755f"]


def run_episode(planner, settings, ep, fps, max_queries: int | None = None, ignore_done: bool = False) -> list[dict]:
    videos = {key: EpisodeVideo(ep, fps, key) for key in settings.camera_keys}
    gen = planner.client.generate_json
    session = PlannerSession(planner, settings)
    t, recs = 0.0, []
    try:
        while True:
            f = round(t * fps)
            if f > ep.length - 1 or (max_queries and len(recs) >= max_queries):
                break
            obs = {key: video.get(f) for key, video in videos.items()}
            rec = {"t": round(t, 3), "frame": f, "label": ep.labels[f], "task_before": session.task}
            step = session.query(obs)
            rec.update(latency_s=round(step.latency_s, 3), raw=step.reply, error=step.error)
            if step.kind == "done":
                if not ignore_done:
                    rec.update(active=DONE, done=True)
                    recs.append(rec)
                    break
                # Diagnostic mode: a "done" the engine would stop on is counted and treated as a hold.
                rec.update(active=session.task, switched=False, done_ignored=True)
                recs.append(rec)
                t += step.latency_s + settings.interval_s
                continue
            # On an error the engine would stop autosteer; here the instruction is kept and the run goes on.
            session.apply(step, obs)
            rec.update(active=session.task, switched=session.task != rec["task_before"])
            recs.append(rec)
            t += step.latency_s + settings.interval_s
    finally:
        planner.client.generate_json = gen
        for video in videos.values():
            video.close()
    return recs


def episode_metrics(recs: list[dict], ep, fps, instructions: list[str]) -> dict:
    idx = {s: i for i, s in enumerate(instructions)}
    regular = [r for r in recs if not r.get("done")]
    correct = sum(r["active"] == r["label"] for r in regular)
    # true boundaries
    bounds = [(f, ep.labels[f]) for f in range(1, ep.length) if ep.labels[f] != ep.labels[f - 1]]
    delays, missed = [], []
    for k, (bf, new) in enumerate(bounds):
        end_f = bounds[k + 1][0] if k + 1 < len(bounds) else ep.length
        hit = next((r for r in regular if bf <= r["frame"] < end_f and r["active"] == new), None)
        if hit is None:
            missed.append(idx[new])
        else:
            delays.append(hit["t"] + hit["latency_s"] - bf / fps)
    early, back, wrong = 0, 0, 0
    for r in regular:
        if r.get("switched") and r["active"] != r["label"] and r["active"] in idx:
            if idx[r["active"]] > idx[r["label"]]:
                early += 1
            elif idx[r["active"]] < idx[r["label"]]:
                back += 1
            else:
                wrong += 1
    done = next((r for r in recs if r.get("done")), None)
    last_start = max((f for f, _ in bounds), default=0)
    return {
        "episode": ep.index,
        "queries": len(recs),
        "accuracy": correct / max(len(regular), 1),
        "boundaries": len(bounds),
        "switch_delays_s": [round(d, 2) for d in delays],
        "missed_switches_to": missed,
        "early_switches": early,
        "backward_switches": back,
        "errors": sum(1 for r in recs if r["error"]),
        "ignored_dones": sum(1 for r in recs if r.get("done_ignored")),
        "done_t": done["t"] if done else None,
        "done_minus_end_s": round(done["t"] - (ep.length - 1) / fps, 2) if done else None,
        "done_before_last_step": bool(done and done["frame"] < last_start),
        "latencies": [r["latency_s"] for r in recs],
    }


def timeline_png(path: Path, recs, ep, fps, instructions, goal):
    idx = {s: i for i, s in enumerate(instructions)}
    w, row, pad = 1200, 28, 4
    img = Image.new("RGB", (w, 3 * row + 4 * pad + 14), "white")
    d = ImageDraw.Draw(img)
    x = lambda f: int(f / max(ep.length - 1, 1) * (w - 1))  # noqa: E731
    for f in range(ep.length):
        d.line([(x(f), pad), (x(f), pad + row)], fill=COLORS[idx.get(ep.labels[f], 8) % len(COLORS)])
    for k, r in enumerate(recs):
        f1 = recs[k + 1]["frame"] if k + 1 < len(recs) else ep.length
        color = "black" if r["active"] == DONE else COLORS[idx.get(r["active"], 8) % len(COLORS)]
        if r["active"] == goal:
            color = "#dddddd"
        d.rectangle([x(r["frame"]), 2 * pad + row, max(x(f1) - 1, x(r["frame"])), 2 * pad + 2 * row], fill=color)
        if r["error"]:
            d.line([(x(r["frame"]), 3 * pad + 2 * row), (x(r["frame"]), 3 * pad + 3 * row)], fill="red", width=2)
        elif r.get("switched"):
            d.line([(x(r["frame"]), 3 * pad + 2 * row), (x(r["frame"]), 3 * pad + 3 * row)], fill="black")
    d.text((4, 3 * pad + 3 * row), f"ep {ep.index}  top: label  middle: planner  bottom: switches (red = error)",
           fill="black")
    img.save(path)



def evaluate(args) -> None:
    settings = load_settings(args.prompt)
    manifest = json.loads(Path(args.split).expanduser().read_text(encoding="utf-8"))
    ds = load_dataset(args.root, settings.camera_keys)
    eps = args.episodes or manifest["val_episodes"]
    if args.limit:
        eps = eps[: args.limit]
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    planner = make_planner(settings, api_base=args.api_base, model_id=args.model_id,
                           log_path=str(out / "planner_exchanges.jsonl"))
    per_ep, conf = [], Counter()
    with open(out / "queries.jsonl", "w", encoding="utf-8") as fq:
        for n, e in enumerate(eps, start=1):
            ep = ds.episodes[e]
            recs = run_episode(planner, settings, ep, ds.fps, args.max_queries, args.ignore_done)
            for r in recs:
                fq.write(json.dumps({"episode": e, **r}, ensure_ascii=False) + "\n")
                if not r.get("done"):
                    conf[(r["label"], r["active"])] += 1
            m = episode_metrics(recs, ep, ds.fps, settings.instructions)
            per_ep.append(m)
            timeline_png(out / f"timeline_ep{e:03d}.png", recs, ep, ds.fps, settings.instructions, settings.goal)
            print(f"[{n}/{len(eps)}] ep {e}: acc {m['accuracy']:.3f}, delays {m['switch_delays_s']}, "
                  f"missed {m['missed_switches_to']}, early {m['early_switches']}, back {m['backward_switches']}, "
                  f"errors {m['errors']}, done-end {m['done_minus_end_s']}", flush=True)
    lat = sorted(x for m in per_ep for x in m["latencies"])
    delays = [x for m in per_ep for x in m["switch_delays_s"]]
    n_q = sum(m["queries"] for m in per_ep)
    names = settings.instructions + [settings.goal]
    summary = {
        "episodes": len(per_ep),
        "queries": n_q,
        "accuracy": sum(m["accuracy"] * m["queries"] for m in per_ep) / max(n_q, 1),
        "switch_delay_s": {"mean": statistics.mean(delays) if delays else None,
                           "median": statistics.median(delays) if delays else None,
                           "max": max(delays) if delays else None, "n": len(delays)},
        "missed_switches": sum(len(m["missed_switches_to"]) for m in per_ep),
        "early_switches": sum(m["early_switches"] for m in per_ep),
        "backward_switches": sum(m["backward_switches"] for m in per_ep),
        "errors": sum(m["errors"] for m in per_ep),
        "ignored_dones": sum(m["ignored_dones"] for m in per_ep),
        "no_done": sum(m["done_t"] is None for m in per_ep),
        "done_before_last_step": sum(m["done_before_last_step"] for m in per_ep),
        "done_minus_end_s": [m["done_minus_end_s"] for m in per_ep],
        "latency_s": {"p50": lat[len(lat) // 2] if lat else None,
                      "p95": lat[int(len(lat) * 0.95)] if lat else None},
        "confusion": {f"{names.index(a) if a in names else a} -> {names.index(b) if b in names else b}": c
                      for (a, b), c in sorted(conf.items(), key=lambda kv: -kv[1])},
        "note": "confusion keys are label -> active instruction; index len(instructions) is the goal "
                "(no subtask issued yet)",
    }
    (out / "per_episode.json").write_text(json.dumps(per_ep, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "confusion"}, ensure_ascii=False, indent=2))
    print(f"-> {out}")


def parity(args) -> None:
    """Render SFT prompts locally and through vLLM; token counts must match exactly."""
    from openai import OpenAI
    from transformers import AutoProcessor

    from lerobot.annotations.steerable_pipeline.vlm_client import _to_openai_messages
    from train_planner_lora import encode_prompt, read_jsonl

    data_dir = Path(args.data).expanduser()
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    chat_kwargs = manifest["settings"]["chat_template_kwargs"]
    recs = read_jsonl(data_dir / "val.jsonl")
    step = max(1, len(recs) // args.n)
    recs = recs[::step][: args.n]
    processor = AutoProcessor.from_pretrained(args.model)
    client = OpenAI(base_url=args.api_base, api_key="EMPTY")
    bad = 0
    for rec in recs:
        enc, _ = encode_prompt(processor, rec, data_dir, chat_kwargs)
        local = enc["input_ids"].shape[1]
        msgs = []
        for m in rec["messages"]:
            c = m["content"]
            if isinstance(c, list):
                c = [{"type": "image", "image": Image.open(data_dir / b["image"]).convert("RGB")}
                     if b.get("type") == "image" else b for b in c]
            msgs.append({"role": m["role"], "content": c})
        api_msgs, _ = _to_openai_messages(msgs)
        resp = client.chat.completions.create(model=args.model_id, messages=api_msgs, max_tokens=200,
                                              temperature=0, extra_body={"chat_template_kwargs": chat_kwargs})
        remote = resp.usage.prompt_tokens
        ok = local == remote
        bad += not ok
        print(f"{rec['id']}: local {local}  vllm {remote}  {'OK' if ok else 'MISMATCH'}")
        print(f"   want {rec['target']}\n   got  {resp.choices[0].message.content}")
    print("parity OK" if bad == 0 else f"{bad}/{len(recs)} MISMATCH")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "parity":
        ap = argparse.ArgumentParser(prog="eval_planner.py parity")
        ap.add_argument("--data", required=True)
        ap.add_argument("--model", required=True, help="local model dir (for its processor)")
        ap.add_argument("--api-base", default="http://localhost:8000/v1")
        ap.add_argument("--model-id", default="planner")
        ap.add_argument("--n", type=int, default=5)
        parity(ap.parse_args(sys.argv[2:]))
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", required=True, help="manifest.json from make_planner_sft.py")
    ap.add_argument("--prompt", default=str(DEFAULT_PROMPT))
    ap.add_argument("--api-base", default="http://localhost:8000/v1")
    ap.add_argument("--model-id", default="planner")
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, nargs="*")
    ap.add_argument("--limit", type=int, help="only the first N episodes")
    ap.add_argument("--max-queries", type=int, help="stop each episode after N queries")
    ap.add_argument("--ignore-done", action="store_true",
                    help="diagnostic: keep going after a \"done\" reply (counted as ignored_dones)")
    evaluate(ap.parse_args())


if __name__ == "__main__":
    main()
