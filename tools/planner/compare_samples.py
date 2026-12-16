"""Side-by-side picture of model replies vs the expected reply on a few random SFT samples.

The base model (no training) is always included; add LoRA adapters to compare against it.
Prompts are rendered exactly as in training (same chat template, enable_thinking=False),
which is token-identical to what vLLM serves (see ``eval_planner.py parity``).

    python tools/planner/compare_samples.py --model ~/models/Qwen3.5-4B --data ~/planner/sft_v1 \
        --out ~/planner/compare/base
    # base vs a trained adapter, 10 samples with every kind represented
    python tools/planner/compare_samples.py --model ~/models/Qwen3.5-4B --data ~/planner/sft_v1 \
        --lora smoke=~/planner/runs/smoke/best --balanced --out ~/planner/compare/smoke

Writes ``compare.png`` (one row per sample) and ``results.json`` into --out.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_planner_lora import encode_prompt, load_model, parse_json, read_jsonl  # noqa: E402

FIELDS = ("previous_command", "instruction")  # checked exactly; "scene" is free text
STEP_PREFIX = "fold the box. step: "


# ── sampling and generation ────────────────────────────────────────────────


def pick(records: list[dict], n: int, seed: int, balanced: bool) -> list[dict]:
    rng = random.Random(seed)
    if not balanced:
        return sorted(rng.sample(records, min(n, len(records))), key=lambda r: r["id"])
    by_kind: dict[str, list[dict]] = {}
    for r in records:
        by_kind.setdefault(r["kind"], []).append(r)
    kinds = sorted(by_kind)
    chosen, i = [], 0
    pools = {k: rng.sample(v, len(v)) for k, v in by_kind.items()}
    while len(chosen) < min(n, len(records)):
        pool = pools[kinds[i % len(kinds)]]
        if pool:
            chosen.append(pool.pop())
        i += 1
    return sorted(chosen, key=lambda r: r["id"])


@torch.no_grad()
def generate(model, processor, rec, data_dir, chat_kwargs, max_new_tokens, device) -> tuple[str, float]:
    enc, _ = encode_prompt(processor, rec, data_dir, chat_kwargs)
    enc = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in enc.items()}
    t = time.time()
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    text = processor.tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return text.strip(), time.time() - t


def parse_lines(text: str) -> dict | None:
    """``key: value`` lines, which the untrained model often writes instead of JSON."""
    got = {}
    for line in text.splitlines():
        key, sep, val = line.partition(":")
        key = key.strip().strip("\"'*` ").lower()
        if sep and key in ("scene", *FIELDS):
            got[key] = val.strip().strip("\"'`,;；")
    return got or None


def score(want: dict, text: str) -> dict:
    """Fields are compared even when the reply is not JSON; the deployed planner would reject those."""
    got = parse_json(text)
    is_json = isinstance(got, dict)
    if not is_json:
        got = parse_lines(text)
    if got is None:
        return {"json": False, **{f: False for f in FIELDS}, "parsed": None}
    return {"json": is_json, **{f: got.get(f) == want[f] for f in FIELDS}, "parsed": got}


def summarize(rows: list[dict], names: list[str]) -> dict:
    return {n: {k: sum(bool(r["replies"][n]["score"][k]) for r in rows) for k in ("json", *FIELDS)}
            for n in names}


# ── drawing ────────────────────────────────────────────────────────────────


def find_font() -> str:
    for p in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"):
        if Path(p).exists():
            return p
    try:
        p = subprocess.run(["fc-match", "-f", "%{file}", ":lang=zh"], capture_output=True, text=True).stdout
        if p and Path(p).exists():
            return p
    except FileNotFoundError:
        pass
    raise SystemExit("no CJK font found (install fonts-noto-cjk)")


def wrap(draw, text: str, font, width: int) -> list[str]:
    lines = []
    for para in str(text).split("\n"):
        cur = ""
        for ch in para:
            if draw.textlength(cur + ch, font=font) > width and cur:
                lines.append(cur)
                cur = ch
            else:
                cur += ch
        lines.append(cur)
    return lines


def short(label) -> str:
    return "—" if label is None else str(label).removeprefix(STEP_PREFIX)


GREEN, RED, GREY, INK, MUTED = (22, 128, 60), (200, 40, 40), (245, 245, 245), (20, 20, 20), (110, 110, 110)


def draw_figure(rows: list[dict], names: list[str], data_dir: Path, path: Path, summary: dict) -> None:
    font_path = find_font()
    f_txt = ImageFont.truetype(font_path, 20)
    f_bold = ImageFont.truetype(font_path, 22, index=0)
    f_head = ImageFont.truetype(font_path, 30)
    cur_w, hist_w = 400, 190
    img_col = cur_w + 20
    text_x = img_col + 20
    col_w = 620
    width = text_x + col_w * (1 + len(names)) + 20

    scratch = ImageDraw.Draw(Image.new("RGB", (10, 10)))

    def block(title: str, lines: list[tuple[str, tuple]], w: int) -> list[tuple[str, tuple, object]]:
        out = [(title, INK, f_bold)]
        for text, color in lines:
            out += [(s, color, f_txt) for s in wrap(scratch, text, f_txt, w - 20)]
        return out

    rendered = []
    for row in rows:
        want = json.loads(row["target"])
        cols = [block("expected", [(f"scene: {want['scene']}", INK),
                                   (f"previous_command: {want['previous_command']}", INK),
                                   (f"instruction: {short(want['instruction'])}", INK)], col_w)]
        for name in names:
            r = row["replies"][name]
            sc = r["score"]
            if sc["parsed"] is None:
                lines = [("unparseable reply:", RED), (r["text"][:600], RED)]
            else:
                got = sc["parsed"]
                lines = [] if sc["json"] else [("not JSON — deployed planner would reject it", RED)]
                lines.append((f"scene: {got.get('scene', '')}", INK))
                for f in FIELDS:
                    v = got.get(f)
                    v = short(v) if f == "instruction" else v
                    lines.append((f"{'✓' if sc[f] else '×'} {f}: {v}", GREEN if sc[f] else RED))
            lines.append((f"{r['seconds']:.1f} s", MUTED))
            cols.append(block(name, lines, col_w))
        line_h = 28
        text_h = max(len(c) for c in cols) * line_h
        n_hist = row["n_images"] - 1
        img_h = 40 + cur_w * 3 // 4 + (hist_w * 3 // 4 + 30 if n_hist else 0)
        rendered.append((row, cols, max(text_h + 70, img_h + 20)))

    acc_line = "   ".join(
        f"{n}: instruction {summary[n]['instruction']}/{len(rows)}, previous_command "
        f"{summary[n]['previous_command']}/{len(rows)}, JSON {summary[n]['json']}/{len(rows)}" for n in names)
    head_h = 110
    height = head_h + sum(h for _, _, h in rendered) + 20
    fig = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(fig)
    d.text((20, 15), f"planner replies vs expected — {len(rows)} samples", font=f_head, fill=INK)
    d.text((20, 62), acc_line, font=f_txt, fill=INK)

    y = head_h
    for k, (row, cols, h) in enumerate(rendered):
        if k % 2 == 0:
            d.rectangle([0, y, width, y + h], fill=GREY)
        paths = row["images"]
        cur = Image.open(data_dir / paths[-1]).convert("RGB").resize((cur_w, cur_w * 3 // 4))
        head = f"{row['id']}  t={row['t']}s  kind={row['kind']}"
        d.text((20, y + 8), head, font=f_bold, fill=INK)
        d.text((40 + d.textlength(head, font=f_bold), y + 9), f"doing now: {short(row['prev_label'])}",
               font=f_txt, fill=MUTED)
        fig.paste(cur, (20, y + 40))
        hy = y + 40 + cur_w * 3 // 4 + 6
        if len(paths) > 1:
            d.text((20, hy), "history (older → newer):", font=f_txt, fill=MUTED)
            for j, p in enumerate(paths[:-1][-2:]):  # at most two thumbnails fit under the current frame
                th = Image.open(data_dir / p).convert("RGB").resize((hist_w, hist_w * 3 // 4))
                fig.paste(th, (20 + j * (hist_w + 20), hy + 28))
        for c, lines in enumerate(cols):
            x, ty = text_x + c * col_w, y + 44
            for text, color, font in lines:
                d.text((x, ty), text, font=font, fill=color)
                ty += 28
        y += h
    fig.save(path)


# ── main ───────────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="base model dir")
    ap.add_argument("--data", required=True, help="output dir of make_planner_sft.py")
    ap.add_argument("--split", default="val", choices=["val", "train"])
    ap.add_argument("--lora", action="append", default=[], metavar="NAME=DIR", help="adapter to compare; repeatable")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--balanced", action="store_true", help="draw evenly over kinds instead of uniformly")
    ap.add_argument("--ids", nargs="*", help="exact sample ids instead of random ones")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--redraw", action="store_true", help="only redraw compare.png from <out>/results.json")
    args = ap.parse_args()

    data_dir = Path(args.data).expanduser()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    chat_kwargs = manifest["settings"]["chat_template_kwargs"]
    if args.redraw:
        saved = json.loads((out / "results.json").read_text(encoding="utf-8"))
        rows = saved["samples"]
        names = list(rows[0]["replies"])
        for row in rows:
            for r in row["replies"].values():
                r["score"] = score(json.loads(row["target"]), r["text"])
        draw_figure(rows, names, data_dir, out / "compare.png", summarize(rows, names))
        print(f"-> {out / 'compare.png'}")
        return
    records = read_jsonl(data_dir / f"{args.split}.jsonl")
    if args.ids:
        want = set(args.ids)
        rows = [r for r in records if r["id"] in want]
    else:
        rows = pick(records, args.n, args.seed, args.balanced)
    print("samples:", ", ".join(f"{r['id']}({r['kind']})" for r in rows), flush=True)

    from transformers import AutoProcessor

    device = torch.device(args.device)
    processor = AutoProcessor.from_pretrained(args.model)
    model = load_model(str(Path(args.model).expanduser())).to(device).eval()
    adapters = []
    for spec in args.lora:
        name, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--lora expects NAME=DIR, got {spec!r}")
        path = str(Path(path).expanduser())
        if not adapters:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, path, adapter_name=name).eval()
        else:
            model.load_adapter(path, adapter_name=name)
        adapters.append(name)
    names = ["base"] + adapters

    for row in rows:
        row["images"] = [b["image"] for m in row["messages"] if isinstance(m["content"], list)
                         for b in m["content"] if b.get("type") == "image"]
        row["n_images"] = len(row["images"])
        want = json.loads(row["target"])
        row["replies"] = {}
        for name in names:
            if name == "base" and adapters:
                with model.disable_adapter():
                    text, sec = generate(model, processor, row, data_dir, chat_kwargs, args.max_new_tokens, device)
            else:
                if adapters:
                    model.set_adapter(name)
                text, sec = generate(model, processor, row, data_dir, chat_kwargs, args.max_new_tokens, device)
            row["replies"][name] = {"text": text, "seconds": sec, "score": score(want, text)}
            sc = row["replies"][name]["score"]
            print(f"{row['id']} [{name}] {sec:.1f}s json={sc['json']} "
                  + " ".join(f"{f}={'ok' if sc[f] else 'X'}" for f in FIELDS) + f" | {text[:160]!r}", flush=True)

    summary = summarize(rows, names)
    for n in names:
        print(f"[{n}] " + ", ".join(f"{k} {v}/{len(rows)}" for k, v in summary[n].items()))
    slim = [{k: v for k, v in r.items() if k != "messages"} for r in rows]
    (out / "results.json").write_text(json.dumps({"args": vars(args), "summary": summary, "samples": slim},
                                                 ensure_ascii=False, indent=2), encoding="utf-8")
    draw_figure(rows, names, data_dir, out / "compare.png", summary)
    print(f"-> {out / 'compare.png'}")


if __name__ == "__main__":
    main()
