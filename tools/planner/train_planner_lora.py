"""LoRA SFT of the planner VLM (Qwen3.5) on data from make_planner_sft.py, and LoRA merging.

    # train
    python tools/planner/train_planner_lora.py --model ~/models/Qwen3.5-4B --data ~/planner/sft_v1 --out ~/planner/runs/v1
    # merge the best adapter into a full model for vLLM
    python tools/planner/train_planner_lora.py merge --model ~/models/Qwen3.5-4B \
        --lora ~/planner/runs/v1/best --out ~/planner/runs/v1/merged

The prompt is rendered with the model's own chat template (add_generation_prompt=True,
enable_thinking=False) exactly as vLLM renders it; the target JSON and <|im_end|> are appended
as token ids, and only they carry loss.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

IGNORE = -100
END = "<|im_end|>"


# ── data ───────────────────────────────────────────────────────────────────


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def hf_messages(messages: list[dict], data_dir: Path) -> tuple[list[dict], list[Image.Image]]:
    """Messages for the processor's chat template, plus the images in prompt order."""
    out, images = [], []
    for m in messages:
        content = m["content"]
        if isinstance(content, list):
            blocks = []
            for b in content:
                if b.get("type") == "image":
                    images.append(Image.open(data_dir / b["image"]).convert("RGB"))
                    blocks.append({"type": "image"})
                else:
                    blocks.append(b)
            content = blocks
        out.append({"role": m["role"], "content": content})
    return out, images


def encode_prompt(processor, record: dict, data_dir: Path, chat_kwargs: dict):
    messages, images = hf_messages(record["messages"], data_dir)
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **chat_kwargs)
    return processor(text=[prompt], images=images or None, return_tensors="pt"), prompt


class SftDataset(Dataset):
    def __init__(self, records, data_dir, processor, chat_kwargs, max_len):
        self.records, self.data_dir, self.processor = records, data_dir, processor
        self.chat_kwargs, self.max_len = chat_kwargs, max_len

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        rec = self.records[i]
        enc, _ = encode_prompt(self.processor, rec, self.data_dir, self.chat_kwargs)
        tgt = self.processor.tokenizer(rec["target"] + END, add_special_tokens=False,
                                       return_tensors="pt").input_ids[0]
        n_prompt = enc["input_ids"].shape[1]
        if n_prompt + len(tgt) > self.max_len:
            raise ValueError(f"{rec['id']}: {n_prompt + len(tgt)} tokens > --max-len {self.max_len}")
        batch = {}
        for k, v in enc.items():
            if torch.is_tensor(v) and v.dim() == 2 and v.shape == enc["input_ids"].shape:
                fill = tgt if k == "input_ids" else (torch.ones_like(tgt) if k == "attention_mask"
                                                     else torch.zeros_like(tgt))
                batch[k] = torch.cat([v[0], fill.to(v.dtype)])[None]
            else:
                batch[k] = v
        batch["labels"] = torch.cat([torch.full((n_prompt,), IGNORE), tgt])[None]
        return batch


def first(batch_list):
    return batch_list[0]


# ── model ──────────────────────────────────────────────────────────────────


def load_model(path: str):
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa")
    return model


def lora_targets(model) -> list[str]:
    """Every Linear layer of the language model (attention, linear attention, MLP); not vision, not lm_head."""
    names = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and "language_model" in name and "visual" not in name:
            names.append(name)
    if not names:
        raise RuntimeError("no Linear layers found under language_model")
    return names


def parse_json(text: str):
    from lerobot.annotations.steerable_pipeline.vlm_client import _strip_to_json

    try:
        return _strip_to_json(text)
    except Exception:
        return None


@torch.no_grad()
def evaluate(model, processor, val, loss_idx, gen_idx, data_dir, chat_kwargs, max_len, device):
    model.eval()
    ds = SftDataset(val, data_dir, processor, chat_kwargs, max_len)
    total, n_tok = 0.0, 0
    for i in loss_idx:
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in ds[i].items()}
        out = model(**b)
        n = int((b["labels"][:, 1:] != IGNORE).sum())
        total += float(out.loss) * n
        n_tok += n
    hits = defaultdict(lambda: [0, 0, 0])  # kind -> [n, instruction ok, previous_command ok]
    bad_json = 0
    examples = []
    for i in gen_idx:
        rec = val[i]
        enc, _ = encode_prompt(processor, rec, data_dir, chat_kwargs)
        enc = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in enc.items()}
        gen = model.generate(**enc, max_new_tokens=200, do_sample=False, use_cache=True)
        text = processor.tokenizer.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        want = json.loads(rec["target"])
        got = parse_json(text)
        h = hits[rec["kind"]]
        h[0] += 1
        if not isinstance(got, dict):
            bad_json += 1
        else:
            h[1] += got.get("instruction") == want["instruction"]
            h[2] += got.get("previous_command") == want["previous_command"]
        if len(examples) < 3:
            examples.append({"id": rec["id"], "want": rec["target"], "got": text})
    model.train()
    n = sum(h[0] for h in hits.values())
    return {
        "val_loss": total / max(n_tok, 1),
        "instruction_acc": sum(h[1] for h in hits.values()) / max(n, 1),
        "previous_command_acc": sum(h[2] for h in hits.values()) / max(n, 1),
        "bad_json": bad_json,
        "by_kind": {k: {"n": h[0], "instruction_acc": h[1] / h[0], "previous_command_acc": h[2] / h[0]}
                    for k, h in hits.items()},
        "examples": examples,
    }


def pick_eval_indices(val, n_loss, n_gen, seed):
    rng = random.Random(seed)
    idx = list(range(len(val)))
    loss_idx = sorted(rng.sample(idx, min(n_loss, len(idx))))
    rare = [i for i in idx if val[i]["kind"] != "in progress"]
    common = [i for i in idx if val[i]["kind"] == "in progress"]
    k_rare = min(len(rare), n_gen // 2)
    gen_idx = rng.sample(rare, k_rare) + rng.sample(common, min(len(common), n_gen - k_rare))
    return loss_idx, sorted(gen_idx)


class TbLogger:
    """TensorBoard scalars under ``<out>/tb``; a no-op if tensorboard is not installed or --no-tb."""

    def __init__(self, logdir: Path, enabled: bool):
        self.w = None
        if not enabled:
            return
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            print("tensorboard not installed (pip install tensorboard); TensorBoard logging is off", flush=True)
            return
        self.w = SummaryWriter(str(logdir))
        print(f"TensorBoard: tensorboard --logdir {logdir.parent} --bind_all", flush=True)

    def scalars(self, prefix: str, values: dict, step: int) -> None:
        if self.w is None:
            return
        for k, v in values.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                self.w.add_scalar(f"{prefix}/{k}", v, step)

    def eval(self, ev: dict, step: int) -> None:
        if self.w is None:
            return
        self.scalars("eval", {k: v for k, v in ev.items() if k != "step"}, step)
        for kind, m in ev["by_kind"].items():
            self.scalars(f"eval_{kind.replace(' ', '_')}", m, step)
        text = "\n\n".join(f"**{e['id']}**  \nwant: `{e['want']}`  \ngot: `{e['got']}`" for e in ev["examples"])
        self.w.add_text("eval/examples", text, step)
        self.w.flush()

    def text(self, tag: str, value: str) -> None:
        if self.w is not None:
            self.w.add_text(tag, value, 0)

    def close(self) -> None:
        if self.w is not None:
            self.w.close()


def train(args) -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, get_cosine_schedule_with_warmup

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    data_dir = Path(args.data).expanduser()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    chat_kwargs = manifest["settings"]["chat_template_kwargs"]
    train_recs = read_jsonl(data_dir / "train.jsonl")
    val_recs = read_jsonl(data_dir / "val.jsonl")

    processor = AutoProcessor.from_pretrained(args.model)
    device = torch.device("cuda")
    model = load_model(args.model).to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    targets = lora_targets(model)
    leaf = sorted({n.rsplit(".", 1)[-1] for n in targets})
    print(f"LoRA on {len(targets)} Linear layers; leaf names: {leaf}")
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                             target_modules=targets, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False

    # Oversample the rare decisions (switch / first / done) so "in progress" does not dominate.
    order = []
    for i, r in enumerate(train_recs):
        order += [i] * (args.oversample if r["kind"] != "in progress" else 1)
    steps_per_epoch = math.ceil(len(order) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs if args.max_steps < 0 else args.max_steps
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(total_steps * args.warmup), total_steps)
    loss_idx, gen_idx = pick_eval_indices(val_recs, args.eval_samples, args.gen_samples, args.seed)
    ds = SftDataset(train_recs, data_dir, processor, chat_kwargs, args.max_len)

    run_cfg = {**vars(args), "train_samples": len(train_recs), "oversampled": len(order),
               "total_steps": total_steps, "lora_leaf_names": leaf}
    (out / "run_config.json").write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")
    print(f"{len(train_recs)} train samples ({len(order)} after oversampling), {len(val_recs)} val; "
          f"{total_steps} optimizer steps of {args.grad_accum} samples")

    metrics_f = open(out / "metrics.jsonl", "a", encoding="utf-8")
    tb = TbLogger(out / "tb", args.tb)
    tb.text("run_config", "```\n" + json.dumps(run_cfg, indent=2) + "\n```")
    grad_norm = 0.0
    best_key, saved = None, []
    step, micro, t0 = 0, 0, time.time()
    t_win = t0
    run_loss, run_tok, run_n = 0.0, 0, 0
    model.train()
    epoch = 0
    while step < total_steps:
        rng = random.Random(args.seed + epoch)
        idx = order[:]
        rng.shuffle(idx)
        loader = DataLoader(torch.utils.data.Subset(ds, idx), batch_size=1, shuffle=False,
                            num_workers=args.workers, collate_fn=first, persistent_workers=False,
                            prefetch_factor=4 if args.workers else None)
        for batch in loader:
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            out_ = model(**batch)
            (out_.loss / args.grad_accum).backward()
            run_loss += float(out_.loss)
            run_n += 1
            run_tok += int(batch["input_ids"].shape[1])
            micro += 1
            if micro % args.grad_accum:
                continue
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0 or step == 1:
                now = time.time()
                el = now - t0
                rec = {"step": step, "epoch": epoch, "loss": run_loss / run_n, "lr": sched.get_last_lr()[0],
                       "tok_per_s": run_tok / max(now - t_win, 1e-6), "elapsed_min": el / 60,
                       "eta_min": el / step * (total_steps - step) / 60,
                       "grad_norm": grad_norm, "mem_gb": torch.cuda.max_memory_allocated() / 2**30}
                print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}),
                      flush=True)
                metrics_f.write(json.dumps(rec) + "\n")
                metrics_f.flush()
                tb.scalars("train", {k: v for k, v in rec.items() if k not in ("step", "elapsed_min")}, step)
                run_loss, run_n, run_tok, t_win = 0.0, 0, 0, time.time()
            if step % args.eval_every == 0 or step == total_steps:
                ev = evaluate(model, processor, val_recs, loss_idx, gen_idx, data_dir, chat_kwargs,
                              args.max_len, device)
                ev["step"] = step
                print("EVAL " + json.dumps(ev, ensure_ascii=False), flush=True)
                metrics_f.write(json.dumps({"eval": ev}, ensure_ascii=False) + "\n")
                metrics_f.flush()
                tb.eval(ev, step)
                ckpt = out / f"step-{step:06d}"
                model.save_pretrained(ckpt)
                saved.append(ckpt)
                key = (ev["instruction_acc"], ev["previous_command_acc"], -ev["val_loss"])
                if best_key is None or key > best_key:
                    best_key = key
                    if (out / "best").exists():
                        shutil.rmtree(out / "best")
                    shutil.copytree(ckpt, out / "best")
                    (out / "best" / "eval.json").write_text(json.dumps(ev, ensure_ascii=False, indent=2),
                                                            encoding="utf-8")
                    print(f"new best at step {step}", flush=True)
                while len(saved) > args.keep:
                    shutil.rmtree(saved.pop(0), ignore_errors=True)
            if step >= total_steps:
                break
        epoch += 1
    metrics_f.close()
    tb.close()
    print(f"finished; best adapter: {out / 'best'}")


def merge(args) -> None:
    """Merge a LoRA adapter into the base checkpoint at the safetensors level.

    Not done via transformers' merge_and_unload + save_pretrained: for Qwen3.5 that path
    writes the vision tower as `model.language_model.visual.*` (vLLM expects `model.visual.*`),
    drops the `mtp.*` weights and casts the fp32 `A_log` / linear-attention norms to bf16.
    Here every base shard is copied tensor by tensor with its original name and dtype; only the
    LoRA target weights change: W += (alpha / r) * B @ A, computed in fp32.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    base_dir = Path(args.model).expanduser()
    lora_dir = Path(args.lora).expanduser()
    out = Path(args.out).expanduser()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; remove it or choose another --out")
    out.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((lora_dir / "adapter_config.json").read_text())
    if cfg.get("use_dora") or cfg.get("use_rslora") or cfg.get("fan_in_fan_out") \
            or cfg.get("rank_pattern") or cfg.get("alpha_pattern") or cfg.get("modules_to_save"):
        raise SystemExit("adapter uses options this merger does not handle (dora/rslora/patterns/modules_to_save)")
    scale = cfg["lora_alpha"] / cfg["r"]

    # adapter key "base_model.model.<module>.lora_A.weight" -> base key "<module>.weight"
    lora: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    with safe_open(str(lora_dir / "adapter_model.safetensors"), "pt") as f:
        for k in f.keys():
            prefix = "base_model.model."
            if not k.startswith(prefix) or not k.endswith((".lora_A.weight", ".lora_B.weight")):
                raise SystemExit(f"unexpected adapter key: {k}")
            mod, ab = k[len(prefix):].rsplit(".lora_", 1)
            lora[mod + ".weight"][ab[0]] = f.get_tensor(k)

    pending = set(lora)
    shards = sorted(base_dir.glob("*.safetensors"))
    for shard in shards:
        tensors = {}
        with safe_open(str(shard), "pt") as f:
            metadata = f.metadata()
            for k in f.keys():
                t = f.get_tensor(k)
                if k in lora:
                    a, b = lora[k]["A"].float(), lora[k]["B"].float()
                    delta = (b @ a) * scale
                    if delta.shape != t.shape:
                        raise SystemExit(f"{k}: delta {tuple(delta.shape)} vs base {tuple(t.shape)}")
                    t = (t.float() + delta).to(t.dtype)
                    pending.discard(k)
                tensors[k] = t.contiguous()
        save_file(tensors, str(out / shard.name), metadata=metadata or {"format": "pt"})
        print(f"  {shard.name}: {len(tensors)} tensors", flush=True)
    if pending:
        raise SystemExit(f"{len(pending)} adapter weights have no matching base weight, e.g. {sorted(pending)[:3]}")

    # Everything else (config, index, tokenizer, chat template, processor) is copied verbatim.
    for f in base_dir.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "README.md":
            shutil.copy2(f, out / f.name)
    print(f"merged {len(lora)} LoRA weights (scale {scale}) -> {out}")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        ap = argparse.ArgumentParser(prog="train_planner_lora.py merge")
        ap.add_argument("--model", required=True)
        ap.add_argument("--lora", required=True)
        ap.add_argument("--out", required=True)
        merge(ap.parse_args(sys.argv[2:]))
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=-1, help="override epochs (e.g. a smoke test)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--oversample", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-samples", type=int, default=300, help="val samples for the loss")
    ap.add_argument("--gen-samples", type=int, default=120, help="val samples decoded greedily")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--keep", type=int, default=2, help="step checkpoints kept besides best/")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-tb", dest="tb", action="store_false", help="disable TensorBoard logging (<out>/tb)")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
