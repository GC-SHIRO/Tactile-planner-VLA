#!/usr/bin/env python3
"""Planner phase annotation tools.

This module keeps phase labels outside the read-only LeRobot dataset.  It supports
initial dataset inspection, Astra JSON import, validation, input contact sheets,
and export of approved labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pyarrow.parquet as pq
import yaml

INFO_PATH = "meta/info.json"
TASKS_PATH = "meta/tasks.parquet"
EPISODES_GLOB = "meta/episodes/**/*.parquet"
VIDEO_TEMPLATE = "videos/{key}/chunk-{chunk:03d}/file-{file:03d}.mp4"
SCHEMA = "planner_phase/v1"


@dataclass(frozen=True)
class Phase:
    id: int
    key: str
    name: str
    gripper: str
    thought: str
    previous_command: str
    instruction: str


@dataclass(frozen=True)
class Episode:
    index: int
    length: int
    tasks: tuple[str, ...]
    data_file: Path
    top_chunk: int
    top_file: int
    top_from: float
    gelsight_chunk: int
    gelsight_file: int
    gelsight_from: float


class PhaseConfig:
    def __init__(self, path: Path):
        self.path = path.resolve()
        self.raw = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        if self.raw.get("schema") != SCHEMA:
            raise ValueError(f"{path}: schema 必须是 {SCHEMA}")
        self.goal = str(self.raw.get("goal", "")).strip()
        self.step_done_criteria = str(self.raw.get("step_done_criteria", "")).strip()
        self.task_done_criteria = str(self.raw.get("task_done_criteria", "")).strip()
        if not self.goal or not self.step_done_criteria or not self.task_done_criteria:
            raise ValueError(f"{path}: goal 和两条完成标准都不能为空")
        g = self.raw.get("gripper") or {}
        self.state_index = int(g.get("state_index", 6))
        self.closed_when = str(g.get("closed_when", "below"))
        if self.closed_when not in {"above", "below"}:
            raise ValueError("gripper.closed_when 必须是 above 或 below")
        self.threshold = float(g.get("threshold", 0.5))
        self.hysteresis = float(g.get("hysteresis", 0.05))
        self.min_duration_s = float(g.get("min_duration_s", 0.3))
        self.phases: list[Phase] = []
        seen_ids: set[int] = set()
        seen_keys: set[str] = set()
        thoughts: set[str] = set()
        for item in self.raw.get("phases") or []:
            phase = Phase(
                int(item["id"]), str(item["key"]), str(item.get("name", "")),
                str(item["gripper"]), str(item["thought"]),
                str(item["previous_command"]), str(item["instruction"]),
            )
            if phase.id in seen_ids or phase.key in seen_keys:
                raise ValueError(f"重复的 phase id/key: {phase.id}/{phase.key}")
            if phase.thought in thoughts:
                raise ValueError("四个 phase 的 thought 必须互不相同")
            if phase.gripper not in {"open", "closed"}:
                raise ValueError(f"{phase.key}: gripper 必须是 open 或 closed")
            if phase.previous_command not in {"none", "in progress", "completed", "failed"}:
                raise ValueError(f"{phase.key}: previous_command 无效")
            seen_ids.add(phase.id); seen_keys.add(phase.key); thoughts.add(phase.thought)
            self.phases.append(phase)
        if not self.phases:
            raise ValueError(f"{path}: phases 为空")
        self.by_key = {p.key: p for p in self.phases}

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.path.read_bytes()).hexdigest()

    def copy_to(self, labels_dir: Path) -> None:
        labels_dir.mkdir(parents=True, exist_ok=True)
        dst = labels_dir / "phases.yaml"
        if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest() != self.sha256:
            raise ValueError(f"{dst} 已存在且与当前 phases.yaml 不同")
        if not dst.exists():
            shutil.copy2(self.path, dst)


class PhaseDataset:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.info = json.loads((self.root / INFO_PATH).read_text(encoding="utf-8"))
        self.fps = float(self.info["fps"])
        self.features = self.info.get("features", {})
        self.episodes: dict[int, Episode] = {}
        for ep_file in sorted(self.root.glob(EPISODES_GLOB)):
            table = pq.read_table(ep_file)
            rows = table.to_pylist()
            for r in rows:
                i = int(r["episode_index"])
                self.episodes[i] = Episode(
                    index=i, length=int(r["length"]),
                    tasks=tuple(r.get("tasks") or []), data_file=ep_file,
                    top_chunk=int(r["videos/observation.images.top/chunk_index"]),
                    top_file=int(r["videos/observation.images.top/file_index"]),
                    top_from=float(r["videos/observation.images.top/from_timestamp"]),
                    gelsight_chunk=int(r["videos/observation.images.gelsight/chunk_index"]),
                    gelsight_file=int(r["videos/observation.images.gelsight/file_index"]),
                    gelsight_from=float(r["videos/observation.images.gelsight/from_timestamp"]),
                )
        if not self.episodes:
            raise ValueError(f"没有找到 episodes parquet: {self.root / 'meta/episodes'}")
        self.tasks = self._read_tasks()
        self._states: dict[int, np.ndarray] | None = None

    def _read_tasks(self) -> list[str]:
        table = pq.read_table(self.root / TASKS_PATH, columns=["task_index", "task"])
        rows = table.to_pylist()
        rows.sort(key=lambda x: int(x["task_index"]))
        expected = list(range(len(rows)))
        actual = [int(x["task_index"]) for x in rows]
        if actual != expected:
            raise ValueError(f"tasks.parquet 的 task_index 不是 0..N-1: {actual}")
        return [str(x["task"]) for x in rows]

    def task_for_episode(self, ep: Episode) -> str:
        if not ep.tasks:
            return self.tasks[0] if len(self.tasks) == 1 else ""
        if len(set(ep.tasks)) != 1:
            raise ValueError(f"episode {ep.index} 包含多个 task: {ep.tasks}")
        return ep.tasks[0]

    def states(self) -> dict[int, np.ndarray]:
        if self._states is not None:
            return self._states
        out: dict[int, list[tuple[int, list[float]]]] = {i: [] for i in self.episodes}
        data_files = sorted((self.root / "data").glob("**/*.parquet"))
        if not data_files:
            raise ValueError(f"没有找到数据 parquet: {self.root / 'data'}")
        for path in data_files:
            table = pq.read_table(path, columns=["episode_index", "frame_index", "observation.state"])
            for row in table.to_pylist():
                out[int(row["episode_index"])].append((int(row["frame_index"]), list(row["observation.state"])))
        self._states = {}
        for i, rows in out.items():
            rows.sort(key=lambda x: x[0])
            arr = np.asarray([v for _, v in rows], dtype=np.float32)
            if arr.shape != (self.episodes[i].length, int(self.features["observation.state"]["shape"][0])):
                raise ValueError(f"episode {i}: state shape {arr.shape} 与 length 不一致")
            self._states[i] = arr
        return self._states

    def gripper_values(self, ep_index: int, cfg: PhaseConfig) -> np.ndarray:
        arr = self.states()[ep_index]
        if cfg.state_index >= arr.shape[1]:
            raise ValueError(f"state_index={cfg.state_index} 超过状态维度 {arr.shape[1]}")
        return arr[:, cfg.state_index]

    def gripper_intervals(self, ep_index: int, cfg: PhaseConfig) -> list[dict[str, Any]]:
        x = self.gripper_values(ep_index, cfg)
        closed: list[bool] = []
        if cfg.closed_when == "below":
            is_closed = bool(x[0] < cfg.threshold)
            for value in x:
                if is_closed and value > cfg.threshold + cfg.hysteresis:
                    is_closed = False
                elif not is_closed and value < cfg.threshold - cfg.hysteresis:
                    is_closed = True
                closed.append(is_closed)
        else:
            is_closed = bool(x[0] > cfg.threshold)
            for value in x:
                if is_closed and value < cfg.threshold - cfg.hysteresis:
                    is_closed = False
                elif not is_closed and value > cfg.threshold + cfg.hysteresis:
                    is_closed = True
                closed.append(is_closed)
        starts = [0] + [i for i in range(1, len(closed)) if closed[i] != closed[i - 1]]
        ends = starts[1:] + [len(closed)]
        runs = [{"start": s, "end": e, "gripper": "closed" if closed[s] else "open"} for s, e in zip(starts, ends)]
        min_frames = max(1, math.ceil(cfg.min_duration_s * self.fps))
        changed = True
        while changed and len(runs) > 1:
            changed = False
            for i, run in enumerate(runs):
                if run["end"] - run["start"] >= min_frames:
                    continue
                if i == 0:
                    runs[1]["start"] = run["start"]
                    runs.pop(0)
                elif i == len(runs) - 1:
                    runs[i - 1]["end"] = run["end"]
                    runs.pop(i)
                else:
                    left = runs[i - 1]["end"] - runs[i - 1]["start"]
                    right = runs[i + 1]["end"] - runs[i + 1]["start"]
                    if left >= right:
                        runs[i - 1]["end"] = runs[i + 1]["start"]
                        runs.pop(i)
                    else:
                        runs[i + 1]["start"] = runs[i - 1]["end"]
                        runs.pop(i)
                changed = True
                break
        return runs

    def video_path(self, ep: Episode, key: str) -> Path:
        if key == "observation.images.top":
            chunk, file = ep.top_chunk, ep.top_file
        elif key == "observation.images.gelsight":
            chunk, file = ep.gelsight_chunk, ep.gelsight_file
        else:
            raise ValueError(f"不支持的相机: {key}")
        return self.root / VIDEO_TEMPLATE.format(key=key, chunk=chunk, file=file)

    def frame_images(self, ep: Episode, indices: list[int]) -> dict[str, list[Any]]:
        try:
            import av
            from PIL import Image
        except ImportError as e:
            raise RuntimeError("export-inputs 需要安装 av 和 Pillow") from e
        result: dict[str, list[Any]] = {}
        for key, from_ts in [("observation.images.top", ep.top_from), ("observation.images.gelsight", ep.gelsight_from)]:
            wanted = sorted(set(indices))
            wanted_set = set(wanted)
            offset = int(round(from_ts * self.fps))
            selected: dict[int, Any] = {}
            with av.open(str(self.video_path(ep, key))) as container:
                for absolute, frame in enumerate(container.decode(video=0)):
                    local = absolute - offset
                    if local in wanted_set:
                        selected[local] = frame.to_image().convert("RGB")
                    if local > wanted[-1]:
                        break
            missing = [i for i in wanted if i not in selected]
            if missing:
                raise RuntimeError(f"episode {ep.index} {key}: 缺少视频帧 {missing[:5]}")
            result[key] = [selected[i] for i in indices]
        return result


def atomic_json(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def labels_root(path: Path, cfg: PhaseConfig) -> Path:
    path = path.resolve(); path.mkdir(parents=True, exist_ok=True)
    cfg.copy_to(path)
    (path / "labels").mkdir(exist_ok=True)
    (path / "astra_raw").mkdir(exist_ok=True)
    return path


def phase_label_template(ds: PhaseDataset, cfg: PhaseConfig, ep: Episode, segments: list[dict[str, Any]], *, origin: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "dataset": {"name": ds.root.name, "fps": ds.fps, "episode": ep.index, "length": ep.length},
        "phases_sha256": cfg.sha256,
        "segments": segments,
        "excluded": False,
        "exclude_reason": "",
        "origin": origin or {"source": "human", "model": "", "prompt_version": "phase_prompt/v1", "created_at": datetime.now(timezone.utc).isoformat()},
        "review": {"status": "pending", "reviewer": "", "reviewed_at": "", "comment": ""},
    }


def validate_segments(ds: PhaseDataset, cfg: PhaseConfig, ep: Episode, segments: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    normalized: list[dict[str, Any]] = []
    if not segments:
        return [], ["segments 为空"]
    expected = 0
    intervals = ds.gripper_intervals(ep.index, cfg)
    def gripper_at(frame: int) -> str:
        for r in intervals:
            if r["start"] <= frame < r["end"]:
                return r["gripper"]
        return intervals[-1]["gripper"]
    for i, raw in enumerate(segments):
        try:
            start, end = int(raw["start"]), int(raw["end"])
            phase = str(raw["phase"])
            raw_confidence = raw.get("confidence", 1.0)
            confidence = None if raw_confidence is None or raw_confidence == "" else float(raw_confidence)
            evidence = str(raw.get("evidence", ""))
        except Exception as e:
            errors.append(f"第 {i + 1} 段字段无效: {e}"); continue
        if start != expected:
            errors.append(f"第 {i + 1} 段 start={start} 不等于上一段 end={expected}")
        if end <= start or end > ep.length:
            errors.append(f"第 {i + 1} 段区间无效: [{start}, {end})，episode length={ep.length}")
        if phase not in cfg.by_key:
            errors.append(f"第 {i + 1} 段 phase={phase} 不存在")
        elif 0 <= start < ep.length and gripper_at(start) != cfg.by_key[phase].gripper:
            errors.append(f"第 {i + 1} 段 phase={phase} 与帧 {start} 的夹爪状态不一致")
        if confidence is not None and not 0 <= confidence <= 1:
            errors.append(f"第 {i + 1} 段 confidence 不在 [0,1]")
        normalized.append({"start": start, "end": end, "phase": phase, "confidence": confidence, "evidence": evidence})
        expected = end
    if normalized and normalized[0]["start"] != 0:
        errors.append("第一段必须从 0 开始")
    if normalized and normalized[-1]["end"] != ep.length:
        errors.append(f"最后一段 end={normalized[-1]['end']} 不等于 length={ep.length}")
    # Merge adjacent equal phase segments; this is explicitly allowed by the contract.
    merged: list[dict[str, Any]] = []
    for seg in normalized:
        if merged and merged[-1]["phase"] == seg["phase"] and merged[-1]["end"] == seg["start"]:
            merged[-1]["end"] = seg["end"]
            old_conf, new_conf = merged[-1].get("confidence"), seg.get("confidence")
            merged[-1]["confidence"] = (None if old_conf is None and new_conf is None else new_conf if old_conf is None else old_conf if new_conf is None else min(old_conf, new_conf))
            if seg["evidence"]: merged[-1]["evidence"] += ("；" if merged[-1]["evidence"] else "") + seg["evidence"]
        else:
            merged.append(dict(seg))
    return merged, errors


def soft_warnings(ds: PhaseDataset, cfg: PhaseConfig, ep: Episode, label: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    states = ds.gripper_values(ep.index, cfg)
    min_frames = 0.5 * ds.fps
    for i, seg in enumerate(label["segments"], 1):
        start, end = int(seg["start"]), int(seg["end"])
        if end - start < min_frames:
            warnings.append(f"第 {i} 段短于 0.5 秒")
        expected = cfg.by_key[seg["phase"]].gripper
        actual_closed = states[start:end] < cfg.threshold if cfg.closed_when == "below" else states[start:end] > cfg.threshold
        mismatch = float(np.count_nonzero(actual_closed != (expected == "closed"))) / max(1, end - start)
        if mismatch > 0.3:
            warnings.append(f"第 {i} 段夹爪状态不一致 {mismatch:.1%}")
        confidence = seg.get("confidence")
        if confidence is not None and float(confidence) < 0.6:
            warnings.append(f"第 {i} 段 confidence 低于 0.6")
    end_indices = [i for i, x in enumerate(label["segments"]) if x["phase"] == "release_end"]
    if end_indices and end_indices[-1] != len(label["segments"]) - 1:
        warnings.append("release_end 之后还有别的段")
    if not end_indices:
        warnings.append("整条 episode 没有 release_end")
    return warnings


def cmd_gripper_stats(args: argparse.Namespace) -> None:
    ds, cfg = PhaseDataset(Path(args.root)), PhaseConfig(Path(args.phases))
    eps = [args.episode] if args.episode is not None else sorted(ds.episodes)
    all_values = np.concatenate([ds.gripper_values(i, cfg) for i in eps])
    print(json.dumps({"episodes": len(eps), "fps": ds.fps, "state_index": cfg.state_index, "closed_when": cfg.closed_when, "threshold": cfg.threshold, "min": float(all_values.min()), "max": float(all_values.max()), "quantiles": {str(q): float(np.quantile(all_values, q)) for q in [0, .01, .1, .5, .9, .99, 1]}}, ensure_ascii=False, indent=2))
    for i in eps[:args.limit]:
        print(f"episode {i}: " + " ".join(f"[{r['start']},{r['end']}) {r['gripper']}" for r in ds.gripper_intervals(i, cfg)))


def cmd_init(args: argparse.Namespace) -> None:
    ds, cfg = PhaseDataset(Path(args.root)), PhaseConfig(Path(args.phases))
    out = labels_root(Path(args.labels_dir), cfg)
    print(f"初始化完成: {out}; dataset={ds.root.name}, episodes={len(ds.episodes)}, task={ds.tasks}")


def cmd_verify(args: argparse.Namespace) -> None:
    ds, cfg = PhaseDataset(Path(args.root)), PhaseConfig(Path(args.phases))
    out = labels_root(Path(args.labels_dir), cfg)
    pending = approved = rejected = excluded = 0
    for i, ep in sorted(ds.episodes.items()):
        p = out / "labels" / f"episode_{i:06d}.json"
        if not p.exists():
            pending += 1; continue
        label = json.loads(p.read_text(encoding="utf-8"))
        errs = []
        if label.get("phases_sha256") != cfg.sha256: errs.append("phases_sha256 不匹配")
        _, hard = validate_segments(ds, cfg, ep, label.get("segments", [])); errs.extend(hard)
        warns = soft_warnings(ds, cfg, ep, label) if not errs else []
        if errs or warns:
            print(json.dumps({"episode": i, "errors": errs, "warnings": warns}, ensure_ascii=False))
        status = label.get("review", {}).get("status")
        if label.get("excluded"): excluded += 1
        elif status == "approved": approved += 1
        elif status == "rejected": rejected += 1
        else: pending += 1
    print(json.dumps({"pending": pending, "approved": approved, "rejected": rejected, "excluded": excluded}, ensure_ascii=False, indent=2))


def _contact_sheet(images: list[tuple[Any, Any]], frames: list[int], values: np.ndarray, out: Path, cols: int = 4) -> None:
    from PIL import Image, ImageDraw, ImageFont
    cell_w, cell_h = 640, 360
    sheet = Image.new("RGB", (cols * cell_w, math.ceil(len(frames) / cols) * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for j, (top, gel) in enumerate(images):
        x, y = (j % cols) * cell_w, (j // cols) * cell_h
        top.thumbnail((310, 300)); gel.thumbnail((300, 300))
        sheet.paste(top, (x + 8, y + 40)); sheet.paste(gel, (x + 326, y + 40))
        draw.text((x + 8, y + 8), f"f={frames[j]} g={values[frames[j]]:.3f}", fill="black")
    out.parent.mkdir(parents=True, exist_ok=True); sheet.save(out)


def cmd_export_inputs(args: argparse.Namespace) -> None:
    ds, cfg = PhaseDataset(Path(args.root)), PhaseConfig(Path(args.phases))
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    eps = [args.episode] if args.episode is not None else sorted(ds.episodes)
    for i in eps:
        ep = ds.episodes[i]; values = ds.gripper_values(i, cfg)
        frames = list(range(0, ep.length, args.step))
        if frames[-1] != ep.length - 1: frames.append(ep.length - 1)
        images = ds.frame_images(ep, frames)
        sheets: list[str] = []
        for n in range(0, len(frames), args.sheet_size):
            sub = frames[n:n + args.sheet_size]
            pairs = [(images["observation.images.top"][j], images["observation.images.gelsight"][j]) for j in range(n, min(n + args.sheet_size, len(frames)))]
            name = f"sheet_{len(sheets):03d}.png"; _contact_sheet(pairs, sub, values, out / f"episode_{i:06d}" / name); sheets.append(name)
        intervals = ds.gripper_intervals(i, cfg)
        interval_text = "\n".join(f"- [{r['start']}, {r['end']}) {('闭合' if r['gripper']=='closed' else '张开')}" for r in intervals)
        request = {"schema": "planner_phase_input/v1", "episode": i, "length": ep.length, "fps": ds.fps, "task": ds.task_for_episode(ep), "goal": cfg.goal, "step_done_criteria": cfg.step_done_criteria, "task_done_criteria": cfg.task_done_criteria, "step": args.step, "gripper_intervals": intervals, "gripper_intervals_text": interval_text, "sheets": sheets}
        atomic_json(request, out / f"episode_{i:06d}" / "request.json")
        print(f"episode {i}: {len(frames)} frames -> {len(sheets)} sheets")


def cmd_import(args: argparse.Namespace) -> None:
    ds, cfg = PhaseDataset(Path(args.root)), PhaseConfig(Path(args.phases))
    out = labels_root(Path(args.labels_dir), cfg); source = Path(args.input).resolve()
    files = [source] if source.is_file() else sorted(source.glob("episode_*.json"))
    imported = 0
    for src in files:
        raw = json.loads(src.read_text(encoding="utf-8")); i = int(raw["episode"]); ep = ds.episodes[i]
        segments, errors = validate_segments(ds, cfg, ep, raw.get("segments", []))
        shutil.copy2(src, out / "astra_raw" / f"episode_{i:06d}.json")
        label = phase_label_template(ds, cfg, ep, segments, origin={"source": "astra", "model": args.model, "prompt_version": "phase_prompt/v1", "created_at": datetime.now(timezone.utc).isoformat()})
        label["excluded"] = bool(raw.get("suggest_exclude", False)); label["exclude_reason"] = str(raw.get("episode_note", ""))
        label["import_errors"] = errors
        atomic_json(label, out / "labels" / f"episode_{i:06d}.json")
        imported += 1
        print(f"episode {i}: {'通过' if not errors else '有错误，待人工修复'}")
    print(f"导入 {imported} 条")


def cmd_review(args: argparse.Namespace) -> None:
    ds, cfg = PhaseDataset(Path(args.root)), PhaseConfig(Path(args.phases))
    out = labels_root(Path(args.labels_dir), cfg)
    path = out / "labels" / f"episode_{args.episode:06d}.json"
    if not path.exists():
        raise SystemExit(f"找不到标注文件: {path}")
    label = json.loads(path.read_text(encoding="utf-8"))
    ep = ds.episodes[args.episode]
    _, errors = validate_segments(ds, cfg, ep, label.get("segments", []))
    if errors:
        raise SystemExit("不能改变审阅状态，硬性错误: " + "；".join(errors))
    if args.status not in {"pending", "approved", "rejected"}:
        raise SystemExit("status 必须是 pending、approved 或 rejected")
    label["review"] = {
        "status": args.status,
        "reviewer": args.reviewer,
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
        "comment": args.comment,
    }
    atomic_json(label, path)
    print(f"episode {args.episode}: {args.status}")


def cmd_export(args: argparse.Namespace) -> None:
    ds, cfg = PhaseDataset(Path(args.root)), PhaseConfig(Path(args.phases)); out = labels_root(Path(args.labels_dir), cfg)
    rows = []
    for p in sorted((out / "labels").glob("episode_*.json")):
        label = json.loads(p.read_text(encoding="utf-8")); i = int(label["dataset"]["episode"])
        if label.get("excluded") or label.get("review", {}).get("status") != "approved": continue
        ep = ds.episodes[i]; _, errors = validate_segments(ds, cfg, ep, label["segments"])
        if errors: raise SystemExit(f"episode {i} 仍有硬性错误: {errors}")
        rows.append(label)
    target = Path(args.output); target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    print(f"导出 {len(rows)} 条 -> {target}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, help="只读 LeRobot 数据集目录")
    p.add_argument("--phases", default=str(Path(__file__).with_name("phases.yaml")))
    p.add_argument("--labels-dir", default=None, help="阶段标注目录；不写入数据集")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("gripper-stats"); s.add_argument("--episode", type=int); s.add_argument("--limit", type=int, default=3)
    sub.add_parser("init")
    sub.add_parser("verify")
    s = sub.add_parser("export-inputs"); s.add_argument("--out", required=True); s.add_argument("--episode", type=int); s.add_argument("--step", type=int, default=7); s.add_argument("--sheet-size", type=int, default=16)
    s = sub.add_parser("import"); s.add_argument("--input", required=True); s.add_argument("--model", default="")
    s = sub.add_parser("review"); s.add_argument("--episode", type=int, required=True); s.add_argument("--status", required=True); s.add_argument("--reviewer", required=True); s.add_argument("--comment", default="")
    s = sub.add_parser("serve"); s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8765)
    s = sub.add_parser("export"); s.add_argument("--output", required=True)
    args = p.parse_args()
    if args.labels_dir is None:
        args.labels_dir = str(Path(args.root).with_name(Path(args.root).name + "_phase_labels"))
    if args.cmd == "serve":
        try:
            from .web import serve
        except ImportError:
            from web import serve
        serve(Path(args.root), Path(args.phases), Path(args.labels_dir), args.host, args.port)
    else:
        {"gripper-stats": cmd_gripper_stats, "init": cmd_init, "verify": cmd_verify, "export-inputs": cmd_export_inputs, "import": cmd_import, "review": cmd_review, "export": cmd_export}[args.cmd](args)


if __name__ == "__main__":
    main()
