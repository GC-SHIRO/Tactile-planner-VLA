#!/usr/bin/env python
"""LeRobot v3 子任务标注工具：局域网网页，多人协作，直接就地修改数据集副本。

子命令：
    init      把 subtasks.yaml 里的子任务追加到 meta/tasks.parquet（只追加缺少的，可重复执行）
    serve     启动标注网站
    verify    检查数据集一致性，统计标注进度
    finalize  全部标完后：删掉原始 task，子任务重新编号为 0..N-1
    preview   生成低码率预览视频（远程访问时减少带宽），serve 加 --preview-dir 使用

除数据集本身外不保存任何东西：
    - 标注结果 = 每帧的 task_index（data/**/*.parquet）+ meta/episodes 里的 tasks 列表
    - 编辑锁只在服务进程内存里，重启即清空
    - 预览视频（可选）放在数据集之外的单独目录，只用于网页播放，可随时删掉重建

依赖：pyarrow、pandas、PyYAML（lerobot 环境里都有）。兼容 Python 3.10+。
只能在数据集的【副本】上运行。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

logger = logging.getLogger("subtask_annotator")

INFO_PATH = "meta/info.json"
TASKS_PATH = "meta/tasks.parquet"
EPISODES_DIR = "meta/episodes"
STATIC_DIR = Path(__file__).resolve().parent / "static"

LOCK_TTL_S = 30 * 60  # 30 分钟无操作自动释放
MAX_USER_LEN = 32
VIDEO_CHUNK = 1 << 20  # 视频分块发送，1 MiB


# ---------------------------------------------------------------------------
# 子任务清单
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Subtask:
    id: int
    text: str
    end_state: str


def load_subtasks(path: Path) -> tuple[str, list[Subtask]]:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    goal = str(cfg.get("goal", ""))
    raw = cfg.get("subtasks") or []
    if not raw:
        raise SystemExit(f"{path}: subtasks 为空")
    subtasks: list[Subtask] = []
    seen_ids: set[int] = set()
    seen_texts: set[str] = set()
    for item in raw:
        sid = int(item["id"])
        text = str(item["text"]).strip()
        if not text:
            raise SystemExit(f"{path}: 子任务 {sid} 的 text 为空")
        if "_" in text:
            # processor_pi05 会把 "_" 替换成空格，训练时看到的字符串会和这里不一致
            raise SystemExit(f"{path}: 子任务 {sid} 的 text 含下划线: {text!r}")
        if sid in seen_ids:
            raise SystemExit(f"{path}: 子任务 id 重复: {sid}")
        if text in seen_texts:
            raise SystemExit(f"{path}: 子任务 text 重复: {text!r}")
        seen_ids.add(sid)
        seen_texts.add(text)
        subtasks.append(Subtask(sid, text, str(item.get("end_state", ""))))
    return goal, subtasks


# ---------------------------------------------------------------------------
# 文件工具
# ---------------------------------------------------------------------------


def atomic_write_table(table: pa.Table, path: Path) -> None:
    """先写临时文件再原子替换，避免写到一半中断把文件写坏。"""
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, path)


def atomic_write_json(obj: dict, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=4, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def replace_column(table: pa.Table, name: str, values) -> pa.Table:
    """替换一列，保持原有类型和 schema 元数据。"""
    idx = table.schema.get_field_index(name)
    field = table.schema.field(idx)
    metadata = table.schema.metadata
    table = table.set_column(idx, field, pa.array(values, type=field.type))
    return table.replace_schema_metadata(metadata)


def read_tasks(root: Path) -> list[str]:
    """按 task_index 顺序返回 task 文本。

    lerobot 用 tasks.iloc[task_index] 取文本（按行位置），所以要求第 i 行的 task_index 恰好是 i。
    """
    df = pd.read_parquet(root / TASKS_PATH)
    df.index.name = "task"
    indices = df["task_index"].tolist()
    if indices != list(range(len(df))):
        raise SystemExit(f"{TASKS_PATH} 的 task_index 不是 0..N-1 顺序排列: {indices}")
    return [str(t) for t in df.index]


def write_tasks(root: Path, texts: list[str]) -> None:
    df = pd.DataFrame({"task_index": list(range(len(texts)))}, index=pd.Index(texts, name="task"))
    path = root / TASKS_PATH
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 数据集
# ---------------------------------------------------------------------------


@dataclass
class Episode:
    index: int
    length: int
    meta_file: Path  # 这条 episode 所在的 meta/episodes parquet
    data_file: Path
    # video_key -> (相对视频路径, from_timestamp, to_timestamp)
    videos: dict[str, tuple[str, float, float]]


class Dataset:
    def __init__(self, root: Path, subtasks: list[Subtask]):
        self.root = root.resolve()
        self.info = json.loads((self.root / INFO_PATH).read_text(encoding="utf-8"))
        self.fps = float(self.info["fps"])
        self.video_keys = [k for k, f in self.info["features"].items() if f.get("dtype") == "video"]
        self.data_path_tpl: str = self.info["data_path"]
        self.video_path_tpl: str | None = self.info.get("video_path")

        self.subtasks = subtasks
        self.tasks = read_tasks(self.root)
        text_to_index = {t: i for i, t in enumerate(self.tasks)}
        missing = [s.text for s in subtasks if s.text not in text_to_index]
        if missing:
            raise SystemExit(f"tasks.parquet 里缺少这些子任务，请先运行 init：{missing}")
        self.sub_id_to_task: dict[int, int] = {s.id: text_to_index[s.text] for s in subtasks}
        self.task_to_sub_id: dict[int, int] = {v: k for k, v in self.sub_id_to_task.items()}
        self.sub_task_indices = np.array(sorted(self.task_to_sub_id), dtype=np.int64)

        self.episodes: dict[int, Episode] = self._load_episodes()

    # -- 元数据 ---------------------------------------------------------------

    def _load_episodes(self) -> dict[int, Episode]:
        files = sorted((self.root / EPISODES_DIR).rglob("*.parquet"))
        if not files:
            raise SystemExit(f"{EPISODES_DIR} 下没有 parquet 文件")
        episodes: dict[int, Episode] = {}
        for mf in files:
            schema_names = set(pq.read_schema(mf).names)
            wanted = ["episode_index", "length", "data/chunk_index", "data/file_index"]
            for key in self.video_keys:
                wanted += [
                    f"videos/{key}/chunk_index",
                    f"videos/{key}/file_index",
                    f"videos/{key}/from_timestamp",
                    f"videos/{key}/to_timestamp",
                ]
            absent = [c for c in wanted if c not in schema_names]
            if absent:
                raise SystemExit(f"{mf} 缺少列: {absent}")
            for row in pq.read_table(mf, columns=wanted).to_pylist():
                ep = int(row["episode_index"])
                data_rel = self.data_path_tpl.format(
                    chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
                )
                videos = {}
                for key in self.video_keys:
                    rel = self.video_path_tpl.format(
                        video_key=key,
                        chunk_index=row[f"videos/{key}/chunk_index"],
                        file_index=row[f"videos/{key}/file_index"],
                    )
                    videos[key] = (
                        rel,
                        float(row[f"videos/{key}/from_timestamp"]),
                        float(row[f"videos/{key}/to_timestamp"]),
                    )
                episodes[ep] = Episode(ep, int(row["length"]), mf, self.root / data_rel, videos)
        return dict(sorted(episodes.items()))

    def video_files(self) -> set[str]:
        """允许通过 HTTP 访问的视频文件（相对路径），防止路径穿越。"""
        return {rel for ep in self.episodes.values() for rel, _, _ in ep.videos.values()}

    # -- 读取标注 ---------------------------------------------------------------

    def _read_frames(self, path: Path) -> dict[int, np.ndarray]:
        """读一个 data 文件，返回 episode -> 按 frame_index 排好序的 task_index 数组。"""
        t = pq.read_table(path, columns=["episode_index", "frame_index", "task_index"])
        ep = t["episode_index"].to_numpy()
        fr = t["frame_index"].to_numpy()
        ti = t["task_index"].to_numpy()
        order = np.lexsort((fr, ep))
        ep, fr, ti = ep[order], fr[order], ti[order]
        out: dict[int, np.ndarray] = {}
        bounds = np.flatnonzero(np.diff(ep)) + 1
        for start, end in zip(np.r_[0, bounds], np.r_[bounds, len(ep)]):
            if end > start:
                out[int(ep[start])] = ti[start:end]
        return out

    def episode_labels(self, ep_index: int) -> np.ndarray:
        ep = self.episodes[ep_index]
        labels = self._read_frames(ep.data_file).get(ep_index)
        if labels is None or len(labels) != ep.length:
            got = None if labels is None else len(labels)
            raise ValueError(f"episode {ep_index}: data 文件里的帧数 {got} 与 length {ep.length} 不一致")
        return labels

    def summarize(self, labels: np.ndarray) -> tuple[bool, int]:
        """返回 (是否全部帧都是子任务, 段数)。"""
        done = bool(np.isin(labels, self.sub_task_indices).all())
        n_segments = int(np.count_nonzero(np.diff(labels))) + 1 if len(labels) else 0
        return done, n_segments

    def scan_all(self) -> dict[int, tuple[bool, int]]:
        result: dict[int, tuple[bool, int]] = {}
        for path in sorted({ep.data_file for ep in self.episodes.values()}):
            for ep_index, labels in self._read_frames(path).items():
                if ep_index in self.episodes:
                    result[ep_index] = self.summarize(labels)
        return result

    def segments_of(self, labels: np.ndarray) -> list[dict]:
        """把逐帧标签压缩成段。原始 task 的帧 subtask_id 为 None。"""
        segments = []
        if not len(labels):
            return segments
        starts = np.r_[0, np.flatnonzero(np.diff(labels)) + 1]
        ends = np.r_[starts[1:], len(labels)]
        for s, e in zip(starts, ends):
            segments.append(
                {"start": int(s), "end": int(e), "subtask_id": self.task_to_sub_id.get(int(labels[s]))}
            )
        return segments

    # -- 写入标注 ---------------------------------------------------------------

    def build_labels(self, ep_index: int, segments: list[dict]) -> np.ndarray:
        """校验前端发来的切分，并展开成逐帧 task_index。"""
        length = self.episodes[ep_index].length
        if not segments:
            raise ValueError("没有段落")
        starts = [int(s["start"]) for s in segments]
        if starts[0] != 0:
            raise ValueError("第一段必须从第 0 帧开始")
        if any(b <= a for a, b in zip(starts, starts[1:])):
            raise ValueError("段落起始帧必须严格递增")
        if starts[-1] >= length:
            raise ValueError(f"最后一段的起始帧超出 episode 长度 {length}")
        labels = np.empty(length, dtype=np.int64)
        ends = starts[1:] + [length]
        for seg, s, e in zip(segments, starts, ends):
            sid = seg.get("subtask_id")
            if sid is None or int(sid) not in self.sub_id_to_task:
                raise ValueError(f"第 {s} 帧开始的段落没有选择有效的子任务")
            labels[s:e] = self.sub_id_to_task[int(sid)]
        return labels

    def write_episode(self, ep_index: int, labels: np.ndarray) -> None:
        """就地写回一条 episode。调用方必须持有全局写锁。"""
        ep = self.episodes[ep_index]

        # 1) data/**/*.parquet 的 task_index 列
        table = pq.read_table(ep.data_file)
        ep_col = table["episode_index"].to_numpy()
        fr_col = table["frame_index"].to_numpy()
        ti = table["task_index"].to_numpy().copy()
        mask = ep_col == ep_index
        frames = fr_col[mask]
        if len(frames) != ep.length or frames.min() != 0 or frames.max() != ep.length - 1:
            raise ValueError(f"episode {ep_index}: data 文件里的帧与 length 不一致，拒绝写入")
        ti[mask] = labels[frames]
        atomic_write_table(replace_column(table, "task_index", ti), ep.data_file)

        # 2) meta/episodes 的 tasks 列表（按出现顺序去重）
        used: list[str] = []
        for t in labels[np.r_[0, np.flatnonzero(np.diff(labels)) + 1]]:
            text = self.tasks[int(t)]
            if text not in used:
                used.append(text)
        meta = pq.read_table(ep.meta_file)
        tasks_col = meta["tasks"].to_pylist()
        meta_eps = meta["episode_index"].to_pylist()
        tasks_col[meta_eps.index(ep_index)] = used
        atomic_write_table(replace_column(meta, "tasks", tasks_col), ep.meta_file)


# ---------------------------------------------------------------------------
# 内存锁
# ---------------------------------------------------------------------------


class LockTable:
    def __init__(self, ttl_s: float = LOCK_TTL_S):
        self.ttl_s = ttl_s
        self._locks: dict[int, tuple[str, float]] = {}
        self._mutex = threading.Lock()

    def _purge(self) -> None:
        now = time.time()
        for ep in [ep for ep, (_, exp) in self._locks.items() if exp < now]:
            del self._locks[ep]

    def acquire(self, ep: int, user: str) -> str | None:
        """成功返回 None，被别人占用时返回占用人。同一个人可以重复获取。"""
        with self._mutex:
            self._purge()
            holder = self._locks.get(ep)
            if holder and holder[0] != user:
                return holder[0]
            self._locks[ep] = (user, time.time() + self.ttl_s)
            return None

    def holds(self, ep: int, user: str) -> bool:
        with self._mutex:
            self._purge()
            holder = self._locks.get(ep)
            return bool(holder and holder[0] == user)

    def release(self, ep: int, user: str) -> None:
        with self._mutex:
            holder = self._locks.get(ep)
            if holder and holder[0] == user:
                del self._locks[ep]

    def snapshot(self) -> dict[int, str]:
        with self._mutex:
            self._purge()
            return {ep: user for ep, (user, _) in self._locks.items()}


# ---------------------------------------------------------------------------
# HTTP 服务
# ---------------------------------------------------------------------------


class App:
    def __init__(self, dataset: Dataset, goal: str, preview_dir: Path | None = None):
        self.ds = dataset
        self.goal = goal
        self.preview_dir = preview_dir
        self.locks = LockTable()
        self.write_lock = threading.Lock()  # 所有写操作串行：多条 episode 可能共用一个 parquet 文件
        self.status_lock = threading.Lock()
        self.status = dataset.scan_all()
        self.video_files = dataset.video_files()

    def meta(self) -> dict:
        return {
            "goal": self.goal,
            "fps": self.ds.fps,
            "video_keys": self.ds.video_keys,
            "subtasks": [{"id": s.id, "text": s.text, "end_state": s.end_state} for s in self.ds.subtasks],
            "lock_ttl_s": self.locks.ttl_s,
        }

    def list_episodes(self) -> list[dict]:
        locks = self.locks.snapshot()
        with self.status_lock:
            status = dict(self.status)
        out = []
        for ep in self.ds.episodes.values():
            done, n_seg = status.get(ep.index, (False, 0))
            out.append(
                {
                    "episode": ep.index,
                    "length": ep.length,
                    "done": done,
                    "segments": n_seg if done else 0,
                    "locked_by": locks.get(ep.index),
                }
            )
        return out

    def episode_detail(self, ep_index: int) -> dict:
        ep = self.ds.episodes[ep_index]
        labels = self.ds.episode_labels(ep_index)
        return {
            "episode": ep_index,
            "length": ep.length,
            "fps": self.ds.fps,
            "videos": {
                key: {"url": "/video/" + rel, "from": start, "to": end}
                for key, (rel, start, end) in ep.videos.items()
            },
            "segments": self.ds.segments_of(labels),
            "locked_by": self.locks.snapshot().get(ep_index),
        }

    def save(self, ep_index: int, user: str, segments: list[dict]) -> dict:
        if not self.locks.holds(ep_index, user):
            raise PermissionError("你没有持有这条 episode 的编辑锁（可能已超时被释放），请刷新后重新进入")
        labels = self.ds.build_labels(ep_index, segments)
        with self.write_lock:
            self.ds.write_episode(ep_index, labels)
        summary = self.ds.summarize(labels)
        with self.status_lock:
            self.status[ep_index] = summary
        logger.info("saved episode %d by %s: %d segments", ep_index, user, summary[1])
        return {"ok": True, "segments": summary[1]}


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "SubtaskAnnotator/1.0"

        def log_message(self, fmt, *args):  # 逐条请求日志只在 -v 时输出，避免视频分段请求刷屏
            logger.debug("%s - " + fmt, self.address_string(), *args)

        # -- 响应工具 --------------------------------------------------------

        def _json(self, obj, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _error(self, status: int, message: str) -> None:
            self._json({"error": message}, status)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def _user(self, body: dict) -> str:
            user = str(body.get("user", "")).strip()
            if not user or len(user) > MAX_USER_LEN:
                raise ValueError("请先填写你的名字")
            return user

        # -- 路由 ------------------------------------------------------------

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            try:
                if path in ("/", "/index.html"):
                    return self._static("index.html")
                if path.startswith("/static/"):
                    return self._static(path[len("/static/") :])
                if path == "/api/meta":
                    return self._json(app.meta())
                if path == "/api/episodes":
                    return self._json(app.list_episodes())
                m = re.fullmatch(r"/api/episodes/(\d+)", path)
                if m:
                    ep = int(m.group(1))
                    if ep not in app.ds.episodes:
                        return self._error(404, "episode 不存在")
                    return self._json(app.episode_detail(ep))
                if path.startswith("/video/"):
                    return self._video(path[len("/video/") :])
                self._error(404, "not found")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as e:  # noqa: BLE001
                logger.exception("GET %s failed", path)
                self._error(500, f"{type(e).__name__}: {e}")

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            m = re.fullmatch(r"/api/episodes/(\d+)/(lock|heartbeat|unlock|save)", path)
            if not m:
                return self._error(404, "not found")
            ep, action = int(m.group(1)), m.group(2)
            if ep not in app.ds.episodes:
                return self._error(404, "episode 不存在")
            try:
                body = self._read_json()
                user = self._user(body)
                if action in ("lock", "heartbeat"):
                    holder = app.locks.acquire(ep, user)
                    if holder:
                        return self._json({"error": f"{holder} 正在编辑", "locked_by": holder}, 409)
                    return self._json({"ok": True})
                if action == "unlock":
                    app.locks.release(ep, user)
                    return self._json({"ok": True})
                return self._json(app.save(ep, user, body.get("segments") or []))
            except PermissionError as e:
                self._error(409, str(e))
            except ValueError as e:
                self._error(400, str(e))
            except Exception as e:  # noqa: BLE001
                logger.exception("POST %s failed", path)
                self._error(500, f"{type(e).__name__}: {e}")

        # -- 静态文件 --------------------------------------------------------

        def _static(self, name: str) -> None:
            target = (STATIC_DIR / name).resolve()
            if STATIC_DIR not in target.parents or not target.is_file():
                return self._error(404, "not found")
            ctype = {
                ".html": "text/html; charset=utf-8",
                ".js": "text/javascript; charset=utf-8",
                ".css": "text/css; charset=utf-8",
            }.get(target.suffix, "application/octet-stream")
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        # -- 视频（支持 Range，浏览器拖动进度条需要） --------------------------

        def _video(self, rel: str) -> None:
            if rel not in app.video_files:
                return self._error(404, "video not found")
            file = app.ds.root / rel
            if app.preview_dir is not None and (app.preview_dir / rel).is_file():
                file = app.preview_dir / rel  # 预览版：帧数和时间戳与原视频一致
            size = file.stat().st_size
            start, end = 0, size - 1
            status = HTTPStatus.OK
            rng = self.headers.get("Range")
            if rng:
                m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
                if not m or (not m.group(1) and not m.group(2)):
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                if m.group(1):
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else size - 1
                else:  # bytes=-N：最后 N 字节
                    start = max(0, size - int(m.group(2)))
                end = min(end, size - 1)
                if start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with open(file, "rb") as f:
                f.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    chunk = f.read(min(VIDEO_CHUNK, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

    return Handler


# ---------------------------------------------------------------------------
# 子命令
# ---------------------------------------------------------------------------


def cmd_init(args) -> None:
    root = Path(args.root)
    _, subtasks = load_subtasks(Path(args.subtasks))
    tasks = read_tasks(root)
    missing = [s.text for s in subtasks if s.text not in tasks]
    originals = [t for t in tasks if t not in {s.text for s in subtasks}]
    print(f"原始 task（{len(originals)} 个）: {originals}")
    if not missing:
        print("所有子任务都已在 tasks.parquet 中，无需修改。")
        return
    new_tasks = tasks + missing
    write_tasks(root, new_tasks)
    info_path = root / INFO_PATH
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["total_tasks"] = len(new_tasks)
    atomic_write_json(info, info_path)
    print(f"追加了 {len(missing)} 个子任务，total_tasks = {len(new_tasks)}")
    for i, t in enumerate(new_tasks):
        print(f"  {i:3d}  {t}")


def cmd_serve(args) -> None:
    goal, subtasks = load_subtasks(Path(args.subtasks))
    ds = Dataset(Path(args.root), subtasks)
    preview_dir = Path(args.preview_dir).expanduser() if args.preview_dir else None
    app = App(ds, goal, preview_dir)
    done = sum(1 for d, _ in app.status.values() if d)
    print(f"数据集: {ds.root}")
    print(f"episodes: {len(ds.episodes)}（已完成 {done}），相机: {ds.video_keys}，fps: {ds.fps}")
    if preview_dir is not None:
        have = sum((preview_dir / rel).is_file() for rel in app.video_files)
        print(f"预览视频: {preview_dir}（{have}/{len(app.video_files)} 个可用，缺的用原视频）")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    server.daemon_threads = True
    print(f"标注网站: http://{args.host}:{args.port}  （局域网内用本机 IP 访问）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")


def cmd_verify(args) -> None:
    _, subtasks = load_subtasks(Path(args.subtasks))
    ds = Dataset(Path(args.root), subtasks)
    problems: list[str] = []
    todo: list[int] = []
    meta_tasks: dict[int, list[str]] = {}
    for mf in sorted({ep.meta_file for ep in ds.episodes.values()}):
        t = pq.read_table(mf, columns=["episode_index", "tasks"])
        for ep, tasks in zip(t["episode_index"].to_pylist(), t["tasks"].to_pylist()):
            meta_tasks[int(ep)] = list(tasks or [])
    n_tasks = len(ds.tasks)
    for path in sorted({ep.data_file for ep in ds.episodes.values()}):
        for ep_index, labels in ds._read_frames(path).items():
            ep = ds.episodes.get(ep_index)
            if ep is None:
                problems.append(f"{path.name}: episode {ep_index} 不在 meta/episodes 里")
                continue
            if len(labels) != ep.length:
                problems.append(f"episode {ep_index}: 帧数 {len(labels)} != length {ep.length}")
            if labels.min() < 0 or labels.max() >= n_tasks:
                problems.append(f"episode {ep_index}: task_index 超出范围 [0, {n_tasks})")
                continue
            used = {ds.tasks[int(i)] for i in np.unique(labels)}
            if used != set(meta_tasks.get(ep_index, [])):
                problems.append(
                    f"episode {ep_index}: meta/episodes 的 tasks {meta_tasks.get(ep_index)} 与逐帧标注 {sorted(used)} 不一致"
                )
            if not ds.summarize(labels)[0]:
                todo.append(ep_index)
    print(f"episodes: {len(ds.episodes)}，已完成 {len(ds.episodes) - len(todo)}，未完成 {len(todo)}")
    if todo:
        print(f"未完成: {todo[:50]}{' ...' if len(todo) > 50 else ''}")
    if problems:
        print(f"发现 {len(problems)} 个问题：")
        for p in problems:
            print("  - " + p)
        raise SystemExit(1)
    print("一致性检查通过。")


def cmd_finalize(args) -> None:
    root = Path(args.root)
    _, subtasks = load_subtasks(Path(args.subtasks))
    ds = Dataset(root, subtasks)
    status = ds.scan_all()
    todo = [ep for ep in ds.episodes if not status.get(ep, (False, 0))[0]]
    if todo:
        raise SystemExit(f"还有 {len(todo)} 条 episode 没有标完，不能收尾: {todo[:50]}")

    # 旧 task_index -> 新 task_index（按 subtasks.yaml 的顺序重新编号为 0..N-1）
    new_texts = [s.text for s in subtasks]
    remap = np.full(len(ds.tasks), -1, dtype=np.int64)
    for new_i, s in enumerate(subtasks):
        remap[ds.sub_id_to_task[s.id]] = new_i
    removed = [t for i, t in enumerate(ds.tasks) if remap[i] < 0]
    print(f"将删除原始 task: {removed}")
    print("新的 tasks.parquet:")
    for i, t in enumerate(new_texts):
        print(f"  {i:3d}  {t}")
    if not args.yes:
        print("\n确认无误后加 --yes 重新运行。")
        return

    data_files = sorted({ep.data_file for ep in ds.episodes.values()})
    # 先把所有新文件写成 .tmp，全部成功后再统一替换，尽量缩小中途失败的窗口
    pending: list[tuple[Path, Path]] = []
    for path in data_files:
        table = pq.read_table(path)
        old = table["task_index"].to_numpy()
        new = remap[old]
        if (new < 0).any():
            raise SystemExit(f"{path}: 仍有帧使用原始 task，已中止（未修改任何文件）")
        tmp = path.with_name(path.name + ".tmp")
        pq.write_table(replace_column(table, "task_index", new), tmp)
        pending.append((tmp, path))
    for tmp, path in pending:
        os.replace(tmp, path)
    write_tasks(root, new_texts)
    info_path = root / INFO_PATH
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["total_tasks"] = len(new_texts)
    atomic_write_json(info, info_path)
    print(f"完成：重写了 {len(data_files)} 个 data 文件，total_tasks = {len(new_texts)}")
    print("下一步：清掉 HF datasets 缓存，再用 LeRobotDataset 加载抽帧检查 item['task']（见 README）。")


def _packet_pts(path: Path) -> list[int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    return sorted(int(x.strip(",")) for x in out.split() if x.strip(","))


def _timescale(path: Path) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=time_base", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    num, den = out.split("/")
    assert num == "1", out
    return int(den)


def _make_preview(src: Path, dst: Path, height: int, crf: int, gop: int) -> str:
    """转码一个视频为低码率预览版；帧数和每帧时间戳必须与原视频完全一致，否则不落盘。"""
    ts = _timescale(src)
    tmp = dst.with_name(dst.name + ".tmp")
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(src), "-an", "-vf", f"scale=-2:{height}",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-g", str(gop), "-bf", "0",
         "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-video_track_timescale", str(ts),
         "-movflags", "+faststart", "-f", "mp4", "-y", str(tmp)],
        check=True, capture_output=True, text=True,
    )
    if _packet_pts(tmp) != _packet_pts(src):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{src}: 预览视频的时间戳与原视频不一致")
    os.replace(tmp, dst)
    return f"{src.stat().st_size / 1e6:.0f}MB -> {dst.stat().st_size / 1e6:.1f}MB"


def cmd_preview(args) -> None:
    root = Path(args.root)
    out = Path(args.out).expanduser().resolve()
    if out == root.resolve() or root.resolve() in out.parents:
        raise SystemExit("--out 不能放在数据集目录里面")
    _, subtasks = load_subtasks(Path(args.subtasks))
    ds = Dataset(root, subtasks)
    rels = sorted(ds.video_files())
    todo = [r for r in rels if args.force or not (out / r).is_file()]
    print(f"{len(rels)} 个视频，需要生成 {len(todo)} 个 -> {out}（{args.height}p, crf {args.crf}, gop {args.gop}）")

    def one(rel: str) -> str:
        return f"{rel}: " + _make_preview(ds.root / rel, out / rel, args.height, args.crf, args.gop)

    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, fut in enumerate([pool.submit(one, r) for r in todo], 1):
            try:
                print(f"[{i}/{len(todo)}] {fut.result()}", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"[{i}/{len(todo)}] 失败: {e}", flush=True)
    print(f"完成，失败 {failed} 个。启动时加 --preview-dir {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="数据集副本的根目录（含 meta/、data/、videos/）")
    parser.add_argument("--subtasks", required=True, help="subtasks.yaml 路径")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="把子任务追加到 tasks.parquet")
    p_serve = sub.add_parser("serve", help="启动标注网站")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--preview-dir", help="预览视频目录（preview 子命令生成）；有预览版就发预览版")
    sub.add_parser("verify", help="检查一致性和标注进度")
    p_fin = sub.add_parser("finalize", help="删掉原始 task，子任务重新编号")
    p_fin.add_argument("--yes", action="store_true", help="确认执行（不加则只打印计划）")
    p_pre = sub.add_parser("preview", help="生成低码率预览视频（不改数据集）")
    p_pre.add_argument("--out", required=True, help="输出目录，必须在数据集目录之外")
    p_pre.add_argument("--height", type=int, default=360)
    p_pre.add_argument("--crf", type=int, default=28)
    p_pre.add_argument("--gop", type=int, default=10, help="关键帧间隔（帧），越小跳转越快、文件越大")
    p_pre.add_argument("--workers", type=int, default=8)
    p_pre.add_argument("--force", action="store_true", help="已存在的也重新生成")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    cmds = {"init": cmd_init, "serve": cmd_serve, "verify": cmd_verify, "finalize": cmd_finalize,
            "preview": cmd_preview}
    cmds[args.cmd](args)


if __name__ == "__main__":
    main()
