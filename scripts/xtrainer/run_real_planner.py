#!/usr/bin/env python
"""Interactive X-trainer run: Pi05 executes, the VLM planner picks the subtask.

NOT SUPPORTED in the left-arm tactile version: ``main()`` refuses to start (see ``UNSUPPORTED``).

A terminal session around run_real.py. Connect once, then start / stop / reset episodes from
the prompt. Every ``interval_s`` the planner looks at the cameras (the same cropped and flipped
images Pi05 gets) and the reply is shown as it arrives. A new instruction replaces the task
string Pi05 receives on its next chunk request. "done" stops the arms where they are.

    # real robot (all run_real.py options apply)
    python scripts/xtrainer/run_real_planner.py --execute --host <pi05 server> \
        --planner-api-base http://192.168.20.20:8000/v1

    # cameras + planner only, no arms, no Pi05: fold by hand and watch the planner
    python scripts/xtrainer/run_real_planner.py --planner-only

    # watch the planner while folding by teleoperation: the collection TUI must leave the cameras free
    python experiments/run_tui.py --no-cameras          # in X-Trainer-Data-tui
    python scripts/xtrainer/run_real_planner.py --planner-only --planner-log [--planner-interval 1.5]

Commands are shown at the bottom of the screen. Nothing is written to disk unless asked:
--planner-log (or --planner-log-dir DIR) writes events.jsonl (every query and command),
planner.jsonl (full planner exchanges), frames/ (the image each query saw) and run.log (all logs);
--log-control adds the client control trace, as in run_real.py.

The terminal is not an emergency stop. Keep the hardware E-stop within reach.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for _path in (SCRIPT_DIR, REPO_ROOT, REPO_ROOT / "tools" / "planner"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import run_real as rr
from planner_common import DEFAULT_PROMPT, PlannerSession, PlannerStep, load_settings, make_planner

from deploy.xtrainer.real.hardware.realsense_camera import build_xtrainer_cameras, read_camera_observations

UI = logging.getLogger("planner_ui")
DEFAULT_LOG_ROOT = REPO_ROOT / "outputs" / "xtrainer" / "planner_runs"
# Episode timeout = the longest training episode of Box_280 (ep 20: 4014 frames, 191.1 s at 21 Hz).
# The planner rarely answers "done" (training labels only the very last frame as done), so this
# step limit is what ends a fold. One step = one executed action at --control-hz = one dataset frame.
DEFAULT_MAX_STEPS = 4014
RESETTING = "复位中"


# ── arguments ────────────────────────────────────────────────────────────────


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = rr.build_parser(argparse.ArgumentParser(
        description="Pi05 + VLM planner on the X-trainer, with an interactive terminal",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter))
    parser.set_defaults(max_steps=DEFAULT_MAX_STEPS)
    for action in parser._actions:  # --planner-only needs no Pi05 server
        if action.dest == "host":
            action.required = False
    group = parser.add_argument_group("planner")
    group.add_argument("--planner-api-base", default="http://192.168.20.20:8000/v1",
                       help="OpenAI-compatible endpoint of the planner vLLM server")
    group.add_argument("--planner-model", default="planner", help="served model name")
    group.add_argument("--planner-prompt", default=str(DEFAULT_PROMPT), help="planner_prompt.yaml")
    group.add_argument("--planner-timeout", type=float, default=10.0, help="seconds per planner request")
    group.add_argument("--planner-interval", type=float, default=None,
                       help="seconds between planner queries; default: interval_s of --planner-prompt "
                            "(what the planner was trained with; other values change what its history shows)")
    group.add_argument("--planner-max-errors", type=int, default=3,
                       help="stop the arms after this many planner errors in a row; 0 = never")
    group.add_argument("--planner-log", action="store_true",
                       help="write run logs (events, planner exchanges, frames, run.log); off by default")
    group.add_argument("--planner-log-dir", type=Path, default=None,
                       help=f"log directory, implies --planner-log (default: {DEFAULT_LOG_ROOT}/<local time>)")
    group.add_argument("--planner-only", action="store_true",
                       help="cameras + planner only: no arms, no Pi05 server")
    group.add_argument("--plain", action="store_true",
                       help="plain stdin prompt instead of prompt_toolkit (no status bar)")
    args = parser.parse_args(argv)
    if not args.planner_only:
        if not args.host:
            parser.error("--host is required unless --planner-only")
        if not args.execute:
            parser.error("pass --execute only after completing the safety checks (or use --planner-only)")
    if args.planner_interval is not None and args.planner_interval <= 0:
        parser.error("--planner-interval must be > 0")
    rr._validate_args(args)
    return args


# ── terminal ─────────────────────────────────────────────────────────────────


class Console:
    """prompt_toolkit prompt with a live status bar; logs scroll above it. Falls back to plain stdin."""

    def __init__(self, toolbar, plain: bool):
        self._toolbar = toolbar
        self._session = self._patch = None
        self._queue: asyncio.Queue | None = None
        if not plain:
            try:
                from prompt_toolkit import PromptSession
                from prompt_toolkit.patch_stdout import patch_stdout
            except ImportError:
                print("prompt_toolkit 未安装，使用普通输入（pip install prompt_toolkit 可获得状态栏）")
            else:
                self._session = PromptSession(bottom_toolbar=toolbar, refresh_interval=0.5)
                self._patch = patch_stdout(raw=True)

    @property
    def rich(self) -> bool:
        return self._session is not None

    def __enter__(self):
        if self._patch is not None:
            self._patch.__enter__()
        return self

    def __exit__(self, *exc):
        if self._patch is not None:
            self._patch.__exit__(*exc)

    async def read(self) -> str:
        """One command line. Raises KeyboardInterrupt on Ctrl+C (prompt_toolkit) and EOFError on Ctrl+D."""
        if self._session is not None:
            return await self._session.prompt_async("planner> ")
        if self._queue is None:
            self._queue = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def reader():  # daemon thread: a blocked readline never holds up exit
                for line in sys.stdin:
                    loop.call_soon_threadsafe(self._queue.put_nowait, line)
                loop.call_soon_threadsafe(self._queue.put_nowait, None)

            threading.Thread(target=reader, daemon=True, name="stdin").start()
        line = await self._queue.get()
        if line is None:
            raise EOFError
        return line


def setup_logging(log_dir: Path | None, show) -> None:
    """On screen the planner UI, warnings, and (verbose) the rest; with a log dir also everything to run.log."""
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in list(root.handlers):
        root.removeHandler(handler)
    if log_dir is not None:
        file_handler = logging.FileHandler(log_dir / "run.log", encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(file_handler)
    screen = logging.StreamHandler(sys.stdout)  # created inside patch_stdout, so it writes above the prompt
    screen.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    screen.addFilter(lambda r: r.name == UI.name or r.levelno >= logging.WARNING or show())
    root.addHandler(screen)


# ── session ──────────────────────────────────────────────────────────────────


class App:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.settings = load_settings(args.planner_prompt)
        if args.planner_interval is not None:
            self.settings.interval_s = args.planner_interval
        self.n_instr = len(self.settings.instructions)
        self.log_dir: Path | None = None  # file logging is opt-in: --planner-log / --planner-log-dir
        if args.planner_log or args.planner_log_dir is not None:
            self.log_dir = args.planner_log_dir or DEFAULT_LOG_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
            (self.log_dir / "frames").mkdir(parents=True, exist_ok=True)
        self.planner = make_planner(self.settings, api_base=args.planner_api_base, model_id=args.planner_model,
                                    log_path=str(self.log_dir / "planner.jsonl") if self.log_dir else None,
                                    request_timeout_s=args.planner_timeout)
        self.session = PlannerSession(self.planner, self.settings)
        self._query_lock = threading.Lock()  # one planner call at a time, even when an old one is abandoned

        self.policy = self.env = self.cameras = self.reset_pose = None
        self.control_log = None
        self.control_task: asyncio.Task | None = None
        self.action_task: asyncio.Task | None = None  # g / r run in the background so the prompt stays live
        self.busy: str | None = None

        self.running = False  # an episode is executing (arms moving, or planner active in --planner-only)
        self.paused = False  # planner on hold; set by the operator or by a manual subtask
        self.finished = False  # the planner said done
        self.gen = 0  # bumped by every operator intervention; replies from an older gen are dropped
        self.errors = 0
        self.episode = 1
        self.episode_started: float | None = None
        self.n_query = 0
        self.next_query_at = 0.0
        self.querying_since: float | None = None
        self.last_latency: float | None = None
        self.verbose = False
        self.rich = False  # prompt_toolkit status bar in use
        self._last_ctrl_c = 0.0
        self.events = None
        if self.log_dir is not None:
            self.events = (self.log_dir / "events.jsonl").open("a", encoding="utf-8", buffering=1)

    # ── output ──

    def say(self, text: str) -> None:
        UI.info(text)

    def record(self, event: str, **fields) -> None:
        if self.events is None:
            return
        rec = {"event": event, "time": datetime.now().isoformat(timespec="milliseconds"), "episode": self.episode,
               **fields}
        self.events.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    def label(self, task: str) -> str:
        if task in self.settings.instructions:
            return f"[{self.settings.instructions.index(task)}] {task.split('step:', 1)[-1].strip()}"
        return f"[-] {task}"

    def hint(self) -> str:
        # Without prompt_toolkit, Ctrl+C is a signal: asyncio stops everything and the script exits.
        stop = "s 或 Ctrl+C 停止" if self.rich else "s 停止(Ctrl+C 停止并退出)"
        return (f"g 开始/继续 · {stop} · r 复位/新一轮 · p 暂停/恢复planner · 0-{self.n_instr - 1} 指定子任务 · "
                f"h 子任务列表 · v 详细日志 · q 退出")

    def status(self) -> str:
        if self.busy:
            state = self.busy
        elif self.running:
            state = "运行中"
        else:
            state = "已完成" if self.finished else "已停止"
        if self.paused:
            planner = "暂停"
        elif self.querying_since is not None:
            planner = f"查询中 {time.monotonic() - self.querying_since:.1f}s"
        else:
            planner = "自动"
        elapsed = "--:--"
        if self.episode_started is not None:
            minutes, seconds = divmod(int(time.monotonic() - self.episode_started), 60)
            elapsed = f"{minutes:02d}:{seconds:02d}"
        latency = f"{self.last_latency:.2f}s" if self.last_latency is not None else "-"
        mode = " [planner-only]" if self.args.planner_only else ""
        return (f" 第{self.episode}轮 {state}{mode} │ 子任务 {self.label(self.session.task)} │ planner {planner} │ "
                f"用时 {elapsed} │ 延迟 {latency} │ 连续错误 {self.errors}\n {self.hint()}")

    def show_instructions(self) -> None:
        lines = [f"  [{i}] {t}" for i, t in enumerate(self.settings.instructions)]
        self.say("子任务列表:\n" + "\n".join(lines) + f"\n  {self.hint()}")

    # ── hardware ──

    async def start(self) -> None:
        a = self.args
        self.say(f"日志目录 {self.log_dir}" if self.log_dir else "未写日志文件（需要时加 --planner-log）")
        self.say(f"planner {a.planner_api_base} model={a.planner_model} 间隔 {self.settings.interval_s}s "
                 f"历史 {self.settings.history} 目标 '{self.session.goal}'")
        rr.set_rotate_right_wrist(a.rotate_right_wrist)
        self.say("右手相机画面旋转 180°：" + ("开（匹配未做 5.2 纠正的数据集，如 Box_280）" if a.rotate_right_wrist
                                          else "关（需要时加 --rotate-right-wrist）"))
        if a.planner_only:
            self.cameras = build_xtrainer_cameras(
                top_serial=a.camera_top_serial, left_wrist_serial=a.camera_left_wrist_serial,
                right_wrist_serial=a.camera_right_wrist_serial, width=a.camera_width, height=a.camera_height,
                fps=a.camera_fps, warmup_frames=a.camera_warmup_frames)
            for camera in self.cameras.values():
                await asyncio.to_thread(camera.connect)
            self.say("相机已连接（planner-only：不连机械臂和 Pi05）")
            return
        if a.log_control:
            path = a.control_log_path or (self.log_dir / "control.jsonl" if self.log_dir
                                          else rr._default_control_log_path())
            self.control_log = rr.ControlActionLog(path)
            self.say(f"控制轨迹 {path}")
        self.policy = rr.XTrainerWebSocketPolicyClient(f"http://{a.host}:{a.port}",
                                                       image_jpeg_quality=a.image_jpeg_quality)
        metadata = await self._connect_policy()
        self.reset_pose = rr._metadata_reset_pose(metadata)
        self.env = rr.build_environment(a)
        await asyncio.to_thread(self.env.reset)
        await asyncio.to_thread(self.env.enable_arms)
        self.cameras = self.env.cameras
        if self.reset_pose is not None:
            self.busy = RESETTING
            try:
                self.say("移动到复位姿态…")
                await asyncio.to_thread(self.env.smooth_reset, self.reset_pose)
            finally:
                self.busy = None
        self.say("机械臂已就绪")

    async def _connect_policy(self) -> dict:
        # Always a fresh socket: a request cancelled by "stop" leaves its reply in the old one,
        # which the next request would read as its own.
        await self.policy.close()
        metadata = rr._validate_server_metadata(await self.policy.connect())
        await self.policy.reset()
        return metadata

    async def shutdown(self) -> None:
        if self.action_task is not None and not self.action_task.done() and self.busy != RESETTING:
            self.action_task.cancel()
        await self.stop("退出", quiet=True)
        if self.env is not None:
            await asyncio.to_thread(self.env.close)
        elif self.cameras:
            for camera in self.cameras.values():
                camera.close()
        if self.policy is not None:
            await self.policy.close()
        if self.control_log is not None:
            self.control_log.close()
        if self.events is not None:
            self.events.close()

    # ── planner ──

    def _read_and_query(self) -> tuple[PlannerStep, dict]:
        with self._query_lock:
            images = rr.policy_images(read_camera_observations(self.cameras))
            obs = {f"observation.images.{name}": image for name, image in images.items()}
            return self.session.query(obs), obs

    async def query(self) -> tuple[PlannerStep, dict | None]:
        self.querying_since = time.monotonic()
        try:
            return await asyncio.to_thread(self._read_and_query)
        except Exception as e:  # noqa: BLE001 - a camera failure counts as a planner error
            return PlannerStep("error", self.session.task, self.session.task, None,
                               time.monotonic() - self.querying_since, f"{type(e).__name__}: {e}",
                               self.session.epoch), None
        finally:
            self.querying_since = None

    async def planner_loop(self) -> None:
        while True:
            await asyncio.sleep(0.05)
            if not self.running or self.paused or time.monotonic() < self.next_query_at:
                continue
            gen = self.gen
            step, obs = await self.query()
            if gen != self.gen or not self.running or self.paused:
                self.session.discard(step)
                self.record("query_discarded", kind=step.kind, task=step.task, reply=step.reply)
                self.say(f"[planner] 丢弃过时回复（{step.kind}）")
                continue
            await self.handle_step(step, obs)

    async def handle_step(self, step: PlannerStep, obs: dict | None) -> None:
        self.n_query += 1
        self.last_latency = step.latency_s
        self.next_query_at = time.monotonic() + self.settings.interval_s
        frame = None
        if obs is not None and self.log_dir is not None:
            frame = f"frames/e{self.episode:02d}_q{self.n_query:04d}.jpg"
            await asyncio.to_thread(save_jpeg, obs[self.settings.camera_key], self.log_dir / frame)
        self.record("query", query=self.n_query, kind=step.kind, task_before=step.task_before, task=step.task,
                    reply=step.reply, latency_s=round(step.latency_s, 3), error=step.error, frame=frame)
        reply = step.reply if isinstance(step.reply, dict) else {}
        head = f"[planner #{self.n_query} {step.latency_s:.2f}s]"
        if step.kind == "error":
            self.errors += 1
            limit = self.args.planner_max_errors
            self.say(f"{head} 出错（连续 {self.errors}{'/' + str(limit) if limit else ''}）: {step.error}")
            if limit and self.errors >= limit and self.running:
                await self.stop(f"planner 连续出错 {self.errors} 次")
            return
        self.errors = 0
        lines = [f"{head} 上一步: {reply.get('previous_command', '?')}"]
        if reply.get("scene"):
            lines.append(f"    画面: {reply['scene']}")
        if step.kind == "done":
            lines.append("    → done：任务完成")
        elif step.kind == "switch":
            lines.append(f"    → 切换 {self.label(step.task_before)}  ⇒  {self.label(step.task)}")
        else:
            lines.append(f"    → 保持 {self.label(step.task)}")
        self.say("\n".join(lines))
        if step.kind == "done":
            self.finished = True
            await self.stop("planner 判定完成")
            return
        self.session.apply(step, obs)
        if self.env is not None:
            self.env.task = self.session.task
        if step.kind == "switch" and self.control_log is not None:
            self.control_log.write("planner_task", task_before=step.task_before, task=step.task,
                                   query=self.n_query)

    # ── episode control ──

    async def control(self) -> None:
        a = self.args
        try:
            await rr.run_control_loop(
                self.policy, self.env, action_horizon=a.action_horizon, control_hz=a.control_hz,
                max_steps=a.max_steps, request_timeout_s=a.request_timeout,
                max_delta_per_step=a.max_delta_per_step, bin_gripper=a.bin_gripper, ema_enabled=not a.no_ema,
                joint_ema_alpha=a.joint_ema_alpha, gripper_ema_alpha=a.gripper_ema_alpha,
                gripper_ema_jump_threshold=a.gripper_ema_jump_threshold, control_log=self.control_log)
            self.say(f"控制循环结束：达到 --max-steps {a.max_steps}，机械臂停在当前位置")
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - the loop already held the pose in its finally
            UI.exception("控制循环出错，机械臂停在当前位置: %s", e)
        self.running = False
        self.gen += 1
        self.record("control_ended")

    async def go(self) -> None:
        if self.finished:
            self.new_episode()
        if self.paused and self.session.task == self.session.goal:
            self.say("planner 已暂停：先用数字指定子任务，或按 p 恢复 planner")
            return
        if not self.session.history and not self.paused:
            self.busy = "询问第一个子任务"
            gen = self.gen
            step, obs = await self.query()
            if gen != self.gen:
                self.session.discard(step)
                return
            await self.handle_step(step, obs)
            if step.kind == "done" or self.session.task == self.session.goal:
                self.say("没有拿到第一个子任务，未启动")
                return
        if self.env is not None:
            self.busy = "连接 Pi05"
            await self._connect_policy()
            self.env.task = self.session.task
        self.running = True
        if self.env is not None:
            self.control_task = asyncio.create_task(self.control())
        self.episode_started = self.episode_started or time.monotonic()
        self.next_query_at = time.monotonic() + self.settings.interval_s
        self.record("start", task=self.session.task)
        self.say(f"开始执行 {self.label(self.session.task)}")

    async def stop(self, reason: str, quiet: bool = False) -> None:
        self.gen += 1
        was_running, self.running = self.running, False
        task, self.control_task = self.control_task, None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if was_running:
            self.record("stop", reason=reason)
            if not quiet:
                self.say(f"已停止（{reason}）" + ("" if self.env is None else "，机械臂停在当前位置"))

    def new_episode(self) -> None:
        self.session.reset()
        self.episode += 1
        self.episode_started = None
        self.finished = False
        self.errors = 0
        self.gen += 1
        self.record("new_episode")

    async def reset(self) -> None:
        await self.stop("复位")
        if self.env is not None and self.reset_pose is not None:
            self.busy = RESETTING
            self.say("移动到复位姿态…（过程中不能用 s 打断，必要时用急停）")
            await asyncio.to_thread(self.env.smooth_reset, self.reset_pose)
        elif self.env is not None:
            self.say("Pi05 server 没有提供 reset_pose，只重置 planner")
        self.new_episode()
        self.say(f"第 {self.episode} 轮已就绪，按 g 开始")

    def set_task(self, index: int) -> None:
        task = self.settings.instructions[index]
        self.session.reset(task)  # history from before the takeover no longer describes the commands sent
        self.paused = True
        self.finished = False  # so "g" continues with this subtask instead of starting a new episode
        self.gen += 1
        if self.env is not None:
            self.env.task = task
        if self.control_log is not None:
            self.control_log.write("planner_task", task=task, source="operator")
        self.record("operator_task", task=task)
        self.say(f"人工指定 {self.label(task)}，planner 已暂停（p 恢复）")

    # ── commands ──

    def spawn(self, coro, label: str) -> None:
        if self.action_task is not None and not self.action_task.done():
            coro.close()
            self.say(f"正在{self.busy or '处理'}，稍等")
            return
        self.busy = label

        async def wrapped():
            try:
                await coro
            except asyncio.CancelledError:
                pass
            except Exception as e:  # noqa: BLE001
                UI.exception("%s失败: %s", label, e)
            finally:
                self.busy = None

        self.action_task = asyncio.create_task(wrapped())

    async def interrupt(self, reason: str) -> None:
        if self.busy == RESETTING:
            self.say("复位过程不能用 s 打断，必要时用急停")
        elif self.action_task is not None and not self.action_task.done():
            self.action_task.cancel()
            await asyncio.gather(self.action_task, return_exceptions=True)
            if not self.running:
                self.say(f"已取消（{reason}）")
        await self.stop(reason)

    async def command(self, line: str) -> bool:
        """Run one command; False means quit."""
        cmd = line.strip().lower()
        if not cmd:
            if not self.rich:  # no status bar: Enter prints the status
                self.say(self.status())
            return True
        self.record("command", command=cmd)
        if cmd in ("q", "quit", "exit"):
            return False
        if cmd in ("s", "stop"):
            await self.interrupt("手动停止")
        elif cmd in ("g", "go"):
            if self.running:
                self.say("已经在运行")
            else:
                self.spawn(self.go(), "启动中")
        elif cmd in ("r", "reset"):
            self.spawn(self.reset(), "复位")
        elif cmd in ("p", "pause"):
            self.paused = not self.paused
            self.gen += 1
            if not self.paused:
                self.next_query_at = 0.0
            self.say("planner 已暂停，Pi05 继续执行当前子任务" if self.paused else "planner 已恢复")
        elif cmd.isdigit() and int(cmd) < self.n_instr:
            self.set_task(int(cmd))
        elif cmd in ("h", "help", "?"):
            self.show_instructions()
        elif cmd in ("v", "verbose"):
            self.verbose = not self.verbose
            self.say(f"详细日志 {'开' if self.verbose else '关'}")
        else:
            self.say(f"未知命令 '{cmd}'。{self.hint()}")
        return True

    async def run(self) -> None:
        console = Console(self.status, self.args.plain)
        self.rich = console.rich
        with console:
            setup_logging(self.log_dir, lambda: self.verbose)
            planner_task = None
            try:
                await self.start()
                self.show_instructions()
                planner_task = asyncio.create_task(self.planner_loop())
                while True:
                    try:
                        line = await console.read()
                    except KeyboardInterrupt:
                        if self.running or (self.action_task is not None and not self.action_task.done()):
                            await self.interrupt("Ctrl+C")
                            continue
                        if time.monotonic() - self._last_ctrl_c < 2.0:
                            break
                        self._last_ctrl_c = time.monotonic()
                        self.say("再按一次 Ctrl+C 或输入 q 退出")
                        continue
                    except EOFError:
                        break
                    if not await self.command(line):
                        break
            finally:
                if planner_task is not None:
                    planner_task.cancel()
                    await asyncio.gather(planner_task, return_exceptions=True)
                await self.shutdown()
                self.say("已退出")


def save_jpeg(image: np.ndarray, path: Path) -> None:
    from PIL import Image

    Image.fromarray(image).save(path, quality=90)


UNSUPPORTED = (
    "run_real_planner.py does not support the left-arm tactile version: run_real.py now drives the left arm "
    "only (7-dim state, top + left_wrist cameras, optional GelSight) and this planner loop still expects the "
    "dual-arm robot. Use run_real.py; see doc/archive/tactile_integration.md, task 6."
)


def main() -> None:
    raise SystemExit(UNSUPPORTED)
    args = parse_args()
    try:
        asyncio.run(App(args).run())
    except KeyboardInterrupt:  # plain mode: Ctrl+C cancels the run; cleanup already happened
        pass


if __name__ == "__main__":
    main()
