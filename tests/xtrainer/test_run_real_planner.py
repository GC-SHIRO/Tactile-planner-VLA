"""run_real_planner.py session logic with a scripted VLM, fake cameras and a fake robot (no hardware, no server)."""

import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "xtrainer"))

import run_real_planner as rp  # noqa: E402

INSTR = rp.load_settings(rp.DEFAULT_PROMPT).instructions


def reply(previous: str, instruction: str) -> dict:
    return {"scene": "a box on the table", "previous_command": previous, "instruction": instruction}


class ScriptedClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def generate_json(self, batch):
        self.calls += 1
        r = self.replies.pop(0) if self.replies else reply("in progress", INSTR[0])
        if isinstance(r, Exception):
            raise r
        return [r]


class FakeCamera:
    def __init__(self, key):
        self.config = SimpleNamespace(observation_key=key)

    def read_rgb(self):
        return np.zeros((480, 640, 3), np.uint8)

    def close(self):
        pass


def cameras():
    return {n: FakeCamera(f"observation.images.{n}") for n in ("top", "left_wrist", "right_wrist")}


def make_app(tmp_path, monkeypatch, replies, argv=("--planner-only",)):
    client = ScriptedClient(replies)
    real = rp.make_planner
    monkeypatch.setattr(rp, "make_planner", lambda settings, **kw: real(settings, client=client, **kw))
    app = rp.App(rp.parse_args([*argv, "--planner-log-dir", str(tmp_path)]))
    app.settings.interval_s = 0.01
    app.cameras = cameras()
    return app, client


async def until(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        await asyncio.sleep(0.01)


async def with_loop(app, body):
    loop = asyncio.create_task(app.planner_loop())
    try:
        await body()
    finally:
        loop.cancel()
        await asyncio.gather(loop, return_exceptions=True)
        await app.stop("test", quiet=True)
        if app.events is not None:
            app.events.close()


def test_file_logging_is_opt_in(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "DEFAULT_LOG_ROOT", tmp_path / "default")
    app = rp.App(rp.parse_args(["--planner-only"]))
    assert app.log_dir is None and app.events is None and app.planner.config.log_path is None
    assert not (tmp_path / "default").exists()
    app = rp.App(rp.parse_args(["--planner-only", "--planner-log"]))
    assert app.log_dir.parent == tmp_path / "default" and (app.log_dir / "frames").is_dir()
    app.events.close()


def test_episode_switch_hold_done(tmp_path, monkeypatch):
    app, _ = make_app(tmp_path, monkeypatch, [
        reply("none", INSTR[0]), reply("in progress", INSTR[0]), reply("completed", INSTR[1]),
        reply("completed", "done")])

    async def body():
        await app.go()
        assert app.running and app.session.task == INSTR[0]
        await until(lambda: app.finished)

    asyncio.run(with_loop(app, body))
    assert not app.running
    assert [task for _, task in app.session.history] == [INSTR[0], INSTR[0], INSTR[1]]
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["kind"] for e in events if e["event"] == "query"] == ["switch", "hold", "switch", "done"]
    assert len(list((tmp_path / "frames").iterdir())) == 4


def test_consecutive_errors_stop(tmp_path, monkeypatch):
    app, _ = make_app(tmp_path, monkeypatch, [reply("none", INSTR[0]), *[RuntimeError("vlm down")] * 3])

    async def body():
        await app.go()
        await until(lambda: not app.running)

    asyncio.run(with_loop(app, body))
    assert app.errors == 3 and app.session.task == INSTR[0]


def test_no_first_subtask_does_not_start(tmp_path, monkeypatch):
    app, _ = make_app(tmp_path, monkeypatch, [RuntimeError("vlm down")])
    asyncio.run(app.go())
    assert not app.running and app.session.task == app.session.goal


def test_discarded_reply_keeps_assessments_aligned(tmp_path, monkeypatch):
    app, _ = make_app(tmp_path, monkeypatch, [reply("none", INSTR[0]), reply("completed", INSTR[1])])

    async def body():
        await app.go()
        step, _ = await app.query()  # arrives after an intervention: dropped
        app.session.discard(step)
        await app.stop("test", quiet=True)

    asyncio.run(body())
    assert len(app.planner._assessments) == len(app.session.history) == 1
    assert app.session.task == INSTR[0]


def test_manual_subtask_pauses_and_skips_first_query(tmp_path, monkeypatch):
    app, client = make_app(tmp_path, monkeypatch, [])
    app.set_task(2)
    assert app.paused and app.session.task == INSTR[2] and not app.session.history
    asyncio.run(app.go())
    assert app.running and client.calls == 0


class FakePolicy:
    def __init__(self):
        self.connects = self.resets = 0

    async def connect(self):
        self.connects += 1
        return {}

    async def reset(self):
        self.resets += 1

    async def close(self):
        pass


def test_robot_task_follows_planner_and_reconnects(tmp_path, monkeypatch):
    app, _ = make_app(tmp_path, monkeypatch,
                      [reply("none", INSTR[0]), reply("completed", INSTR[1])],
                      argv=("--host", "localhost", "--execute"))
    seen = []

    async def fake_loop(policy, env, **kw):
        while True:
            seen.append(env.task)
            await asyncio.sleep(0.005)

    monkeypatch.setattr(rp.rr, "run_control_loop", fake_loop)
    monkeypatch.setattr(rp.rr, "_validate_server_metadata", lambda m: m)
    app.env = SimpleNamespace(task="unset", cameras=app.cameras)
    app.policy = FakePolicy()

    async def body():
        await app.go()
        await until(lambda: app.session.task == INSTR[1] and seen and seen[-1] == INSTR[1])
        await app.stop("test")
        assert app.control_task is None and not app.running
        await app.go()  # continue: no new first query, fresh socket
        assert app.running

    asyncio.run(with_loop(app, body))
    assert seen[0] == INSTR[0]
    assert app.policy.connects == 2 and app.policy.resets == 2


def test_entry_refuses_the_left_arm_version(monkeypatch):
    import pytest

    monkeypatch.setattr(sys, "argv", ["run_real_planner.py", "--planner-only"])
    with pytest.raises(SystemExit, match="left-arm tactile version"):
        rp.main()
