"""Reset pose -> key -> preset -> J1-J5 lock -> key -> inference, and the operator stop."""
import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from deploy.xtrainer import start_pose as sp
from deploy.xtrainer.real.constants import XTRAINER_LEFT_RESET_POSE
from deploy.xtrainer.real.environment import XTrainerRealEnvironment
from deploy.xtrainer.websocket_policy_server import XTrainerWebSocketPolicyServer
from scripts.xtrainer import run_real
from scripts.xtrainer.serve_mock_policy import HoldCurrentMockPolicy

LOCK = np.float32([-1.5238250834874292, -0.4980383588896718, -0.7759617266372757, -0.3355539302089463,
                   1.531009364834121])


class Arm:
    def __init__(self, joints, noise=0.0, stuck=False):
        self.joints, self.noise, self.stuck = np.asarray(joints, np.float64), noise, stuck
        self.commands, self.disabled = [], False

    def read_joints(self):
        return self.joints + self.noise

    def move_joints(self, joints):
        self.commands.append(np.asarray(joints, np.float64))
        if not self.stuck:
            self.joints = self.commands[-1].copy()

    def enable(self):
        pass

    def disable(self):
        self.disabled = True


class Gripper:
    def __init__(self, value=1.0):
        self.value, self.writes = value, []

    def read(self):
        return self.value

    def write(self, value):
        self.writes.append(value)
        self.value = value


def camera(key):
    return SimpleNamespace(config=SimpleNamespace(observation_key=key),
                           read_rgb=lambda: np.zeros((48, 64, 3), np.uint8))


def make_environment(joints=XTRAINER_LEFT_RESET_POSE[:6], gripper=1.0, control_hz=200, **arm):
    return XTrainerRealEnvironment(
        left_arm=Arm(joints, **arm), left_gripper=Gripper(gripper), sleep_fn=lambda _: None,
        cameras={name: camera(f"observation.images.{name}") for name in ("top", "left_wrist")},
        task="t", control_hz=control_hz)


class Keys:
    """Confirms every prompt; ``stop_when`` is evaluated at each poll."""

    def __init__(self, stop_when=lambda: False):
        self.prompts, self.stop_when, self.closed = [], stop_when, False

    def start(self):
        pass

    def stop_requested(self):
        return bool(self.stop_when())

    async def confirm(self, message):
        self.prompts.append(message)
        if self.stop_requested():
            raise sp.OperatorStop("stop")

    def close(self):
        self.closed = True


def pose():
    return sp.StartPose.load(sp.DEFAULT_START_POSE)


def test_pose_file_and_j6_override(tmp_path):
    p = pose()
    np.testing.assert_allclose(p.joints[:5], LOCK, atol=1e-7)
    assert np.rad2deg(p.joints[5]) == pytest.approx(118.82) and p.gripper == pytest.approx(0.967)
    assert np.rad2deg(sp.StartPose.load(sp.DEFAULT_START_POSE, 100).joints[5]) == pytest.approx(100)
    data = json.loads(sp.DEFAULT_START_POSE.read_text(encoding="utf-8"))
    for bad in ({"start_gripper": 0.2}, {"preset_joints_rad": [0.0] * 5}):
        (tmp_path / "p.json").write_text(json.dumps({**data, **bad}))
        with pytest.raises(ValueError):
            sp.StartPose.load(tmp_path / "p.json")


async def no_wait(_):
    await asyncio.sleep(0)


def go(env, keys, speed=0.15):
    asyncio.run(sp.go_to_start(env, np.asarray(XTRAINER_LEFT_RESET_POSE), pose(), keys, speed=speed,
                               control_hz=21, sleep=no_wait))


def test_moves_are_slow_and_wait_for_the_operator():
    env, keys = make_environment(), Keys()
    env.reset()
    go(env, keys)
    commands = np.array(env.left_arm.commands)
    assert np.abs(np.diff(commands, axis=0)).max() <= 0.15 / 21 + 1e-6
    np.testing.assert_allclose(env.left_arm.joints, pose().joints, atol=1e-6)
    assert len(keys.prompts) == 2 and env.left_gripper.value == pytest.approx(0.967)
    # Starting at the reset pose there is no detour through the raised point.
    assert commands[:, 1].max() <= 1e-6


def test_away_from_reset_the_gripper_opens_first_then_the_arm_rises():
    start = pose().joints
    env = make_environment(start, gripper=0.0)
    env.reset()
    go(env, Keys())
    commands = np.array(env.left_arm.commands)
    np.testing.assert_allclose(commands[0], start, atol=1e-6)  # only the gripper moved
    assert env.left_gripper.writes[0] == 1.0
    assert np.abs(commands - pose().home_via).max(1).min() < 1e-6


def test_stop_during_the_move_holds_and_never_reaches_the_preset():
    env = make_environment()
    env.reset()
    keys = Keys(lambda: len(env.left_arm.commands) > 20)
    with pytest.raises(sp.OperatorStop):
        go(env, keys)
    assert len(env.left_arm.commands) == 22  # 21 steps, then one hold at the measured pose
    np.testing.assert_allclose(env.left_arm.commands[-1], env.left_arm.commands[-2], atol=1e-6)


def test_arm_that_does_not_follow_stops_the_move():
    env = make_environment(stuck=True)
    env.reset()
    with pytest.raises(RuntimeError, match="off the commanded path"):
        go(env, Keys())


def test_lock_overrides_actions_and_reports_exact_states():
    env = make_environment(np.r_[LOCK, 2.0], noise=0.002)
    env.reset()
    env.lock_joints(LOCK)
    state = env.get_observation()["observation.state"]
    assert state.dtype == np.float32 and np.array_equal(state[:5], LOCK)  # bit-exact, as in the training data
    assert state[5] == pytest.approx(2.002)
    applied = env.apply_action(np.r_[np.full(5, 9.0), 2.1, 0.4], pace=False)
    np.testing.assert_allclose(applied, np.r_[LOCK, 2.1, 0.4], atol=1e-6)
    np.testing.assert_allclose(env.left_arm.commands[-1][:5], LOCK, atol=1e-6)
    env.left_arm.joints[2] += 0.1
    with pytest.raises(RuntimeError, match="J3"):
        env.get_observation()
    env.hold()  # still possible, and keeps the measured pose instead of pushing back to the lock
    assert env.left_arm.commands[-1][2] == pytest.approx(LOCK[2] + 0.102, abs=1e-5)


def test_lock_is_refused_away_from_the_preset():
    env = make_environment()
    env.reset()
    with pytest.raises(RuntimeError, match="locked position"):
        env.lock_joints(LOCK)
    env.get_observation()  # not locked


def test_joint_step_limit_leaves_the_gripper_alone():
    out = run_real._rate_limit_action(np.r_[np.full(6, 1.0), 0.0], np.r_[np.zeros(6), 1.0], np.r_[np.full(6, 0.1), 0])
    np.testing.assert_allclose(out, np.r_[np.full(6, 0.1), 0.0])


class WanderingPolicy(HoldCurrentMockPolicy):
    """Moves every joint; only J6 and the gripper may reach the arm."""

    def __init__(self, delay=0.0, **kwargs):
        super().__init__(**kwargs)
        self.states, self.delay = [], delay

    def infer(self, payload):
        import time
        self.states.append(np.asarray(payload["state"]).copy())
        if len(self.states) > 1:
            time.sleep(self.delay)
        response = super().infer(payload)
        response["action"] = np.asarray(response["action"]) + np.float32([0.3] * 5 + [0.01, 0.0])
        return response


def run_client(env, keys, policy, *extra):
    async def main():
        server = XTrainerWebSocketPolicyServer(policy, port=0)
        await server.start()
        try:
            args = run_real.parse_args(["--host", "127.0.0.1", "--port", str(server.port), "--execute",
                                        "--max-steps", "40", "--action-horizon", "4", "--control-hz", "50",
                                        "--move-speed", "0.35", "--image-jpeg-quality", "0", *extra])
            await run_real.run(args, environment=env, keys=keys)
        finally:
            await server.stop()
    asyncio.run(main())


def mock(**kwargs):
    # tactile_window makes the mock advertise the reset pose, but this environment has no GelSight.
    policy = WanderingPolicy(chunk_size=4, **kwargs)
    metadata = policy.metadata()
    policy.metadata = lambda: {**metadata, "reset_pose": list(XTRAINER_LEFT_RESET_POSE)}
    return policy


def run_end(path):
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert records[-1]["event"] == "run_end"
    return records[-1]


def test_full_run_only_moves_j6_and_the_gripper(tmp_path):
    env, keys, policy = make_environment(control_hz=50, noise=0.001), Keys(), mock()
    run_client(env, keys, policy, "--log-control", "--control-log-path", str(tmp_path / "log.jsonl"))
    end = run_end(tmp_path / "log.jsonl")
    assert (end["reason"], end["steps"]) == ("max_steps", 40)
    assert len(keys.prompts) == 2 and keys.closed
    assert policy.states and all(np.array_equal(s[:5], LOCK) for s in policy.states)
    inference = np.array(env.left_arm.commands)[-41:-1]
    assert np.abs(inference[:, :5] - LOCK).max() < 1e-6 and np.ptp(inference[:, 5]) > 0
    assert env.left_arm.disabled


@pytest.mark.parametrize("delay", [0.0, 1.5])
def test_operator_stop_ends_the_run_and_leaves_the_gripper(delay, tmp_path):
    env, policy = make_environment(control_hz=50), mock(delay=delay)
    keys = Keys(lambda: len(policy.states) >= 2)
    run_client(env, keys, policy, "--log-control", "--control-log-path", str(tmp_path / "log.jsonl"))
    assert run_end(tmp_path / "log.jsonl")["reason"] == "operator_stop"
    assert len(policy.states) == 2  # stopped at, or while waiting for, the second response
    assert env.left_gripper.value == pytest.approx(0.967, abs=1e-3)
    assert env.left_arm.disabled and keys.closed


def test_a_failed_run_logs_its_error(tmp_path):
    env = make_environment(control_hz=50, stuck=True)
    with pytest.raises(RuntimeError):
        run_client(env, Keys(), mock(), "--log-control", "--control-log-path", str(tmp_path / "log.jsonl"))
    end = run_end(tmp_path / "log.jsonl")
    assert end["reason"] == "error" and "off the commanded path" in end["error"]


def test_key_presses():
    keys = sp.OperatorKeys()

    async def flow():
        keys.press("\n")  # pressed too early: must not confirm the next prompt
        waiting = asyncio.create_task(keys.confirm("go"))
        await asyncio.sleep(0.12)
        assert not waiting.done()
        keys.press("\n")
        await waiting
        keys.press(" ")
        assert keys.stop_requested()
        with pytest.raises(sp.OperatorStop):
            await keys.confirm("again")
    asyncio.run(flow())


def test_terminal_keys_and_restore():
    pty, termios = pytest.importorskip("pty"), pytest.importorskip("termios")
    import os
    import sys
    import time
    master, slave = pty.openpty()
    before = termios.tcgetattr(slave)
    original, sys.stdin = sys.stdin, os.fdopen(slave, "r")
    try:
        keys = sp.OperatorKeys()
        keys.start()
        os.write(master, b"q")  # no Enter needed
        deadline = time.monotonic() + 2
        while not keys.stop_requested() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert keys.stop_requested()
        keys.close()
        assert termios.tcgetattr(sys.stdin.fileno()) == before
    finally:
        sys.stdin.close()
        sys.stdin = original
        os.close(master)
