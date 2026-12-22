"""Stop head at run time (doc/pi05_stop_head.md 2.3): server stop_prob, time-window rule, mechanical stop."""
import argparse
import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from deploy.xtrainer import rtc_runner
from deploy.xtrainer.pi05_policy import CAMERAS, PI05XTrainerPolicy
from deploy.xtrainer.websocket_policy_server import XTrainerWebSocketPolicyServer
from scripts.xtrainer.serve_mock_policy import HoldCurrentMockPolicy


def test_stop_window_holds_by_observation_time():
    window = rtc_runner.StopWindow(0.8, 0.5)
    assert window.update(0.9, 10.0) == (False, 0.0)
    assert window.update(0.95, 10.3) == (False, pytest.approx(0.3))
    assert window.update(0.5, 10.4) == (False, 0.0)  # one low prediction resets the timer
    assert window.update(0.8, 10.6) == (False, 0.0)
    assert window.update(0.99, 11.1) == (True, pytest.approx(0.5))
    assert rtc_runner.StopWindow(0.5, 0.0).update(0.5, 3.0) == (True, 0.0)


@pytest.mark.parametrize("values", [(0, 0, None), (1.5, 0, None), (float("nan"), 0, None), (0.5, -1, None),
                                    (0.5, 0, 0), (0.5, 0, 2.0)])
def test_invalid_stop_config(values):
    with pytest.raises(ValueError):
        rtc_runner.validate_stop_config(*values)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    async def sleep(self, seconds):
        self.now += seconds
        await asyncio.sleep(0)


def run_runner(probabilities, *, rtc=False, stop_threshold=0.7, stop_hold_s=0.0, max_steps=40, horizon=4,
               rtc_request_every=None, stop_head=True, chunk=20):
    clock, sent, events, requests = Clock(), [], [], []

    class Environment:
        def get_observation(self):
            clock.now += 0.001
            return {"state": np.r_[np.zeros(6), 0.2]}

        def apply_action(self, action, *, pace):
            sent.append(np.asarray(action, dtype=np.float64).copy())
            return action

        def hold(self):
            events.append(("hold", {}))

    class Policy:
        metadata = {"policy": {"rtc_enabled": rtc, "chunk_size": chunk, "stop_head": stop_head}}

        async def infer(self, payload):
            await asyncio.sleep(0)
            index = len(requests)
            requests.append(clock.now)
            prefix = payload.get("prev_chunk_left_over")
            start = 0 if prefix is None else int(round(prefix[0, 0] * 100))
            actions = np.zeros((chunk, 7))
            actions[:, 0] = (start + np.arange(chunk)) / 100
            actions[:, 6] = 0.2
            response = {"action": actions, "model_action": actions}
            if stop_head:
                response["stop_prob"] = probabilities[min(index, len(probabilities) - 1)]
            return response

    class Log:
        def write(self, event, **fields):
            events.append((event, fields))

    result = asyncio.run(rtc_runner.execute_chunks(
        Policy(), Environment(), payload_fn=dict, extract_fn=lambda response, n: response["action"][:n],
        rate_limit_fn=lambda action, previous, limit: action, gripper_fn=None, state_key="state",
        action_horizon=horizon, control_hz=20, max_steps=max_steps, timeout=5, max_delta=0, log=Log(),
        clock=clock, sleep=clock.sleep, ema_enabled=False, stop_threshold=stop_threshold,
        stop_hold_s=stop_hold_s, rtc_request_every=rtc_request_every))
    return result, sent, events, requests


def test_sequential_stop_after_the_hold_window_then_release():
    # One request per 4 actions at 20 Hz: about 0.2 s apart; above the threshold from request 2 on.
    result, sent, events, requests = run_runner([0.1, 0.2, 0.9, 0.95, 0.99, 0.99, 0.99], stop_hold_s=0.35)
    checks = [fields for event, fields in events if event == "stop_check"]
    triggered = [i for i, c in enumerate(checks) if c["triggered"]]
    assert triggered and triggered[0] == len(checks) - 1  # the run ends on the first trigger
    first_high = checks[2]["observation_monotonic"]
    assert checks[-1]["observation_monotonic"] - first_high >= 0.35
    assert checks[-2]["held_s"] < 0.35 and checks[-1]["held_s"] == pytest.approx(checks[-1]["observation_monotonic"] - first_high)
    assert result["stopped"] and result["stop_prob"] == pytest.approx(checks[-1]["stop_prob"])
    assert result["steps"] < 40
    # Release: the joints hold the last target, the gripper rises in small steps to 1.
    release = [fields["applied_action"] for event, fields in events if event == "stop_release"]
    stop_event = next(fields for event, fields in events if event == "stop_triggered")
    joints = np.asarray(stop_event["held_target"])[:6]
    assert all(np.allclose(np.asarray(a)[:6], joints) for a in release)
    gripper = [a[6] for a in release]
    assert gripper[-1] == 1.0 and np.all(np.diff(gripper) > 0) and np.max(np.diff(gripper)) <= 0.05 + 1e-9
    assert events[-1][0] == "hold"


def test_logs_only_without_a_threshold_and_low_probabilities_never_stop():
    result, _, events, _ = run_runner([0.99], stop_threshold=None, max_steps=12)
    assert not result["stopped"] and result["steps"] == 12
    assert [f["stop_prob"] for e, f in events if e == "stop_check"] == [0.99, 0.99, 0.99]
    assert not any(e == "stop_triggered" for e, _ in events)
    result, _, _, _ = run_runner([0.69], max_steps=12)
    assert not result["stopped"]


def test_server_without_stop_head_is_unchanged_and_rejects_a_threshold():
    result, _, events, _ = run_runner([0.0], stop_head=False, stop_threshold=None, max_steps=8)
    assert result == {"steps": 8, "stopped": False, "stop_prob": None}
    assert not any(e.startswith("stop") for e, _ in events)
    with pytest.raises(ValueError, match="stop head"):
        run_runner([0.0], stop_head=False, stop_threshold=0.5)


@pytest.mark.parametrize("bad", [None, float("nan"), 1.5, True])
def test_invalid_stop_prob_fails_the_run(bad):
    with pytest.raises(ValueError, match="stop_prob"):
        run_runner([bad], stop_threshold=None)


def test_rtc_request_every_shortens_the_request_interval_and_stops():
    _, _, _, default_requests = run_runner([0.0], rtc=True, stop_threshold=None, max_steps=60, chunk=30)
    _, sent, events, early_requests = run_runner([0.0], rtc=True, stop_threshold=None, max_steps=60, chunk=30,
                                                 rtc_request_every=5)
    assert len(early_requests) > len(default_requests) + 3
    # The executed sequence still follows the RTC prefix (one action per step, no skips).
    executed = [round(a[0] * 100) for a in sent]
    assert executed == list(range(len(executed)))
    result, _, events, _ = run_runner([0.0, 0.0, 0.0, 0.9], rtc=True, max_steps=60, chunk=30, rtc_request_every=5)
    assert result["stopped"] and sum(e == "stop_check" for e, _ in events) == 4


# ---------------------------------------------------------------- server adapter


def adapter(stop_head=True, tasks=("Tighten the cup lid.",)):
    policy = PI05XTrainerPolicy.__new__(PI05XTrainerPolicy)
    policy.actions_per_chunk, policy.tactile_window, policy.tactile_points = 5, 0, 0
    policy.stop_head = stop_head
    policy.stop_token_ids = [6551, 7282] if stop_head else None
    policy.train_tasks = list(tasks) if tasks else None
    return policy


def payload(task="Tighten the cup lid."):
    return {"state": np.zeros(7, np.float32), "task": task,
            "images": {name: np.zeros((8, 10, 3), np.uint8) for name in CAMERAS}}


def test_adapter_returns_stop_prob_and_metadata():
    import torch

    policy = adapter()
    policy.preprocessor = lambda batch: batch
    policy.postprocessor = lambda actions: actions
    policy.policy = SimpleNamespace(
        predict_action_chunk_with_stop=lambda batch: (torch.zeros(1, 50, 7), torch.tensor([0.25])),
        predict_action_chunk=lambda batch: pytest.fail("the stop head path must be used"))
    result = policy.infer(payload())
    assert result["stop_prob"] == 0.25 and isinstance(result["stop_prob"], float)
    metadata = policy.metadata()
    assert (metadata["stop_head"], metadata["stop_token_ids"], metadata["train_tasks"]) == (
        True, [6551, 7282], ["Tighten the cup lid."])
    policy.policy.predict_action_chunk_with_stop = lambda batch: (torch.zeros(1, 50, 7), torch.tensor([float("nan")]))
    with pytest.raises(ValueError, match="stop_prob"):
        policy.infer(payload())

    plain = adapter(stop_head=False, tasks=None)
    plain.preprocessor, plain.postprocessor = policy.preprocessor, policy.postprocessor
    plain.policy = SimpleNamespace(predict_action_chunk=lambda batch: torch.zeros(1, 50, 7))
    assert "stop_prob" not in plain.infer(payload())
    assert plain.metadata()["stop_head"] is False


def test_training_tasks_come_from_the_recorded_dataset(tmp_path):
    pd = pytest.importorskip("pandas")
    (tmp_path / "ds/meta").mkdir(parents=True)
    pd.DataFrame({"task_index": [0]}, index=pd.Index(["Tighten the cup lid."], name="task")).to_parquet(
        tmp_path / "ds/meta/tasks.parquet")
    (tmp_path / "ckpt").mkdir()
    assert PI05XTrainerPolicy.load_train_tasks(tmp_path / "ckpt") is None
    (tmp_path / "ckpt/train_config.json").write_text(json.dumps({"dataset": {"root": str(tmp_path / "ds")}}))
    assert PI05XTrainerPolicy.load_train_tasks(tmp_path / "ckpt") == ["Tighten the cup lid."]
    (tmp_path / "ckpt/train_config.json").write_text(json.dumps({"dataset": {"root": str(tmp_path / "gone")}}))
    assert PI05XTrainerPolicy.load_train_tasks(tmp_path / "ckpt") is None


# ---------------------------------------------------------------- run_real


def test_client_checks_flags_and_task():
    from scripts.xtrainer import run_real

    def args(*extra):
        return run_real.parse_args(["--host", "h", "--task", "Tighten the cup lid.", *extra])

    stop_meta = {"stop_head": True, "train_tasks": ["Tighten the cup lid."]}
    run_real.check_stop_head(stop_meta, args("--stop-threshold", "0.6"))
    run_real.check_stop_head({"stop_head": False}, args())
    with pytest.raises(RuntimeError, match="no stop head"):
        run_real.check_stop_head({"stop_head": False}, args("--stop-threshold", "0.6"))
    wrong = run_real.parse_args(["--host", "h", "--stop-threshold", "0.6"])  # default task text
    with pytest.raises(RuntimeError, match="exactly"):
        run_real.check_stop_head(stop_meta, wrong)
    run_real.check_stop_head({"stop_head": True, "train_tasks": None}, wrong)  # unknown: warning only
    with pytest.raises(ValueError, match="stop_threshold"):
        run_real._validate_args(args("--stop-threshold", "1.5"))
    with pytest.raises(ValueError, match="rtc_request_every"):
        run_real._validate_args(args("--rtc-request-every", "0"))


def test_stop_head_loop_against_mock_server():
    """run_real.run with the real environment class (mock hardware) and a stop-head mock server."""
    from deploy.xtrainer.real.environment import XTrainerRealEnvironment
    from scripts.xtrainer import run_real

    class Arm:
        def __init__(self):
            self.joints, self.commands = np.full(6, 0.1, np.float32), []

        def read_joints(self):
            return self.joints.copy()

        def move_joints(self, joints):
            self.commands.append(np.asarray(joints))
            self.joints = np.asarray(joints, np.float32)

        def enable(self):
            pass

    class Gripper:
        def __init__(self):
            self.value, self.writes = 0.3, []

        def read(self):
            return self.value

        def write(self, value):
            self.writes.append(value)
            self.value = value

    class Camera:
        def __init__(self, key):
            self.config = SimpleNamespace(observation_key=key)

        def read_rgb(self):
            return np.zeros((48, 64, 3), np.uint8)

    environment = XTrainerRealEnvironment(
        left_arm=Arm(), left_gripper=Gripper(),
        cameras={name: Camera(f"observation.images.{name}") for name in CAMERAS},
        task="Tighten the cup lid.", control_hz=200)

    async def run():
        mock = HoldCurrentMockPolicy(chunk_size=4, stop_after=3, train_task="Tighten the cup lid.")
        server = XTrainerWebSocketPolicyServer(mock, port=0)
        await server.start()
        try:
            args = run_real.parse_args(["--host", "127.0.0.1", "--port", str(server.port), "--execute",
                                        "--max-steps", "200", "--action-horizon", "4", "--control-hz", "200",
                                        "--image-jpeg-quality", "0", "--task", "Tighten the cup lid.",
                                        "--stop-threshold", "0.5", "--stop-hold-s", "0", "--no-start-pose"])
            await run_real.run(args, environment=environment)
        finally:
            await server.stop()
        return mock

    mock = asyncio.run(run())
    assert mock.requests == 4  # three low predictions, the fourth stops the run (no more requests)
    arm, gripper = environment.left_arm, environment.left_gripper
    assert len(arm.commands) < 200
    assert gripper.value == pytest.approx(1.0) and max(gripper.writes) == pytest.approx(1.0)
    np.testing.assert_allclose(arm.joints, 0.1, atol=1e-6)  # the arm held while the gripper opened


def test_mock_stop_simulation_resets_per_episode():
    mock = HoldCurrentMockPolicy(chunk_size=2, stop_after=1)
    assert mock.metadata()["stop_head"] is True
    assert [mock.infer(payload())["stop_prob"] for _ in range(3)] == [0.0, 1.0, 1.0]
    mock.reset()
    assert mock.infer(payload())["stop_prob"] == 0.0
    assert "stop_prob" not in HoldCurrentMockPolicy(chunk_size=2).infer(payload())
    assert HoldCurrentMockPolicy(chunk_size=2).metadata()["stop_head"] is False
