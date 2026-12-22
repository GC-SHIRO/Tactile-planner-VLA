"""RTC prefix alignment under slow observation acquisition."""
import asyncio

import numpy as np
import pytest

# Load the hardware-free runner without importing optional camera dependencies.
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "rtc_runner_under_test", Path(__file__).resolve().parents[2] / "deploy/xtrainer/rtc_runner.py"
)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
execute_chunks = _module.execute_chunks


@pytest.mark.parametrize("observation_delay", [0.0, 0.12])
@pytest.mark.parametrize("ema_enabled", [False, True])
def test_rtc_switch_preserves_action_sequence_when_control_ticks_overrun(observation_delay, ema_enabled):
    async def scenario():
        now = [0.0]
        sent = []
        events = []
        switches = []

        class Environment:
            def get_observation(self):
                now[0] += observation_delay
                return {"state": np.zeros(7)}

            def apply_action(self, action, *, pace):
                sent.append(np.asarray(action).copy())
                now[0] += 0.005
                return action

        class Policy:
            metadata = {"policy": {"rtc_enabled": True, "chunk_size": 50}}

            async def infer(self, payload):
                # Allow execution to proceed while this prediction is pending.
                for _ in range(3):
                    await asyncio.sleep(0)
                prefix = payload.get("prev_chunk_left_over")
                start = 0 if prefix is None else int(prefix[0, 0])
                actions = np.repeat(np.arange(start, start + 50)[:, None], 7, axis=1)
                return {"action": actions, "model_action": actions}

        class Log:
            def write(self, event, **fields):
                {"control_step": events, "rtc_switch": switches}.get(event, []).append(fields)

        async def sleep(seconds):
            now[0] += seconds
            await asyncio.sleep(0)

        await execute_chunks(
            Policy(), Environment(), payload_fn=lambda obs: dict(obs),
            extract_fn=lambda result, horizon: result["action"][:horizon],
            rate_limit_fn=lambda action, previous, limit: action,
            gripper_fn=None, state_key="state", action_horizon=50,
            control_hz=30, max_steps=100, timeout=5, max_delta=0, ema_enabled=ema_enabled,
            log=Log(), clock=lambda: now[0], sleep=sleep,
        )
        # Exclude the final cleanup hold. Predictions reproduce the prefix
        # exactly, so any missing value is a client-side alignment error.
        expected = np.arange(100, dtype=float)
        if ema_enabled:
            for index in range(1, len(expected)):
                expected[index] = expected[index - 1] + 0.25 * (index - expected[index - 1])
        np.testing.assert_allclose(np.asarray(sent[:100])[:, 0], expected)
        np.testing.assert_array_equal(np.asarray([e["queued_action"] for e in events])[:, 0], np.arange(100))
        assert len(events) == 100
        assert switches
        assert all(event["revised_next_target_delta_rad"] == 0 for event in switches)
        assert events[0]["send_interval_ms"] is None
        assert all(event["apply_action_ms"] >= 0 for event in events)
        if observation_delay:
            assert max(event["send_interval_ms"] or 0 for event in events) > 100

    asyncio.run(scenario())


@pytest.mark.parametrize("ema_enabled", [False, True])
@pytest.mark.parametrize("binary_gripper", [False, True])
def test_ema_uses_applied_target_and_preserves_binary_gripper(ema_enabled, binary_gripper):
    async def scenario():
        initial = np.full(7, 0.2)  # left arm: joints 0-5, gripper 6
        raw = np.full((3, 7), 1.0)
        raw[1, :6] = -1.0
        raw[:, 6] = [0.4, 0.9, 0.8]
        sent, events = [], []

        class Environment:
            def get_observation(self):
                return {"state": initial.copy()}

            def apply_action(self, action, *, pace):
                applied = np.clip(action, -0.3, 0.3)
                sent.append(applied.copy())
                return applied

        class Policy:
            async def infer(self, payload):
                return {"action": raw}

        class Log:
            def write(self, event, **fields):
                if event == "control_step":
                    events.append(fields)

        def binary(action, previous):
            result = action.copy()
            result[[6]] = 0.1
            return result

        await execute_chunks(
            Policy(), Environment(), payload_fn=dict,
            extract_fn=lambda result, horizon: result["action"],
            rate_limit_fn=lambda action, previous, limit: action,
            gripper_fn=binary if binary_gripper else None, state_key="state",
            action_horizon=3, control_hz=33, max_steps=3, timeout=5, max_delta=0,
            log=Log(), clock=lambda: 0, sleep=asyncio.sleep, ema_enabled=ema_enabled,
        )
        filtered = np.array([event["filtered_action"] for event in events])
        joints = np.r_[0:6]
        if ema_enabled:
            # Step 1 starts from hardware-clamped 0.3, not the previous EMA target 0.4.
            np.testing.assert_allclose(filtered[:, joints], np.repeat([[0.4], [-0.025], [0.23125]], 6, axis=1))
        else:
            np.testing.assert_array_equal(filtered[:, joints], raw[:, joints])
        if binary_gripper:
            np.testing.assert_allclose(filtered[:, 6], 0.1)
        elif ema_enabled:
            np.testing.assert_allclose(filtered[:, 6], [0.3, 0.9, 0.8])
            assert events[0]["gripper_ema_jump"] == [False]
            assert events[1]["gripper_ema_jump"] == [True]
        else:
            np.testing.assert_array_equal(filtered[:, 6], raw[:, 6])
        np.testing.assert_array_equal(raw[:, 0], [1, -1, 1])

    asyncio.run(scenario())


@pytest.mark.parametrize("values", [(0, 0.5, 0.4), (1.1, 0.5, 0.4),
                                     (0.25, float("nan"), 0.4), (0.25, 0.5, -1),
                                     (0.25, 0.5, float("inf"))])
def test_invalid_ema_parameters(values):
    with pytest.raises(ValueError):
        _module.validate_ema_config(*values)


def test_stop_holds_the_measured_state_without_reading_sensors():
    """After the last action, the runner holds through environment.hold(), not get_observation()."""
    calls = []

    class Environment:
        def get_observation(self):
            calls.append("observation")
            return {"state": np.zeros(7)}

        def apply_action(self, action, *, pace):
            calls.append("action")
            return np.asarray(action)

        def hold(self):
            calls.append("hold")

    class Policy:
        async def infer(self, payload):
            return {"action": np.zeros((2, 7))}

    asyncio.run(execute_chunks(
        Policy(), Environment(), payload_fn=dict, extract_fn=lambda result, horizon: result["action"],
        rate_limit_fn=lambda action, previous, limit: action, gripper_fn=None, state_key="state",
        action_horizon=2, control_hz=100, max_steps=2, timeout=5, max_delta=0, log=None,
        clock=lambda: 0, sleep=asyncio.sleep))
    assert calls == ["observation", "action", "action", "hold"]


def test_observations_do_not_delay_the_action_sends():
    """Robot log of 2026-12-22: observing before the send made every 9th action 15 ms late."""
    now, sends, switches = [0.0], [], []

    class Environment:
        def get_observation(self):
            now[0] += 0.018
            return {"state": np.zeros(7)}

        def get_observation_after_action(self):
            assert sends and now[0] - sends[-1] == pytest.approx(0.02)  # directly after the action went out
            return self.get_observation()

        def apply_action(self, action, *, pace):
            sends.append(now[0])
            now[0] += 0.02
            return action

    class Policy:
        metadata = {"policy": {"rtc_enabled": True, "chunk_size": 50}}
        last_infer_timing_ms = {"server": 225.0}

        async def infer(self, payload):
            for _ in range(7):  # about seven control steps
                await asyncio.sleep(0)
            return {"action": np.zeros((50, 7)), "model_action": np.zeros((50, 7))}

    class Log:
        def write(self, event, **fields):
            if event == "rtc_switch":
                switches.append(fields)

    async def sleep(seconds):
        now[0] += seconds
        await asyncio.sleep(0)

    asyncio.run(execute_chunks(
        Policy(), Environment(), payload_fn=dict, extract_fn=lambda result, horizon: result["action"][:horizon],
        rate_limit_fn=lambda action, previous, limit: action, gripper_fn=None, state_key="state",
        action_horizon=50, control_hz=21, max_steps=80, timeout=5, max_delta=0, log=Log(),
        clock=lambda: now[0], sleep=sleep, rtc_request_every=2))
    assert len(switches) > 5 and len(sends) == 80 + 1  # plus the final hold, which this fake also sends
    np.testing.assert_allclose(np.diff(sends[:80]), 1 / 21, atol=1e-9)
    assert switches[0]["inference_ms"] == {"server": 225.0} and switches[0]["observation_ms"] == pytest.approx(18)


def test_served_rtc_guidance_outlasts_the_robot_delay():
    yaml = pytest.importorskip("yaml")
    config = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs/xtrainer/deploy.yaml").read_text("utf-8"))
    assert config["policy"]["rtc"]["execution_horizon"] >= 9 + 5  # measured delay argument plus a fade
