"""X-Trainer Pi05 integration contracts; no GPU or hardware required."""
import argparse
import asyncio
import json
import pickle
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from deploy.xtrainer.pi05_policy import CAMERAS, PI05XTrainerPolicy
from deploy.xtrainer.websocket_client_policy import XTrainerWebSocketPolicyClient
from deploy.xtrainer.websocket_policy_server import XTrainerWebSocketPolicyServer
from scripts.xtrainer import convert_raw_to_lerobot as convert
from scripts.xtrainer.run_real import _validate_server_metadata
from scripts.xtrainer.serve_mock_policy import HoldCurrentMockPolicy
from scripts.xtrainer.train_pi05 import JOINT_NAMES, build_command


def payload(tactile_window=0):
    observation = {"state": np.zeros(7, dtype=np.float32), "task": "pick up the object",
                   "images": {name: np.zeros((8, 10, 3), dtype=np.uint8) for name in CAMERAS}}
    if tactile_window:
        observation["tactile"] = {"gelsight": np.zeros((tactile_window, 63, 3), dtype=np.float32)}
    return observation


def adapter_without_model(actions_per_chunk=5, tactile_window=0):
    adapter = PI05XTrainerPolicy.__new__(PI05XTrainerPolicy)
    adapter.actions_per_chunk = actions_per_chunk
    adapter.tactile_window = tactile_window
    adapter.tactile_points = 63 if tactile_window else 0
    return adapter


def config():
    return SimpleNamespace(chunk_size=50, max_state_dim=32,
        input_features={"observation.state": SimpleNamespace(shape=(7,))},
        output_features={"action": SimpleNamespace(shape=(7,))},
        image_features={f"observation.images.{name}": None for name in CAMERAS},
        use_visual_memory=False, use_proprioceptive_memory=False, rtc_config=None, use_tactile=False)


def test_left_arm_camera_contract():
    assert CAMERAS == ("top", "left_wrist")


def test_checkpoint_contract():
    cfg = config()
    PI05XTrainerPolicy.validate_config(cfg, 32)
    for count in (0, -1, 51):
        with pytest.raises(ValueError):
            PI05XTrainerPolicy.validate_config(cfg, count)
    cfg.use_visual_memory = True
    with pytest.raises(ValueError):
        PI05XTrainerPolicy.validate_config(cfg, 32)
    cfg.use_visual_memory = False
    cfg.use_tactile = True  # touch checkpoint without the tactile input feature
    with pytest.raises(ValueError, match="tactile"):
        PI05XTrainerPolicy.validate_config(cfg, 32)
    cfg.input_features["observation.tactile.gelsight"] = SimpleNamespace(shape=(63, 3))
    PI05XTrainerPolicy.validate_config(cfg, 32)
    for key, shape in (("action", (14,)), ("action", (32,))):
        cfg.output_features[key].shape = shape
        with pytest.raises(ValueError):
            PI05XTrainerPolicy.validate_config(cfg, 32)
    cfg.output_features["action"].shape = (7,)
    cfg.input_features["observation.state"].shape = (14,)
    with pytest.raises(ValueError):
        PI05XTrainerPolicy.validate_config(cfg, 32)
    cfg.input_features["observation.state"].shape = (7,)
    cfg.image_features["observation.images.right_wrist"] = None
    with pytest.raises(ValueError, match="camera"):
        PI05XTrainerPolicy.validate_config(cfg, 32)


@pytest.mark.parametrize("ema_args, expected_ema", [
    ([], (True, 0.25, 0.5, 0.4)),
    (["--no-ema", "--joint-ema-alpha", "0.3", "--gripper-ema-alpha", "0.6",
      "--gripper-ema-jump-threshold", "0.7"], (False, 0.3, 0.6, 0.7)),
])
def test_pi05_startup_resets_before_inference(monkeypatch, ema_args, expected_ema):
    from deploy.xtrainer.real.constants import XTRAINER_LEFT_RESET_POSE, XTRAINER_RESET_POSE
    from scripts.xtrainer import run_real

    adapter = adapter_without_model(50)
    metadata = adapter.metadata()
    assert metadata["reset_pose"] == list(XTRAINER_LEFT_RESET_POSE) == list(XTRAINER_RESET_POSE[:7])
    assert metadata["action_dim"] == metadata["state_dim"] == 7 and metadata["tactile"] is None
    events = []

    async def connect():
        return {"protocol": "xtrainer.websocket.msgpack",
                "protocol_version": run_real.PROTOCOL_VERSION,
                "schema_version": run_real.SCHEMA_VERSION, "policy": metadata}

    async def reset():
        events.append("policy_reset")

    async def close():
        events.append("policy_close")

    async def loop(*args, **kwargs):
        assert (kwargs["ema_enabled"], kwargs["joint_ema_alpha"], kwargs["gripper_ema_alpha"],
                kwargs["gripper_ema_jump_threshold"]) == expected_ema
        events.append("inference")

    def smooth_reset(pose):
        np.testing.assert_array_equal(pose, XTRAINER_LEFT_RESET_POSE)
        events.append("pose_reset")

    environment = SimpleNamespace(
        reset=lambda: events.append("connect_hardware"),
        enable_arms=lambda: events.append("enable"),
        smooth_reset=smooth_reset, close=lambda: events.append("hardware_close"))
    policy = SimpleNamespace(connect=connect, reset=reset, close=close)
    monkeypatch.setattr(run_real, "run_control_loop", loop)
    args = run_real.parse_args(["--host", "localhost", "--execute", "--no-start-pose", *ema_args])
    asyncio.run(run_real.run(args, policy=policy, environment=environment))
    assert events == ["connect_hardware", "enable", "pose_reset", "policy_reset",
                      "inference", "hardware_close", "policy_close"]
    events.clear()
    args.execute = False
    with pytest.raises(RuntimeError, match="motion is disabled"):
        asyncio.run(run_real.run(args, policy=policy, environment=environment))
    assert events == []


@pytest.mark.parametrize("field,value", [("state", np.zeros(6)), ("state", np.zeros(14)), ("state", np.full(7, np.nan)),
                                        ("task", ""), ("images", {}),
                                        ("images", {name: np.zeros((8, 10, 3), np.uint8)
                                                    for name in ("top", "left_wrist", "right_wrist")}),
                                        ("tactile", {"gelsight": np.zeros((16, 63, 3), np.float32)})])
def test_reject_bad_observations(field, value):
    observation = payload()
    observation[field] = value
    with pytest.raises(ValueError):
        adapter_without_model().validate_payload(observation)


@pytest.mark.parametrize("problem", ["missing", "window", "points", "dtype", "nan", "extra_key"])
def test_touch_checkpoint_rejects_bad_tactile(problem):
    adapter = adapter_without_model(tactile_window=16)
    observation = payload(16)
    adapter.validate_payload(observation)
    values = observation["tactile"]["gelsight"]
    if problem == "missing":
        observation.pop("tactile")
    elif problem == "window":
        observation["tactile"]["gelsight"] = values[:15]
    elif problem == "points":
        observation["tactile"]["gelsight"] = values[:, :62]
    elif problem == "dtype":
        observation["tactile"]["gelsight"] = values.astype(np.float64)
    elif problem == "nan":
        values[3, 5, 2] = np.nan
    elif problem == "extra_key":
        observation["tactile"]["gel2"] = values
    with pytest.raises(ValueError, match="tactile"):
        adapter.validate_payload(observation)


def test_touch_checkpoint_passes_the_window_to_the_policy():
    import torch

    adapter = adapter_without_model(tactile_window=16)
    observation = payload(16)
    observation["tactile"]["gelsight"][-1, 0] = [0.1, -0.2, 7.0]
    seen = {}

    def preprocess(batch):
        seen["tactile"] = batch["observation.tactile.gelsight"]
        return batch

    adapter.preprocessor = preprocess
    adapter.postprocessor = lambda actions: actions
    adapter.policy = SimpleNamespace(predict_action_chunk=lambda _: torch.zeros(1, 50, 7))
    adapter.infer(observation)
    assert seen["tactile"].shape == (16, 63, 3) and seen["tactile"].dtype == torch.float32
    torch.testing.assert_close(seen["tactile"][-1, 0], torch.tensor([0.1, -0.2, 7.0]))
    metadata = adapter.metadata()
    assert metadata["tactile"] == {"key": "gelsight", "window": 16, "points": 63,
                                   "channels": ["dx_mm", "dy_mm", "Z"]}


def test_adapter_preprocess_predict_postprocess():
    import torch
    adapter = adapter_without_model(5)
    def preprocess(batch):
        assert batch["observation.images.top"].shape == (3, 8, 10)
        assert batch["observation.images.top"].max() == 1
        assert batch["observation.state"].shape == (7,)
        assert "observation.tactile.gelsight" not in batch
        return batch
    adapter.preprocessor = preprocess
    adapter.postprocessor = lambda actions: actions * 2 + 1
    adapter.policy = SimpleNamespace(predict_action_chunk=lambda _: torch.ones(1, 50, 7))
    observation = payload()
    observation["images"]["top"].fill(255)
    result = adapter.infer(observation)["action"]
    assert result.shape == (5, 7)
    np.testing.assert_array_equal(result, np.full((5, 7), 3))
    adapter.policy.predict_action_chunk = lambda _: torch.full((1, 50, 7), float("nan"))
    with pytest.raises(ValueError):
        adapter.infer(observation)


def test_mock_server_roundtrip():
    async def run():
        server = XTrainerWebSocketPolicyServer(HoldCurrentMockPolicy(chunk_size=5), port=0)
        await server.start()
        client = XTrainerWebSocketPolicyClient(f"http://127.0.0.1:{server.port}")
        try:
            metadata = await client.connect()
            assert _validate_server_metadata(metadata)["model_type"] == "pi05"
            await client.reset()
            result = await client.infer(payload())
            np.testing.assert_array_equal(result["action"], np.zeros((5, 7)))
            for key, value in (("model_type", "xvla"), ("action_dim", 14),
                               ("cameras", ["top", "left_wrist", "right_wrist"]),
                               ("tactile", {"key": "gelsight", "window": 0, "points": 63}),
                               ("tactile", {"key": "gelsight", "window": 16, "points": 62,
                                            "channels": ["dx_mm", "dy_mm", "Z"]})):
                bad = json.loads(json.dumps(metadata))
                bad["policy"][key] = value
                with pytest.raises(RuntimeError):
                    _validate_server_metadata(bad)
        finally:
            await client.close()
            await server.stop()
    asyncio.run(run())


def test_mock_touch_server_roundtrip():
    from scripts.xtrainer.run_real import tactile_window

    async def run():
        policy = HoldCurrentMockPolicy(chunk_size=5, tactile_window=16)
        server = XTrainerWebSocketPolicyServer(policy, port=0)
        await server.start()
        client = XTrainerWebSocketPolicyClient(f"http://127.0.0.1:{server.port}")
        try:
            metadata = await client.connect()
            assert tactile_window(_validate_server_metadata(metadata)) == 16
            observation = payload(16)
            observation["tactile"]["gelsight"][2, 4] = [0.5, -0.25, 3.0]
            result = await client.infer(observation)
            np.testing.assert_array_equal(result["action"], np.zeros((5, 7)))
            np.testing.assert_array_equal(policy.last_tactile, observation["tactile"]["gelsight"])  # bit-exact
            with pytest.raises(Exception, match="tactile"):
                await client.infer(payload())
        finally:
            await client.close()
            await server.stop()
    asyncio.run(run())


@pytest.mark.parametrize("rtc_enabled", [False, True])
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("tactile_window", [0, 16])
def test_warmup_covers_rtc_and_restores_state(rtc_enabled, fail, tactile_window):
    import torch

    adapter = adapter_without_model(5, tactile_window)
    adapter.rtc_enabled = rtc_enabled
    resets, predictions = [], []

    def predict(batch, **kwargs):
        predictions.append(kwargs)
        torch.rand(1)
        assert batch["observation.images.top"].shape == (3, 8, 10)
        if tactile_window:  # zero window only to exercise the shapes
            assert batch["observation.tactile.gelsight"].shape == (tactile_window, 63, 3)
            assert not batch["observation.tactile.gelsight"].any()
        else:
            assert "observation.tactile.gelsight" not in batch
        if fail:
            raise RuntimeError("warmup failed")
        return torch.ones(1, 5, 7)

    adapter.policy = SimpleNamespace(
        config=SimpleNamespace(device="cpu", image_resolution=(8, 10)),
        reset=lambda: resets.append("policy"), predict_action_chunk=predict)
    adapter.preprocessor = lambda batch: batch
    adapter.postprocessor = lambda actions: actions * 10
    before = torch.get_rng_state().clone()
    if fail:
        with pytest.raises(RuntimeError, match="warmup failed"):
            adapter.warmup()
    else:
        adapter.warmup()
        assert len(predictions) == (2 if rtc_enabled else 1)
        if rtc_enabled:
            assert predictions[0]["prev_chunk_left_over"] is None
            assert predictions[1]["inference_delay"] == 1
            # Guidance must reuse normalized model output, before postprocessing.
            torch.testing.assert_close(predictions[1]["prev_chunk_left_over"], torch.ones(1, 5, 7))
    assert resets == ["policy", "policy"]
    assert torch.equal(before, torch.get_rng_state())


def test_server_warmup_precedes_readiness_on_inference_thread():
    import threading

    async def run():
        events = []

        class Policy(HoldCurrentMockPolicy):
            def warmup(self):
                assert server._site is None
                events.append(("warmup", threading.get_ident()))

            def infer(self, observation):
                events.append(("infer", threading.get_ident()))
                return super().infer(observation)

        server = XTrainerWebSocketPolicyServer(Policy(chunk_size=5), port=0)
        await server.start()
        client = XTrainerWebSocketPolicyClient(f"http://127.0.0.1:{server.port}")
        try:
            await client.connect()
            await client.infer(payload())
            assert events == [("warmup", threading.get_ident()), ("infer", threading.get_ident())]
        finally:
            await client.close()
            await server.stop()
    asyncio.run(run())


def test_server_warmup_failure_prevents_readiness():
    def fail():
        raise RuntimeError("warmup failed")

    server = XTrainerWebSocketPolicyServer(SimpleNamespace(warmup=fail), port=0)
    with pytest.raises(RuntimeError, match="warmup failed"):
        asyncio.run(server.start())
    assert server._runner is None
    assert server._site is None


def test_launcher(tmp_path):
    meta = tmp_path / "meta"
    meta.mkdir()
    # The training entry is the left-arm version (7 joints, top + left_wrist); the deploy side
    # (CAMERAS, 14-dim) moves to it in plan task 6.
    from scripts.xtrainer.train_pi05 import CAMERA_KEYS as TRAIN_CAMERAS
    from scripts.xtrainer.train_pi05 import JOINT_NAMES as TRAIN_JOINTS

    features = {key: {"shape": [7], "dtype": "float32", "names": TRAIN_JOINTS}
                for key in ("action", "observation.state")}
    features.update({key: {"shape": [8, 10, 3], "dtype": "video"} for key in TRAIN_CAMERAS})
    (meta / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "features": features}))
    (meta / "stats.json").write_text(json.dumps({key: {"q01": [0]*7, "q99": [1]*7}
                                               for key in ("action", "observation.state")}))
    args = argparse.Namespace(dataset_root=str(tmp_path), repo_id="xtrainer/pi05",
        resume=None, policy_path="local/base", steps=2, batch_size=1, device="cpu", output_dir=None)
    cmd = build_command(args)
    assert "--policy.input_features={}" in cmd
    assert "--policy.path=local/base" in cmd
    assert "--steps=2" in cmd
    (meta / "stats.json").write_text("{}")
    with pytest.raises(ValueError, match="normalization"):
        build_command(args)


def test_raw_conversion_contract(tmp_path, monkeypatch):
    episode = tmp_path / "raw" / "episode1"
    (episode / "observation").mkdir(parents=True)
    state = np.zeros(14, dtype=np.float32)
    for index in range(2):
        with (episode / "observation" / f"{index}.pkl").open("wb") as handle:
            pickle.dump({"joint_positions": state, "control": state + 0.1}, handle)
        for folder in convert.CAMERAS.values():
            (episode / folder).mkdir(exist_ok=True)
            Image.new("RGB", (10, 8), (255, 0, 0)).save(episode / folder / f"{index}.png")
    frames, saved = [], []
    writer = SimpleNamespace(add_frame=frames.append, save_episode=lambda: saved.append(True),
                             finalize=lambda: saved.append("finalized"))
    def create(**kwargs):
        assert kwargs["features"]["action"]["shape"] == (14,)
        assert kwargs["features"]["observation.images.top"]["shape"] == (8, 10, 3)
        assert kwargs["features"]["action"]["names"][6] == "left_gripper.pos"
        return writer
    module = ModuleType("lerobot.datasets.lerobot_dataset")
    module.LeRobotDataset = SimpleNamespace(create=create)
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", module)
    args = argparse.Namespace(raw_root=str(tmp_path / "raw"), output=str(tmp_path / "out"),
        task="pick", repo_id="xtrainer/pi05", fps=30, images=True)
    convert.convert(args)
    assert len(frames) == 2 and saved == [True, "finalized"]
    np.testing.assert_array_equal(frames[0]["observation.images.top"][0, 0], [255, 0, 0])
    np.testing.assert_allclose(frames[0]["action"], 0.1)
    (episode / "observation" / "1.pkl").rename(episode / "observation" / "2.pkl")
    with pytest.raises(ValueError, match="Missing observation"):
        convert.convert(args)


def test_touch_startup_takes_the_reference_after_the_reset_pose(monkeypatch):
    from scripts.xtrainer import run_real

    metadata = adapter_without_model(50, tactile_window=16).metadata()
    events = []

    async def connect():
        return {"protocol": "xtrainer.websocket.msgpack", "protocol_version": run_real.PROTOCOL_VERSION,
                "schema_version": run_real.SCHEMA_VERSION, "policy": metadata}

    async def record(name):
        events.append(name)

    async def loop(*args, **kwargs):
        events.append("inference")

    environment = SimpleNamespace(
        tactile=object(), reset=lambda: events.append("connect_hardware"),
        enable_arms=lambda: events.append("enable"), smooth_reset=lambda pose: events.append("pose_reset"),
        wait_gripper_settled=lambda target: events.append(("gripper_settled", target)),
        start_tactile_episode=lambda: events.append("tactile_reference"), close=lambda: events.append("hardware_close"))
    policy = SimpleNamespace(connect=connect, reset=lambda: record("policy_reset"), close=lambda: record("policy_close"))
    monkeypatch.setattr(run_real, "run_control_loop", loop)
    args = run_real.parse_args(["--host", "localhost", "--execute", "--no-start-pose"])
    asyncio.run(run_real.run(args, policy=policy, environment=environment))
    assert events == ["connect_hardware", "enable", "pose_reset", ("gripper_settled", 1.0), "tactile_reference",
                      "policy_reset", "inference", "hardware_close", "policy_close"]

    events.clear()
    metadata["reset_pose"] = None  # no open-gripper pose to take the reference at
    with pytest.raises(RuntimeError, match="reset_pose"):
        asyncio.run(run_real.run(args, policy=policy, environment=environment))
    assert "enable" not in events
    metadata["reset_pose"] = list(adapter_without_model(50, 16).metadata()["reset_pose"])

    events.clear()
    environment.tactile = None  # a touch checkpoint needs the GelSight sensor
    with pytest.raises(RuntimeError, match="GelSight"):
        asyncio.run(run_real.run(args, policy=policy, environment=environment))
    assert "enable" not in events


def test_client_payload_carries_the_tactile_window():
    from scripts.xtrainer import run_real

    observation = {"observation.state": np.zeros(7, np.float32), "task": "screw the cap",
                   "observation.images.top": np.zeros((480, 640, 3), np.uint8),
                   "observation.images.left_wrist": np.zeros((480, 640, 3), np.uint8)}
    payload_without = run_real._policy_payload(observation)
    assert set(payload_without) == {"state", "images", "task"}
    assert set(payload_without["images"]) == {"top", "left_wrist"}
    window = np.arange(16 * 63 * 3, dtype=np.float32).reshape(16, 63, 3)
    observation["observation.tactile.gelsight"] = window
    sent = run_real._policy_payload(observation)["tactile"]["gelsight"]
    assert sent.dtype == np.float32
    np.testing.assert_array_equal(sent, window)


def test_client_builds_the_environment_the_server_asks_for(monkeypatch):
    from scripts.xtrainer import run_real

    monkeypatch.setattr(run_real.XTrainerDobotArm, "from_parts", staticmethod(lambda **kwargs: SimpleNamespace()))
    args = run_real.parse_args(["--host", "localhost", "--gelsight-device", "/dev/video9"])
    plain = run_real.build_environment(args)
    assert plain.tactile is None and set(plain.cameras) == {"top", "left_wrist"}
    touch = run_real.build_environment(args, 16)
    assert touch.tactile.window.window == 16 and touch.tactile.camera.config.device == "/dev/video9"
    assert touch.tactile.camera.config.jpeg_quality == 95


def test_left_arm_touch_loop_against_mock_server(tmp_path):
    """run_real.run with the real environment class (mock hardware, real GelSight window) and a touch mock server."""
    cv2 = pytest.importorskip("cv2")
    from deploy.xtrainer.real.environment import XTrainerRealEnvironment
    from deploy.xtrainer.real.hardware import tactile
    from scripts.xtrainer import run_real

    def gel(shift):
        img = np.full((240, 320, 3), 180, np.uint8)
        for r in range(7):
            for c in range(9):
                cv2.circle(img, (32 + 32 * c + shift, 24 + 32 * r), 4, (40, 40, 40), -1)
        return img

    class Arm:
        def __init__(self):
            self.joints, self.commands = np.zeros(6, np.float32), []
        def read_joints(self):
            return self.joints.copy()
        def move_joints(self, joints):
            self.commands.append(np.asarray(joints))
            self.joints = np.asarray(joints, np.float32)
        def enable(self):
            pass

    class Gripper:
        value = 1.0
        def read(self):
            return self.value
        def write(self, value):
            self.value = value

    class Camera:
        def __init__(self, key):
            self.config = SimpleNamespace(observation_key=key)
        def read_rgb(self):
            return np.zeros((48, 64, 3), np.uint8)

    class GelCamera:
        frames = 0
        def connect(self):
            pass
        def close(self):
            pass
        def read_rgb(self):
            self.frames += 1
            return gel(min(self.frames // 3, 4))  # markers drift right as the loop runs

    gel_camera = GelCamera()
    sensor = tactile.GelSightTactileSensor(gel_camera, tactile.TactileWindow.from_contract(16))
    environment = XTrainerRealEnvironment(
        left_arm=Arm(), left_gripper=Gripper(),
        cameras={name: Camera(f"observation.images.{name}") for name in ("top", "left_wrist")},
        task="screw the cap", tactile=sensor, control_hz=200)

    async def run():
        mock = HoldCurrentMockPolicy(chunk_size=4, tactile_window=16)
        server = XTrainerWebSocketPolicyServer(mock, port=0)
        await server.start()
        try:
            args = run_real.parse_args(["--host", "127.0.0.1", "--port", str(server.port), "--execute",
                                        "--max-steps", "10", "--action-horizon", "4", "--control-hz", "200",
                                        "--image-jpeg-quality", "0", "--no-start-pose"])
            await run_real.run(args, environment=environment)
        finally:
            await server.stop()
        return mock

    mock = asyncio.run(run())
    sent = mock.last_tactile
    assert sent.shape == (16, 63, 3) and sent.dtype == np.float32
    dx_px = sent[:, :, 0].mean(axis=1) * 32 / 1.8
    assert dx_px[0] == pytest.approx(0, abs=1e-4)  # padded with the first frame after the reference
    assert dx_px[-1] > 0 and np.all(np.diff(dx_px) >= -1e-4)  # newest frame last
    assert len(environment.left_arm.commands) >= 10
