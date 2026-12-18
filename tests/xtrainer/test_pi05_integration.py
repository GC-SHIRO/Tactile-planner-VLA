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


def payload():
    return {"state": np.zeros(7, dtype=np.float32), "task": "pick up the object",
            "images": {name: np.zeros((8, 10, 3), dtype=np.uint8) for name in CAMERAS}}


def client_payload():
    """The real client still speaks the 14-dim, three-wrist contract until that step."""
    names = ("top", "left_wrist", "right_wrist")
    return {"state": np.zeros(14, dtype=np.float32), "task": "pick up the object",
            "images": {name: np.zeros((8, 10, 3), dtype=np.uint8) for name in names}}


def config():
    return SimpleNamespace(chunk_size=50, max_state_dim=32,
        input_features={"observation.state": SimpleNamespace(shape=(7,))},
        output_features={"action": SimpleNamespace(shape=(7,))},
        image_features={f"observation.images.{name}": None for name in CAMERAS},
        use_visual_memory=False, use_proprioceptive_memory=False, rtc_config=None)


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
    cfg.output_features["action"].shape = (32,)
    with pytest.raises(ValueError):
        PI05XTrainerPolicy.validate_config(cfg, 32)
    cfg.output_features["action"].shape = (7,)
    cfg.image_features = {f"observation.images.{name}": None for name in ("top", "left_wrist", "right_wrist")}
    with pytest.raises(ValueError, match="gelsight"):
        PI05XTrainerPolicy.validate_config(cfg, 32)


@pytest.mark.parametrize("ema_args, expected_ema", [
    ([], (True, 0.25, 0.5, 0.4)),
    (["--no-ema", "--joint-ema-alpha", "0.3", "--gripper-ema-alpha", "0.6",
      "--gripper-ema-jump-threshold", "0.7"], (False, 0.3, 0.6, 0.7)),
])
def test_pi05_startup_resets_before_inference(monkeypatch, ema_args, expected_ema):
    from deploy.xtrainer.pi05_policy import LEFT_RESET_POSE
    from deploy.xtrainer.real.constants import XTRAINER_RESET_POSE
    from scripts.xtrainer import run_real

    adapter = PI05XTrainerPolicy.__new__(PI05XTrainerPolicy)
    adapter.actions_per_chunk = 50
    policy_metadata = adapter.metadata()
    assert policy_metadata["action_dim"] == 7 and policy_metadata["state_dim"] == 7
    assert policy_metadata["reset_pose"] == list(LEFT_RESET_POSE)
    metadata = dict(policy_metadata, action_dim=14, state_dim=14, reset_pose=list(XTRAINER_RESET_POSE))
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
        np.testing.assert_array_equal(pose, XTRAINER_RESET_POSE)
        events.append("pose_reset")

    environment = SimpleNamespace(
        reset=lambda: events.append("connect_hardware"),
        enable_arms=lambda: events.append("enable"),
        smooth_reset=smooth_reset, close=lambda: events.append("hardware_close"))
    policy = SimpleNamespace(connect=connect, reset=reset, close=close)
    monkeypatch.setattr(run_real, "run_control_loop", loop)
    args = run_real.parse_args(["--host", "localhost", "--execute", *ema_args])
    asyncio.run(run_real.run(args, policy=policy, environment=environment))
    assert events == ["connect_hardware", "enable", "pose_reset", "policy_reset",
                      "inference", "hardware_close", "policy_close"]
    events.clear()
    args.execute = False
    with pytest.raises(RuntimeError, match="motion is disabled"):
        asyncio.run(run_real.run(args, policy=policy, environment=environment))
    assert events == []


@pytest.mark.parametrize("field,value", [("state", np.zeros(6)), ("state", np.full(7, np.nan)),
                                        ("task", ""), ("images", {})])
def test_reject_bad_observations(field, value):
    observation = payload()
    observation[field] = value
    with pytest.raises(ValueError):
        PI05XTrainerPolicy.validate_payload(observation)


def test_reject_missing_or_non_image_gelsight():
    missing = payload()
    del missing["images"]["gelsight"]
    with pytest.raises(ValueError, match="gelsight"):
        PI05XTrainerPolicy.validate_payload(missing)
    vector = payload()
    vector["images"]["gelsight"] = np.zeros(32, dtype=np.float32)
    with pytest.raises(ValueError, match="gelsight"):
        PI05XTrainerPolicy.validate_payload(vector)


def test_adapter_preprocess_predict_postprocess():
    import torch
    adapter = PI05XTrainerPolicy.__new__(PI05XTrainerPolicy)
    adapter.actions_per_chunk = 5
    def preprocess(batch):
        assert batch["observation.images.top"].shape == (3, 8, 10)
        assert batch["observation.images.top"].max() == 1
        assert batch["observation.state"].shape == (7,)
        assert batch["observation.images.gelsight"].shape == (3, 8, 10)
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
            result = await client.infer(client_payload())
            np.testing.assert_array_equal(result["action"], np.zeros((5, 14)))
            metadata["policy"]["model_type"] = "xvla"
            with pytest.raises(RuntimeError):
                _validate_server_metadata(metadata)
        finally:
            await client.close()
            await server.stop()
    asyncio.run(run())


@pytest.mark.parametrize("rtc_enabled", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_warmup_covers_rtc_and_restores_state(rtc_enabled, fail):
    import torch

    adapter = PI05XTrainerPolicy.__new__(PI05XTrainerPolicy)
    adapter.rtc_enabled = rtc_enabled
    adapter.actions_per_chunk = 5
    resets, predictions = [], []

    def predict(batch, **kwargs):
        predictions.append(kwargs)
        torch.rand(1)
        assert batch["observation.images.top"].shape == (3, 8, 10)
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
            await client.infer(client_payload())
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
    from scripts.xtrainer.train_pi05 import CAMERA_KEYS, GEL_SHAPE, STATE_DIM
    features = {key: {"shape": [STATE_DIM], "dtype": "float32", "names": JOINT_NAMES}
                for key in ("action", "observation.state")}
    features.update({key: {"shape": [8, 10, 3], "dtype": "video"} for key in CAMERA_KEYS})
    features[CAMERA_KEYS[-1]]["shape"] = list(GEL_SHAPE)
    (meta / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "features": features}))
    (meta / "stats.json").write_text(json.dumps({key: {"q01": [0]*STATE_DIM, "q99": [1]*STATE_DIM}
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
        for name, folder in convert.camera_folders():
            (episode / folder).mkdir(exist_ok=True)
            size = (320, 240) if name == "gelsight" else (10, 8)
            Image.new("RGB", size, (255, 0, 0)).save(episode / folder / f"{index}.png")
    frames, saved = [], []
    writer = SimpleNamespace(add_frame=frames.append, save_episode=lambda: saved.append(True),
                             finalize=lambda: saved.append("finalized"))
    def create(**kwargs):
        assert kwargs["features"]["action"]["shape"] == (7,)
        assert kwargs["features"]["observation.images.top"]["shape"] == (8, 10, 3)
        assert kwargs["features"]["observation.images.gelsight"]["shape"] == (240, 320, 3)
        assert kwargs["features"]["action"]["names"][6] == "left_gripper.pos"
        return writer
    module = ModuleType("lerobot.datasets.lerobot_dataset")
    module.LeRobotDataset = SimpleNamespace(create=create)
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", module)
    args = argparse.Namespace(raw_root=str(tmp_path / "raw"), output=str(tmp_path / "out"),
        task="pick", repo_id="xtrainer/pi05", fps=30, images=True, gel_dir="gel1Img")
    convert.convert(args)
    assert len(frames) == 2 and saved == [True, "finalized"]
    np.testing.assert_array_equal(frames[0]["observation.images.top"][0, 0], [255, 0, 0])
    assert frames[0]["action"].shape == (7,)
    np.testing.assert_allclose(frames[0]["action"], 0.1)
    assert frames[0]["observation.state"].shape == (7,)
    (episode / "observation" / "1.pkl").rename(episode / "observation" / "2.pkl")
    with pytest.raises(ValueError, match="Missing observation"):
        convert.convert(args)


def test_gel_dir_and_resolution(tmp_path):
    episode = tmp_path / "episode"
    (episode / "observation").mkdir(parents=True)
    state = np.zeros(14, dtype=np.float32)
    observation = episode / "observation" / "0.pkl"
    with observation.open("wb") as handle:
        pickle.dump({"joint_positions": state, "control": state}, handle)
    for name, folder in convert.camera_folders("gelA"):
        (episode / folder).mkdir()
        size = (320, 240) if name == "gelsight" else (4, 2)
        Image.new("RGB", size, (1, 2, 3)).save(episode / folder / "0.png")
    frame = convert.read_frame(episode, observation, "pick", "gelA")
    assert frame["observation.images.gelsight"].shape == (240, 320, 3)
    with pytest.raises(FileNotFoundError):
        convert.read_frame(episode, observation, "pick", "gel1Img")
    Image.new("RGB", (240, 320), (0, 0, 0)).save(episode / "gelA" / "0.png")
    with pytest.raises(ValueError, match="320×240"):
        convert.read_frame(episode, observation, "pick", "gelA")
