"""Pi05 adapter for the X-Trainer WebSocket protocol (left arm, two cameras, optional GelSight).

Payload: ``state`` (7 finite values), ``task``, ``images`` with exactly ``top`` and ``left_wrist``, and,
for a checkpoint trained with touch (``use_tactile``), ``tactile`` = {``gelsight``: float32
[tactile_window, 63, 3]} in stored units (``[dx_mm, dy_mm, Z']``, oldest frame first, the earliest
frame repeated at the start of an episode). The frozen LingBot-Touch encoder runs here, inside
``predict_action_chunk``. ``metadata()["tactile"]`` tells the client the window it must send.

A checkpoint trained with the stop head (``stop_head``, doc/pi05_stop_head.md) adds ``stop_prob``
(float, P(task done)) to every response, and metadata declares ``stop_head``, ``stop_token_ids`` and
``train_tasks``: the stop head is only meaningful for the exact task text it was trained with.
"""
from pathlib import Path
import logging
import time
import numpy as np

from deploy.xtrainer.real.constants import XTRAINER_LEFT_RESET_POSE

CAMERAS = ("top", "left_wrist")
ACTION_DIM = 7
TACTILE_KEY = "observation.tactile.gelsight"
TACTILE_PAYLOAD_NAME = "gelsight"


class PI05XTrainerPolicy:
    """Load a fine-tuned left-arm checkpoint and its saved normalization pipeline."""

    def __init__(self, checkpoint, device="cuda", actions_per_chunk=50, rtc=None, base_model=None,
                 tactile_bundle=None, train_tasks=None):
        import torch
        from lerobot.policies import PI05Config, make_pre_post_processors
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        path = Path(checkpoint).resolve()
        # A LoRA checkpoint (lerobot_train --peft) stores adapter weights instead of model.safetensors;
        # it is served unmerged on top of the Pi05 base it was trained from.
        is_adapter = (path / "adapter_config.json").is_file()
        weights = "adapter_model.safetensors" if is_adapter else "model.safetensors"
        for filename in ("config.json", weights,
                         "policy_preprocessor.json", "policy_postprocessor.json"):
            if not (path / filename).is_file():
                raise FileNotFoundError(f"Deploy a complete fine-tuned checkpoint: missing {path / filename}")
        base = self.resolve_base_model(path, base_model) if is_adapter else None
        config = PI05Config.from_pretrained(path)
        if config.type != "pi05":
            raise ValueError("Expected a Pi05 checkpoint")
        self.validate_config(config, actions_per_chunk)
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.rtc_enabled = bool(rtc and rtc.get("enabled"))
        if self.rtc_enabled:
            from lerobot.policies.rtc.configuration_rtc import RTCConfig
            if rtc.get("mode", "guided") != "guided":
                raise ValueError("X-Trainer currently supports guided RTC only")
            config.rtc_config = RTCConfig(**rtc)
            if actions_per_chunk != config.chunk_size:
                raise ValueError("RTC requires the full checkpoint chunk_size")
        config.device = device
        config.compile_model = False
        if config.use_tactile:
            # The checkpoint records the bundle path of the training machine; the sha256 values it
            # also records are checked when the encoder loads, so a different file cannot slip in.
            if tactile_bundle is not None:
                config.tactile_bundle = str(Path(tactile_bundle).expanduser().resolve())
            for name in ("encoder.pt", "config.json"):
                if not (Path(config.tactile_bundle) / name).is_file():
                    raise FileNotFoundError(
                        f"LingBot-Touch bundle file {Path(config.tactile_bundle) / name} is missing; "
                        "pass --tactile-bundle DIR (the bundle used for training)")
        elif tactile_bundle is not None:
            raise ValueError("--tactile-bundle given, but the checkpoint was trained without touch")
        if is_adapter:
            from peft import PeftModel

            logging.getLogger(__name__).info("Loading LoRA adapter %s on base %s", path, base)
            config.use_peft = False
            policy = PI05Policy.from_pretrained(base, config=config)
            # LoRA layers are injected in place; keep the PI05Policy so every call stays unchanged.
            self.policy = PeftModel.from_pretrained(policy, str(path)).get_base_model().eval()
        else:
            self.policy = PI05Policy.from_pretrained(path, config=config).eval()
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=config, pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.actions_per_chunk = actions_per_chunk
        self.stop_head = bool(getattr(config, "stop_head", False))
        self.stop_token_ids = list(config.stop_token_ids) if self.stop_head else None
        self.train_tasks = list(train_tasks) if train_tasks else self.load_train_tasks(path)
        self.tactile_window = int(config.tactile_window) if config.use_tactile else 0
        self.tactile_points = len(config.tactile_pos_xyz) if config.use_tactile else 0
        if config.use_tactile:
            self.policy.tactile_encoder  # load and sha256-check the bundle now, not on the first request

    @staticmethod
    def load_train_tasks(path):
        """Task texts of the training dataset, from the checkpoint's train_config.json, or None.

        Only found when the dataset recorded there also exists on this machine; serve_policy.py
        --train-task gives them explicitly otherwise.
        """
        import json

        config_path = Path(path) / "train_config.json"
        try:
            root = json.loads(config_path.read_text(encoding="utf-8"))["dataset"]["root"]
            tasks_path = Path(root) / "meta" / "tasks.parquet"
            if not tasks_path.is_file():
                return None
            import pandas as pd

            tasks = pd.read_parquet(tasks_path)
            return sorted(str(task) for task in tasks.index)
        except (OSError, KeyError, TypeError, ValueError):
            return None

    @staticmethod
    def resolve_base_model(path, base_model=None):
        """Base checkpoint for a LoRA adapter: explicit path, else the one recorded at training time."""
        import json

        recorded = json.loads((path / "adapter_config.json").read_text(encoding="utf-8")).get("base_model_name_or_path")
        candidates = [Path(base_model)] if base_model else [Path(recorded)] if recorded else []
        for candidate in candidates:
            if (candidate / "model.safetensors").is_file():
                return candidate.resolve()
        raise FileNotFoundError(
            f"LoRA checkpoint needs its Pi05 base: {candidates[0] if candidates else 'no base recorded'} "
            "has no model.safetensors; pass --base-model DIR (the same weights used for training)"
        )

    @staticmethod
    def validate_config(config, count):
        if not 0 < count <= config.chunk_size:
            raise ValueError("actions_per_chunk must be between 1 and checkpoint chunk_size")
        # Pi05 pads state to max_state_dim internally, so the saved config may report 32 instead of 7.
        if tuple(config.input_features["observation.state"].shape) not in {(ACTION_DIM,), (config.max_state_dim,)}:
            raise ValueError(f"Checkpoint state must have {ACTION_DIM} dimensions (or max_state_dim when padded)")
        if tuple(config.output_features["action"].shape) != (ACTION_DIM,):
            raise ValueError(f"Checkpoint action must have {ACTION_DIM} dimensions")
        if config.use_tactile and TACTILE_KEY not in config.input_features:
            raise ValueError(f"Checkpoint uses touch but has no {TACTILE_KEY} input feature")
        expected = {f"observation.images.{name}" for name in CAMERAS}
        if set(config.image_features) != expected:
            raise ValueError(f"Checkpoint must use camera keys {sorted(expected)}")
        if config.use_visual_memory or config.use_proprioceptive_memory:
            raise ValueError("This deployment adapter accepts single-frame Pi05 checkpoints only")
        if config.rtc_config is not None and config.rtc_config.enabled:
            raise ValueError("This synchronous adapter requires RTC to be disabled")

    def metadata(self):
        window = getattr(self, "tactile_window", 0)
        tactile = ({"key": TACTILE_PAYLOAD_NAME, "window": window, "points": self.tactile_points,
                    "channels": ["dx_mm", "dy_mm", "Z"]} if window else None)
        return {"model_type": "pi05", "schema_version": 1, "action_dim": ACTION_DIM,
                "rtc_enabled": getattr(self, "rtc_enabled", False), "state_dim": ACTION_DIM,
                "chunk_size": self.actions_per_chunk, "reset_pose": list(XTRAINER_LEFT_RESET_POSE),
                "cameras": list(CAMERAS), "tactile": tactile,
                "stop_head": getattr(self, "stop_head", False),
                "stop_token_ids": getattr(self, "stop_token_ids", None),
                "train_tasks": getattr(self, "train_tasks", None)}

    def reset(self):
        self.policy.reset()
        for processor in (self.preprocessor, self.postprocessor):
            reset = getattr(processor, "reset", None)
            if callable(reset):
                reset()

    def warmup(self):
        """Initialize ordinary and guided inference on the serving thread."""
        import torch

        device = torch.device(self.policy.config.device)
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        height, width = self.policy.config.image_resolution
        payload = {
            "state": np.asarray(XTRAINER_LEFT_RESET_POSE, dtype=np.float32),
            "task": "Warm up the policy.",
            "images": {name: np.zeros((height, width, 3), dtype=np.uint8) for name in CAMERAS},
        }
        if getattr(self, "tactile_window", 0):
            # Shape check only; real requests always carry the client's window.
            payload["tactile"] = {TACTILE_PAYLOAD_NAME: np.zeros((self.tactile_window, self.tactile_points, 3),
                                                                 dtype=np.float32)}
        logger = logging.getLogger(__name__)
        started = time.perf_counter()
        logger.info("Policy warmup starting on %s (RTC=%s)", device, self.rtc_enabled)
        # Startup sampling must not change the random sequence for real requests.
        with torch.random.fork_rng(devices=cuda_devices):
            try:
                self.reset()
                result = self.infer(payload)
                if self.rtc_enabled:
                    payload.update(prev_chunk_left_over=result["model_action"], inference_delay=1)
                    self.infer(payload)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
            finally:
                self.reset()
        logger.info("Policy warmup complete in %.1f ms", (time.perf_counter() - started) * 1000)

    def validate_payload(self, payload):
        state = np.asarray(payload.get("state"), dtype=np.float32)
        if state.shape != (ACTION_DIM,) or not np.isfinite(state).all():
            raise ValueError(f"state must contain {ACTION_DIM} finite values")
        if not isinstance(payload.get("task"), str) or not payload["task"].strip():
            raise ValueError("task must be a non-empty string")
        images = payload.get("images")
        if not isinstance(images, dict):
            raise ValueError("images must be a map")
        if set(images) != set(CAMERAS):
            raise ValueError(f"images must be exactly {list(CAMERAS)}, got {sorted(images)}")
        for name in CAMERAS:
            image = np.asarray(images.get(name))
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3 or min(image.shape) < 1:
                raise ValueError(f"{name} must be a nonempty HWC uint8 RGB image")
        window = getattr(self, "tactile_window", 0)
        tactile = payload.get("tactile")
        if not window:
            if tactile is not None:
                raise ValueError("this checkpoint was trained without touch; do not send tactile")
            return state, None
        if not isinstance(tactile, dict) or set(tactile) != {TACTILE_PAYLOAD_NAME}:
            raise ValueError(f"tactile must be a map with exactly {TACTILE_PAYLOAD_NAME!r}")
        values = np.asarray(tactile[TACTILE_PAYLOAD_NAME])
        expected = (window, self.tactile_points, 3)
        if values.dtype != np.float32 or values.shape != expected:
            raise ValueError(f"tactile.{TACTILE_PAYLOAD_NAME} must be float32 {list(expected)}, "
                             f"got {values.dtype} {list(values.shape)}")
        if not np.isfinite(values).all():
            raise ValueError(f"tactile.{TACTILE_PAYLOAD_NAME} contains non-finite values")
        return state, values

    def infer(self, payload):
        import torch
        state, tactile = self.validate_payload(payload)
        batch = {"observation.state": torch.from_numpy(state), "task": payload["task"]}
        if tactile is not None:
            batch[TACTILE_KEY] = torch.from_numpy(tactile.copy())  # [T, 63, 3]; the policy adds the batch dim
        for name in CAMERAS:
            image = np.asarray(payload["images"][name]).copy()
            batch[f"observation.images.{name}"] = torch.from_numpy(image).permute(2, 0, 1).float() / 255
        kwargs = {}
        if getattr(self, "rtc_enabled", False):
            previous = payload.get("prev_chunk_left_over")
            delay = payload.get("inference_delay", 0)
            if type(delay) is not int or delay < 0:
                raise ValueError("inference_delay must be a nonnegative integer")
            if previous is not None:
                previous = np.asarray(previous, dtype=np.float32)
                if previous.ndim != 2 or previous.shape[1] != ACTION_DIM or not 0 < len(previous) <= self.actions_per_chunk or not np.isfinite(previous).all() or delay >= len(previous):
                    raise ValueError("Invalid RTC prefix or insufficient delay coverage")
                previous = torch.from_numpy(previous).to(self.policy.config.device).unsqueeze(0)
            kwargs = dict(prev_chunk_left_over=previous, inference_delay=delay)
        stop_prob = None
        with torch.no_grad():
            if getattr(self, "stop_head", False):
                actions, stop_prob = self.policy.predict_action_chunk_with_stop(self.preprocessor(batch), **kwargs)
                stop_prob = float(stop_prob.reshape(-1)[0].float().cpu())
                if not np.isfinite(stop_prob) or not 0 <= stop_prob <= 1:
                    raise ValueError(f"Model returned an invalid stop_prob {stop_prob!r}")
            else:
                actions = self.policy.predict_action_chunk(self.preprocessor(batch), **kwargs)
            model_actions = actions.detach().float().cpu().numpy().copy()
            actions = self.postprocessor(actions).detach().float().cpu().numpy()
        if actions.ndim != 3 or actions.shape[0] != 1 or actions.shape[2] != ACTION_DIM:
            raise ValueError(f"Unexpected model action shape: {actions.shape}")
        actions = actions[0, :self.actions_per_chunk]
        if actions.shape != (self.actions_per_chunk, ACTION_DIM) or not np.isfinite(actions).all():
            raise ValueError("Model returned an incomplete or non-finite action chunk")
        result = {"action": actions}
        if stop_prob is not None:
            result["stop_prob"] = stop_prob
        if getattr(self, "rtc_enabled", False):
            result["model_action"] = model_actions[0, :self.actions_per_chunk]
        return result
