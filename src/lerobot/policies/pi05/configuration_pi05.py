#!/usr/bin/env python

# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import numbers
import re
from dataclasses import dataclass, field

import numpy as np
import torch

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

from ..rtc.configuration_rtc import RTCConfig

DEFAULT_IMAGE_SIZE = 224

# Dataset/batch key of the per-frame GelSight marker signal, shape (M, 3) = [dx_mm, dy_mm, Z].
# `dataset_to_policy_features` types `observation.environment_state` as ENV and the other
# non-image `observation.*` keys (this one included) as STATE, so the feature reaches the policy
# config as a STATE feature.
TACTILE_GELSIGHT_KEY = "observation.tactile.gelsight"
# Canonical finger slots of LingBot-Touch (`data_interfaces.interfaces.FINGER_ORDER`). Copied
# here on purpose: this module must stay importable without LingBot-Touch installed.
TACTILE_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# (tactile_modality, tactile_measurement) pairs accepted when `use_tactile` is on. Only Z on the
# visuotactile branch, or all three axes on the magnetic branch. Three axes on visuotactile is
# excluded: that branch was pretrained with XY always 0, so shear would be out of distribution.
TACTILE_MODALITY_MEASUREMENTS = (("visuotactile", "z"), ("magnetic", "xyz"))
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
# Tolerance for the rotation checks (orthonormality, det, Z row/column); tactile.py uses the same.
ROTATION_ATOL = 1e-6
# Batch key of the per-frame stop label read by the stop head (0 = continue, 1 = stop/done,
# -1 = unlabelled, ignored). Carried through the processor as complementary data.
STOP_LABEL_KEY = "phase_index"


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _to_builtin(value):
    """Recursively turn numpy scalars inside lists/tuples into Python bool/float.

    Task 5 may build positions with numpy; draccus would keep np.float32 in config.json's dict and
    the JSON save would fail, so they are converted before validation. Other types pass through
    unchanged and are judged by the validators.
    """
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, numbers.Real) and type(value) not in (bool, int, float):
        return float(value)  # numpy real scalars (np.float32, np.float64, np.int64, ...)
    return value


def _bad_value(values) -> str:
    """Describe the first non-finite-number entry of `values` (repr and type), for error messages."""
    bad = next((v for v in values if not _is_finite_number(v)), None)
    return "" if bad is None else f" (offending value {bad!r} of type {type(bad).__name__})"


@PreTrainedConfig.register_subclass("pi05")
@dataclass
class PI05Config(PreTrainedConfig):
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    dtype: torch.dtype | None = torch.float32

    n_obs_steps: int = 1
    chunk_size: int = 50  # Number of action steps to predict, in openpi called "action_horizon"
    n_action_steps: int = 50  # Number of action steps to execute

    # MEM short-horizon observation memory (https://arxiv.org/abs/2603.03596).
    # Historical image tokens are fused inside SigLIP and dropped before the
    # language backbone. Historical proprioceptive states become one continuous
    # backbone token per frame. Both paths are opt-in and independent.
    #
    # MEM pre-trains on six observations spaced one second apart. `memory_stride` is
    # counted in dataset frames, so the default matches that spacing only at 30 fps,
    # the usual LeRobot recording rate. Scale it with the dataset: a 10 fps dataset
    # such as `lerobot/robomme` needs `memory_stride=10` for the same one second.
    use_visual_memory: bool = False
    use_proprioceptive_memory: bool = False
    memory_frames: int = 6
    memory_stride: int = 30
    memory_temporal_attention_every: int = 4

    # Tactile input (doc/archive/tactile_integration.md, contract draft configs/xtrainer/tactile.json).
    # One GelSight sensor gives an (M, 3) marker signal per frame under TACTILE_GELSIGHT_KEY.
    # A frozen LingBot-Touch encoder, held outside the policy's nn.Module tree (never a
    # registered submodule, so it is neither optimized nor saved in model.safetensors), encodes
    # the last `tactile_window` frames; `tactile_queries` learnable queries cross-attend to its
    # latent and become K prefix tokens placed after the image tokens and before the language
    # tokens. `use_tactile=False` (default) loads nothing and requires no GelSight feature.
    #
    # This version of X-Trainer uses the 7-dim left-arm state/action and two cameras
    # (observation.images.top, observation.images.left_wrist). That camera/dimension contract
    # is enforced by scripts/xtrainer/train_pi05.py, not here: PI05Config stays generic.
    use_tactile: bool = False
    # LingBot-Touch bundle directory (config.json + encoder.pt). Deploy may point it elsewhere,
    # but whoever loads the encoder must verify the bundle against the pins below
    # (tactile.load_tactile_encoder does).
    tactile_bundle: str | None = None
    # The whole bundle is pinned, not just the weights. The policy checkpoint's readout shapes must
    # be reproducible from this config alone: from_pretrained / LoRA base loading must not need to
    # open the bundle to build modules. The loader checks the bundle against these values.
    tactile_bundle_sha256: str | None = None  # 64 lowercase hex chars: sha256 of encoder.pt
    tactile_bundle_config_sha256: str | None = None  # 64 lowercase hex chars: sha256 of config.json
    # Encoder target_dim = embed_dim * len(output_layers); sizes the readout keys/values.
    tactile_latent_dim: int | None = None
    # Encoder tubelet size; tactile_window // tactile_tubelet_size sizes the readout time embedding.
    tactile_tubelet_size: int | None = None
    tactile_modality: str | None = None  # "visuotactile" or "magnetic"
    # "z": feed only the Z channel of the stored [dx, dy, Z]; "xyz": feed all three channels.
    tactile_measurement: str | None = None
    tactile_queries: int = 8  # K readout tokens added to the prefix
    # T frames at the control rate (21 Hz on X-Trainer); must be a multiple of tactile_tubelet_size.
    tactile_window: int = 16
    tactile_finger: str = "index"  # LingBot-Touch finger slot of the single sensor
    # tactile_pos_xyz and tactile_signal_rotation must come from the same calibration in
    # tactile.json: positions = rotation applied to the sensor marker grid, divided by the modality
    # radius. The config cannot verify this on its own.
    tactile_pos_xyz: list[list[float]] | None = None  # M x 3 canonical marker positions
    tactile_coverage_mask: list[bool] | None = None  # length M
    tactile_scales_xyz: list[float] | None = None  # 3 positive divisors used by prepare_sensor_input
    # 3x3 rotation from the stored sensor axes [dx, dy, Z] to canonical [X, Y, Z]: the same rotation
    # that produced tactile_pos_xyz (tactile.json geometry.calibration.rotation). It only rotates
    # the XY plane, so Z (contact, clipped to [0, 1] by LingBot-Touch) stays the third channel.
    tactile_signal_rotation: list[list[float]] | None = None

    # Stop head (doc/pi05_stop_head.md). PaliGemma's lm_head (tied to the input embeddings, so no
    # new parameters) scores two fixed tokens at the last valid language token of the prefix:
    # softmax([z_continue, z_stop])[1] is the probability that the task is done. Trained with
    # cross entropy on `stop_label_key` (0/1, -1 ignored), added to the flow loss with weight
    # `stop_loss_weight`; `stop_pos_weight` weighs the stop class. Off by default: nothing changes.
    stop_head: bool = False
    # [continue_id, stop_id] in the PaliGemma tokenizer; each must be a single token. The prompt
    # ends with "Action: " whose last token is "▁", so words without a leading space fit:
    # "continue" = 6551, "stop" = 7282 (scripts/xtrainer/train_pi05.py --stop-head sets them).
    stop_token_ids: list[int] | None = None
    stop_loss_weight: float = 0.5
    stop_pos_weight: float = 1.0
    stop_label_key: str = STOP_LABEL_KEY

    # Shorter state and action vectors will be padded to these dimensions
    max_state_dim: int = 32
    max_action_dim: int = 32

    # Flow matching parameters: see openpi `PI0Pytorch`
    num_inference_steps: int = 10
    time_sampling_beta_alpha: float = 1.5
    time_sampling_beta_beta: float = 1.0
    time_sampling_scale: float = 0.999
    time_sampling_offset: float = 0.001
    min_period: float = 4e-3
    max_period: float = 4.0

    # Relative actions: converts absolute actions to relative (relative to state).
    use_relative_actions: bool = False
    # Joint names to exclude from relative (kept absolute). Empty list = all dims relative.
    relative_exclude_joints: list[str] = field(default_factory=lambda: ["gripper"])
    # Populated at runtime from dataset metadata by make_policy.
    action_feature_names: list[str] | None = None

    # Real-Time Chunking (RTC) configuration
    rtc_config: RTCConfig | None = None
    # Maximum clean action-prefix length sampled during training. Zero disables trained RTC.
    rtc_training_max_delay: int = 0

    image_resolution: tuple[int, int] = (
        DEFAULT_IMAGE_SIZE,
        DEFAULT_IMAGE_SIZE,
    )  # see openpi `preprocessing_pytorch.py`

    # Add empty images. Used to add empty cameras when no image features are present.
    empty_cameras: int = 0

    tokenizer_max_length: int = 200  # see openpi `__post_init__`
    text_tokenizer_name: str = "google/paligemma-3b-pt-224"

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.QUANTILES,  # Pi0.5 uses quantiles for state
            "ACTION": NormalizationMode.QUANTILES,  # Pi0.5 uses quantiles for action
        }
    )

    # Training settings
    gradient_checkpointing: bool = False  # Enable gradient checkpointing for memory optimization
    compile_model: bool = False  # Whether to use torch.compile for model optimization
    compile_mode: str = "max-autotune"  # Torch compile mode
    device: str | None = None  # Device to use for the model (None = auto-detect)

    # Finetuning settings
    freeze_vision_encoder: bool = False  # Freeze only the vision encoder
    train_expert_only: bool = False  # Freeze entire VLM, train only action expert and projections

    # Optimizer settings: see openpi `AdamW`
    optimizer_lr: float = 2.5e-5  # see openpi `CosineDecaySchedule: peak_lr`
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0

    # Scheduler settings: see openpi `CosineDecaySchedule`
    # Note: These will auto-scale if --steps < scheduler_decay_steps
    # For example, --steps=3000 will scale warmup to 100 and decay to 3000
    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 2.5e-6

    def __post_init__(self):
        super().__post_init__()

        # Validate configuration
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) cannot be greater than chunk_size ({self.chunk_size})"
            )
        if not 0 <= self.rtc_training_max_delay < self.chunk_size:
            raise ValueError(
                "rtc_training_max_delay must satisfy "
                f"0 <= delay < chunk_size ({self.chunk_size}), got {self.rtc_training_max_delay}"
            )

        if self.paligemma_variant not in ["gemma_300m", "gemma_2b"]:
            raise ValueError(f"Invalid paligemma_variant: {self.paligemma_variant}")

        if self.action_expert_variant not in ["gemma_300m", "gemma_2b"]:
            raise ValueError(f"Invalid action_expert_variant: {self.action_expert_variant}")

        if self.dtype not in [torch.bfloat16, torch.float32]:
            raise ValueError(f"Invalid dtype: {self.dtype}")

        if self.memory_frames < 1:
            raise ValueError("memory_frames must be at least 1")
        if self.memory_stride < 1:
            raise ValueError("memory_stride must be at least 1")
        if self.memory_temporal_attention_every < 1:
            raise ValueError("memory_temporal_attention_every must be at least 1")

        # Always converted (even with use_tactile off) so the config stays JSON-serializable.
        for name in ("tactile_pos_xyz", "tactile_coverage_mask", "tactile_scales_xyz", "tactile_signal_rotation"):
            if isinstance(getattr(self, name), (list, tuple)):
                setattr(self, name, _to_builtin(getattr(self, name)))
        if self.use_tactile:
            self._validate_tactile()
        if isinstance(self.stop_token_ids, tuple):
            self.stop_token_ids = list(self.stop_token_ids)
        if self.stop_head:
            self._validate_stop_head()

    def _validate_stop_head(self) -> None:
        ids = self.stop_token_ids
        if (
            not isinstance(ids, list)
            or len(ids) != 2
            or not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in ids)
            or ids[0] == ids[1]
        ):
            raise ValueError(f"stop_head=True requires stop_token_ids = [continue_id, stop_id], two distinct "
                             f"non-negative token ids, got {ids!r}")
        if not _is_finite_number(self.stop_loss_weight) or self.stop_loss_weight < 0:
            raise ValueError(f"stop_loss_weight must be a finite number >= 0, got {self.stop_loss_weight!r}")
        if not _is_finite_number(self.stop_pos_weight) or self.stop_pos_weight <= 0:
            raise ValueError(f"stop_pos_weight must be a finite number > 0, got {self.stop_pos_weight!r}")
        if not isinstance(self.stop_label_key, str) or not self.stop_label_key:
            raise ValueError("stop_label_key must be a non-empty string")
        if self.train_expert_only:
            raise ValueError("stop_head=True cannot be trained with train_expert_only=True (the VLM is frozen)")

    def _validate_tactile(self) -> None:
        """Check the tactile fields. Called only when `use_tactile` is True."""
        required = (
            "tactile_bundle",
            "tactile_bundle_sha256",
            "tactile_bundle_config_sha256",
            "tactile_latent_dim",
            "tactile_tubelet_size",
            "tactile_modality",
            "tactile_measurement",
            "tactile_pos_xyz",
            "tactile_coverage_mask",
            "tactile_scales_xyz",
            "tactile_signal_rotation",
        )
        missing = [name for name in required if getattr(self, name) is None]
        if missing:
            raise ValueError(f"use_tactile=True requires these fields to be set: {', '.join(missing)}")

        if not isinstance(self.tactile_bundle, str) or not self.tactile_bundle.strip():
            raise ValueError(f"tactile_bundle must be a non-empty path, got {self.tactile_bundle!r}")
        for name, file in (("tactile_bundle_sha256", "encoder.pt"), ("tactile_bundle_config_sha256", "config.json")):
            value = getattr(self, name)
            if not isinstance(value, str) or not _SHA256_HEX.fullmatch(value):
                raise ValueError(
                    f"{name} must be the sha256 of the bundle's {file} as 64 lowercase hex characters, "
                    f"got {value!r} of type {type(value).__name__}"
                )

        pair = (self.tactile_modality, self.tactile_measurement)
        if pair not in TACTILE_MODALITY_MEASUREMENTS:
            raise ValueError(
                f"(tactile_modality, tactile_measurement) must be one of {TACTILE_MODALITY_MEASUREMENTS}, "
                f"got {pair}. Three axes on 'visuotactile' are not allowed: that branch was pretrained "
                "with XY = 0."
            )

        for name in ("tactile_latent_dim", "tactile_tubelet_size", "tactile_queries", "tactile_window"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {value!r} of type {type(value).__name__}")
        # Divisibility also implies tactile_window >= tactile_tubelet_size.
        if self.tactile_window % self.tactile_tubelet_size:
            raise ValueError(
                f"tactile_window ({self.tactile_window}) must be a multiple of tactile_tubelet_size "
                f"({self.tactile_tubelet_size})"
            )

        if self.tactile_finger not in TACTILE_FINGERS:
            raise ValueError(f"tactile_finger must be one of {TACTILE_FINGERS}, got {self.tactile_finger!r}")

        positions = self.tactile_pos_xyz
        if not isinstance(positions, (list, tuple)) or not positions:
            raise ValueError("tactile_pos_xyz must be a non-empty list of [x, y, z] points")
        for index, point in enumerate(positions):
            if (
                not isinstance(point, (list, tuple))
                or len(point) != 3
                or not all(_is_finite_number(value) for value in point)
            ):
                detail = _bad_value(point) if isinstance(point, (list, tuple)) else f" of type {type(point).__name__}"
                raise ValueError(
                    f"tactile_pos_xyz[{index}] must be a list of 3 finite numbers, got {point!r}{detail}"
                )
        num_points = len(positions)

        mask = self.tactile_coverage_mask
        if not isinstance(mask, (list, tuple)) or len(mask) != num_points:
            raise ValueError(
                f"tactile_coverage_mask must be a list of {num_points} booleans (one per point in "
                f"tactile_pos_xyz), got {mask!r}"
            )
        bad = next((value for value in mask if not isinstance(value, bool)), None)
        if bad is not None:
            raise ValueError(
                f"tactile_coverage_mask must contain only booleans, got {bad!r} of type {type(bad).__name__}"
            )
        if not any(mask):
            raise ValueError("tactile_coverage_mask must mark at least one point as covered")

        scales = self.tactile_scales_xyz
        if (
            not isinstance(scales, (list, tuple))
            or len(scales) != 3
            or not all(_is_finite_number(value) and value > 0 for value in scales)
        ):
            detail = _bad_value(scales) if isinstance(scales, (list, tuple)) else ""
            raise ValueError(f"tactile_scales_xyz must be 3 finite numbers > 0, got {scales!r}{detail}")

        rotation = self.tactile_signal_rotation
        if (
            not isinstance(rotation, (list, tuple))
            or len(rotation) != 3
            or not all(isinstance(row, (list, tuple)) and len(row) == 3 for row in rotation)
            or not all(_is_finite_number(value) for row in rotation for value in row)
        ):
            rows_ok = isinstance(rotation, (list, tuple)) and all(isinstance(row, (list, tuple)) for row in rotation)
            detail = _bad_value([v for row in rotation for v in row]) if rows_ok else ""
            raise ValueError(f"tactile_signal_rotation must be a 3x3 list of finite numbers, got {rotation!r}{detail}")
        orthonormal = all(
            abs(sum(rotation[i][k] * rotation[j][k] for k in range(3)) - (i == j)) <= ROTATION_ATOL
            for i in range(3)
            for j in range(3)
        )
        (a, b, c), (d, e, f), (g, h, i) = rotation
        determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
        if not orthonormal or abs(determinant - 1.0) > ROTATION_ATOL:
            raise ValueError(f"tactile_signal_rotation must be a proper rotation (orthonormal, det +1), got {rotation!r}")
        if any(abs(value - expected) > ROTATION_ATOL for value, expected in zip((c, f, g, h, i), (0, 0, 0, 0, 1))):
            raise ValueError(
                "tactile_signal_rotation must keep Z as the third channel (third row and column [0, 0, 1]), "
                f"got {rotation!r}"
            )

    def validate_features(self) -> None:
        """Validate and set up input/output features."""
        if self.input_features is None or self.output_features is None:
            raise ValueError(
                "input_features and output_features must be resolved (e.g. from the dataset) "
                "before calling validate_features()"
            )
        for i in range(self.empty_cameras):
            key = OBS_IMAGES + f".empty_camera_{i}"
            empty_camera = PolicyFeature(
                type=FeatureType.VISUAL,
                shape=(3, *self.image_resolution),  # Use configured image resolution
            )
            self.input_features[key] = empty_camera

        if OBS_STATE not in self.input_features:
            state_feature = PolicyFeature(
                type=FeatureType.STATE,
                shape=(self.max_state_dim,),  # Padded to max_state_dim
            )
            self.input_features[OBS_STATE] = state_feature

        if ACTION not in self.output_features:
            action_feature = PolicyFeature(
                type=FeatureType.ACTION,
                shape=(self.max_action_dim,),  # Padded to max_action_dim
            )
            self.output_features[ACTION] = action_feature

        if self.use_tactile:
            # Re-check in case the fields were changed after construction (e.g. a deploy override).
            self._validate_tactile()
            # Typed STATE by `dataset_to_policy_features`; only the key and shape are checked here.
            tactile_feature = self.input_features.get(TACTILE_GELSIGHT_KEY)
            if tactile_feature is None:
                raise ValueError(
                    f"use_tactile=True requires the input feature '{TACTILE_GELSIGHT_KEY}'; "
                    f"available input features: {sorted(self.input_features)}"
                )
            expected_shape = (len(self.tactile_pos_xyz), 3)
            if tuple(tactile_feature.shape) != expected_shape:
                raise ValueError(
                    f"'{TACTILE_GELSIGHT_KEY}' must have shape {expected_shape} (len(tactile_pos_xyz), 3), "
                    f"got {tuple(tactile_feature.shape)}"
                )

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def image_observation_delta_indices(self) -> list[int] | None:
        if not self.use_visual_memory:
            return None
        horizon = (self.memory_frames - 1) * self.memory_stride
        return list(range(-horizon, 1, self.memory_stride))

    @property
    def state_observation_delta_indices(self) -> list[int] | None:
        if not self.use_proprioceptive_memory:
            return None
        horizon = (self.memory_frames - 1) * self.memory_stride
        return list(range(-horizon, 1, self.memory_stride))

    @property
    def tactile_observation_key(self) -> str | None:
        """Dataset key that gets the tactile window (read by ``datasets.factory.resolve_delta_timestamps``)."""
        return TACTILE_GELSIGHT_KEY if self.use_tactile else None

    @property
    def tactile_observation_delta_indices(self) -> list[int] | None:
        """Frame offsets of the tactile window: the last `tactile_window` frames ending at 0."""
        if not self.use_tactile:
            return None
        return list(range(-(self.tactile_window - 1), 1))

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
