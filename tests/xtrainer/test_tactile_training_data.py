"""Training data path for GelSight (plan tasks 4/5): tactile window from the dataset, no normalization."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")

from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature  # noqa: E402
from lerobot.datasets.factory import resolve_delta_timestamps  # noqa: E402
from lerobot.policies.pi05 import processor_pi05  # noqa: E402
from lerobot.policies.pi05.configuration_pi05 import TACTILE_GELSIGHT_KEY, PI05Config  # noqa: E402
from lerobot.processor import NormalizerProcessorStep, ProcessorStep  # noqa: E402
from lerobot.processor.converters import create_transition  # noqa: E402
from lerobot.lerobot_types import TransitionKey  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402

FPS = 21
CAMERAS = ("observation.images.top", "observation.images.left_wrist")


def config(use_tactile=True, **overrides):
    inputs = {key: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 8, 8)) for key in CAMERAS}
    inputs[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(7,))
    kwargs = dict(device="cpu", input_features=inputs,
                  output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,))})
    if use_tactile:
        inputs[TACTILE_GELSIGHT_KEY] = PolicyFeature(type=FeatureType.STATE, shape=(63, 3))
        kwargs.update(
            use_tactile=True, tactile_bundle="unused", tactile_bundle_sha256="0" * 64,
            tactile_bundle_config_sha256="1" * 64, tactile_latent_dim=768, tactile_tubelet_size=2,
            tactile_modality="magnetic", tactile_measurement="xyz",
            tactile_pos_xyz=[[(i % 9 - 4) * 0.17, (i // 9 - 3) * 0.17, 0.0] for i in range(63)],
            tactile_coverage_mask=[True] * 63, tactile_scales_xyz=[1.0, 1.0, 36.0],
            tactile_signal_rotation=[[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
        )
    kwargs.update(overrides)
    return PI05Config(**kwargs)


def metadata(tactile=True):
    features = {key: {"dtype": "video", "shape": [8, 8, 3]} for key in CAMERAS}
    features.update({OBS_STATE: {"dtype": "float32", "shape": [7]}, ACTION: {"dtype": "float32", "shape": [7]},
                     "phase_index": {"dtype": "int64", "shape": [1]}, "timestamp": {"dtype": "float32", "shape": [1]}})
    if tactile:
        features[TACTILE_GELSIGHT_KEY] = {"dtype": "float32", "shape": [63, 3]}
    return SimpleNamespace(features=features, fps=FPS)


# ---------------------------------------------------------------- delta timestamps


def test_tactile_key_gets_its_window():
    cfg = config()
    deltas = resolve_delta_timestamps(cfg, metadata())
    assert deltas[TACTILE_GELSIGHT_KEY] == [i / FPS for i in range(-15, 1)]
    assert len(deltas[TACTILE_GELSIGHT_KEY]) == cfg.tactile_window
    # Everything else keeps the single-frame Pi05 behaviour.
    assert deltas[ACTION] == [i / FPS for i in range(cfg.chunk_size)]
    assert set(deltas) == {TACTILE_GELSIGHT_KEY, ACTION}


def test_window_follows_the_config():
    cfg = config(tactile_window=8)
    assert resolve_delta_timestamps(cfg, metadata())[TACTILE_GELSIGHT_KEY] == [i / FPS for i in range(-7, 1)]


def test_window_follows_a_rename_map():
    meta = metadata()
    meta.features["observation.gel"] = meta.features.pop(TACTILE_GELSIGHT_KEY)
    deltas = resolve_delta_timestamps(config(), meta, rename_map={"observation.gel": TACTILE_GELSIGHT_KEY})
    assert deltas["observation.gel"] == [i / FPS for i in range(-15, 1)]


def test_tactile_policy_needs_the_dataset_feature():
    with pytest.raises(ValueError, match="no such feature"):
        resolve_delta_timestamps(config(), metadata(tactile=False))


def test_disabled_tactile_leaves_the_key_alone():
    deltas = resolve_delta_timestamps(config(use_tactile=False), metadata())
    assert TACTILE_GELSIGHT_KEY not in deltas


# ---------------------------------------------------------------- normalization


class NoTokenizer(ProcessorStep):
    """Stands in for the PaliGemma tokenizer step (no download in unit tests)."""

    def __init__(self, **kwargs):
        pass

    def __call__(self, transition):
        return transition

    def transform_features(self, features):
        return features


def stats():
    # LeRobot keeps per-channel stats for the [63, 3] feature; values like the real dataset's.
    tactile = {"q01": torch.tensor([-0.3, -0.3, 0.0]), "q99": torch.tensor([0.3, 0.3, 29.2]),
               "mean": torch.tensor([0.0, 0.0, 2.0]), "std": torch.tensor([0.1, 0.1, 6.0]),
               "min": torch.tensor([-1.0, -1.0, 0.0]), "max": torch.tensor([1.0, 1.0, 60.0])}
    return {
        OBS_STATE: {"q01": -torch.ones(7), "q99": torch.ones(7) * 3, "mean": torch.zeros(7), "std": torch.ones(7)},
        ACTION: {"q01": -torch.ones(7), "q99": torch.ones(7) * 3, "mean": torch.zeros(7), "std": torch.ones(7)},
        TACTILE_GELSIGHT_KEY: tactile,
    }


def normalizer(cfg, monkeypatch):
    monkeypatch.setattr(processor_pi05, "TokenizerProcessorStep", NoTokenizer)
    pre, _ = processor_pi05.make_pi05_pre_post_processors(cfg, dataset_stats=stats())
    steps = [step for step in pre.steps if isinstance(step, NormalizerProcessorStep)]
    assert len(steps) == 1
    return steps[0]


def test_tactile_is_not_normalized(monkeypatch):
    cfg = config()
    assert cfg.normalization_mapping["STATE"] == NormalizationMode.QUANTILES  # the default that would hit it
    step = normalizer(cfg, monkeypatch)
    assert TACTILE_GELSIGHT_KEY not in step.features
    window = torch.rand(2, 16, 63, 3) * 4
    state = torch.ones(2, 7)
    out = step(create_transition(observation={TACTILE_GELSIGHT_KEY: window.clone(), OBS_STATE: state},
                                 action=torch.ones(2, 7)))
    torch.testing.assert_close(out[TransitionKey.OBSERVATION][TACTILE_GELSIGHT_KEY], window, rtol=0, atol=0)
    # State and action are still normalized as before: 1 in [-1, 3] -> 0.
    torch.testing.assert_close(out[TransitionKey.OBSERVATION][OBS_STATE], torch.zeros(2, 7))
    torch.testing.assert_close(out[TransitionKey.ACTION], torch.zeros(2, 7))


def test_resumed_normalizer_still_skips_tactile(monkeypatch):
    step = normalizer(config(), monkeypatch)
    config_dict = step.get_config()
    assert TACTILE_GELSIGHT_KEY not in config_dict["features"]
    assert not any(name.startswith(TACTILE_GELSIGHT_KEY) for name in step.state_dict())  # no tactile stats saved
    # lerobot_train --resume reloads the saved step with features rebuilt from the policy config
    # (tactile included) and the saved state: tactile must still pass through unchanged.
    cfg = config()
    reloaded = NormalizerProcessorStep(features={**cfg.input_features, **cfg.output_features},
                                       norm_map=cfg.normalization_mapping)
    reloaded.load_state_dict(step.state_dict())
    assert TACTILE_GELSIGHT_KEY in reloaded.features
    window = torch.rand(1, 16, 63, 3)
    out = reloaded(create_transition(observation={TACTILE_GELSIGHT_KEY: window.clone(), OBS_STATE: torch.ones(1, 7)},
                                     action=torch.ones(1, 7)))
    torch.testing.assert_close(out[TransitionKey.OBSERVATION][TACTILE_GELSIGHT_KEY], window, rtol=0, atol=0)


def test_untouched_normalizer_without_tactile(monkeypatch):
    step = normalizer(config(use_tactile=False), monkeypatch)
    assert set(step.features) == {*CAMERAS, OBS_STATE, ACTION}
