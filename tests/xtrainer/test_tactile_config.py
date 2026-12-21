"""Tactile switches of PI05Config (doc/archive/tactile_integration.md, task 1)."""
import json
import math
from pathlib import Path

import draccus
import numpy as np
import pytest
import yaml

from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
from lerobot.configs.parser import _flatten_to_cli_args
from lerobot.policies.pi05.configuration_pi05 import (
    TACTILE_FINGERS,
    TACTILE_GELSIGHT_KEY,
    PI05Config,
)

ROOT = Path(__file__).resolve().parents[2]
SHA = "0123456789abcdef" * 4
CONFIG_SHA = "fedcba9876543210" * 4
LATENT_DIM, TUBELET = 384, 2
RADIUS_MM = 12.2
CONTRACT_ROTATION = ((0, 1, 0), (-1, 0, 0), (0, 0, 1))  # tactile.json geometry.calibration.rotation


def gelsight_positions():
    """Canonical positions of the 9x7 marker grid, as in configs/xtrainer/tactile.json."""
    points = []
    for row in range(7):
        for col in range(9):
            u, v = (col - 4) * 1.8, (row - 3) * 1.8
            points.append([v / RADIUS_MM, -u / RADIUS_MM, 0.0])
    return points


def tactile_kwargs(**overrides):
    kwargs = dict(
        device="cpu",
        use_tactile=True,
        tactile_bundle="checkpoints/lingbot-touch-tiny",
        tactile_bundle_sha256=SHA,
        tactile_bundle_config_sha256=CONFIG_SHA,
        tactile_latent_dim=LATENT_DIM,
        tactile_tubelet_size=TUBELET,
        tactile_modality="visuotactile",
        tactile_measurement="z",
        tactile_pos_xyz=gelsight_positions(),
        tactile_coverage_mask=[True] * 63,
        tactile_scales_xyz=[1.0, 1.0, 20.0],
        tactile_signal_rotation=[list(row) for row in CONTRACT_ROTATION],
    )
    kwargs.update(overrides)
    return kwargs


def features(tactile_shape=(63, 3)):
    inputs = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(7,)),
        "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
        "observation.images.left_wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
    }
    if tactile_shape is not None:
        inputs[TACTILE_GELSIGHT_KEY] = PolicyFeature(type=FeatureType.STATE, shape=tactile_shape)
    outputs = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    return inputs, outputs


def test_grid_matches_contract():
    points = gelsight_positions()
    assert len(points) == 63
    assert points[4 + 3 * 9] == [0.0, 0.0, 0.0]  # centre marker
    assert math.isclose(max(abs(p[0]) for p in points), 5.4 / RADIUS_MM)
    assert math.isclose(max(abs(p[1]) for p in points), 7.2 / RADIUS_MM)


def test_defaults_unchanged():
    config = PI05Config(device="cpu")
    assert config.use_tactile is False
    assert config.tactile_bundle is None and config.tactile_bundle_sha256 is None
    assert config.tactile_modality is None and config.tactile_measurement is None
    assert (config.tactile_queries, config.tactile_window, config.tactile_finger) == (8, 16, "index")
    assert config.tactile_pos_xyz is None and config.tactile_coverage_mask is None
    assert config.tactile_scales_xyz is None and config.tactile_signal_rotation is None
    assert config.tactile_bundle_config_sha256 is None
    assert config.tactile_latent_dim is None and config.tactile_tubelet_size is None
    assert config.tactile_observation_delta_indices is None
    assert config.observation_delta_indices is None
    assert TACTILE_FINGERS == ("thumb", "index", "middle", "ring", "pinky")


def test_disabled_skips_validation():
    # Partial or invalid tactile values are ignored while the switch is off.
    config = PI05Config(
        device="cpu", tactile_modality="visuotactile", tactile_measurement="xyz",
        tactile_window=3, tactile_finger="foot", tactile_bundle_sha256="nope",
        tactile_coverage_mask=[False],
    )
    inputs, outputs = features(tactile_shape=None)
    config.input_features, config.output_features = inputs, outputs
    config.validate_features()
    assert TACTILE_GELSIGHT_KEY not in config.input_features
    assert config.tactile_observation_delta_indices is None


@pytest.mark.parametrize("modality,measurement", [("visuotactile", "z"), ("magnetic", "xyz")])
def test_valid_enabled(modality, measurement):
    config = PI05Config(**tactile_kwargs(tactile_modality=modality, tactile_measurement=measurement))
    assert config.tactile_observation_delta_indices == list(range(-15, 1))
    assert len(config.tactile_observation_delta_indices) == 16
    assert config.observation_delta_indices is None


def test_delta_indices_follow_window():
    config = PI05Config(**tactile_kwargs(tactile_window=4))
    assert config.tactile_observation_delta_indices == [-3, -2, -1, 0]


@pytest.mark.parametrize("name", [
    "tactile_bundle", "tactile_bundle_sha256", "tactile_bundle_config_sha256", "tactile_latent_dim",
    "tactile_tubelet_size", "tactile_modality", "tactile_measurement", "tactile_pos_xyz", "tactile_coverage_mask", "tactile_scales_xyz", "tactile_signal_rotation",
])
def test_missing_field(name):
    with pytest.raises(ValueError, match=name):
        PI05Config(**tactile_kwargs(**{name: None}))


def test_empty_bundle_path():
    with pytest.raises(ValueError, match="tactile_bundle"):
        PI05Config(**tactile_kwargs(tactile_bundle="  "))


@pytest.mark.parametrize("name", ["tactile_bundle_sha256", "tactile_bundle_config_sha256"])
@pytest.mark.parametrize("sha", [SHA.upper(), SHA[:-1], SHA + "0", "g" * 64, SHA + "\n", "", 123])
def test_bad_sha(name, sha):
    with pytest.raises(ValueError, match=name):
        PI05Config(**tactile_kwargs(**{name: sha}))


@pytest.mark.parametrize("name", ["tactile_latent_dim", "tactile_tubelet_size"])
@pytest.mark.parametrize("value", [0, -1, True, "2", 2.0])
def test_bad_bundle_ints(name, value):
    with pytest.raises(ValueError, match=name):
        PI05Config(**tactile_kwargs(**{name: value}))


def test_window_must_be_multiple_of_tubelet():
    with pytest.raises(ValueError, match="multiple of tactile_tubelet_size"):
        PI05Config(**tactile_kwargs(tactile_window=16, tactile_tubelet_size=3))
    with pytest.raises(ValueError, match="tactile_window"):  # window < tubelet
        PI05Config(**tactile_kwargs(tactile_window=2, tactile_tubelet_size=4))
    config = PI05Config(**tactile_kwargs(tactile_window=18, tactile_tubelet_size=3))
    assert config.tactile_observation_delta_indices == list(range(-17, 1))
    PI05Config(**tactile_kwargs(tactile_window=1, tactile_tubelet_size=1))


def test_fingers_match_lingbot():
    interfaces = pytest.importorskip("data_interfaces.interfaces")
    assert tuple(interfaces.FINGER_ORDER) == TACTILE_FINGERS


@pytest.mark.parametrize("modality,measurement", [
    ("visuotactile", "xyz"), ("magnetic", "z"), ("pressure", "z"), ("visuotactile", "rgb"),
])
def test_bad_modality_measurement(modality, measurement):
    with pytest.raises(ValueError, match="tactile_modality"):
        PI05Config(**tactile_kwargs(tactile_modality=modality, tactile_measurement=measurement))


@pytest.mark.parametrize("finger", ["Index", "left_index", ""])
def test_bad_finger(finger):
    with pytest.raises(ValueError, match="tactile_finger"):
        PI05Config(**tactile_kwargs(tactile_finger=finger))


@pytest.mark.parametrize("window", [0, 1, 3, 15, -2, True, 16.0])
def test_bad_window(window):
    with pytest.raises(ValueError, match="tactile_window"):
        PI05Config(**tactile_kwargs(tactile_window=window))


@pytest.mark.parametrize("queries", [0, -1, True, "8"])
def test_bad_queries(queries):
    with pytest.raises(ValueError, match="tactile_queries"):
        PI05Config(**tactile_kwargs(tactile_queries=queries))


def _replace_point(point):
    positions = gelsight_positions()
    positions[5] = point
    return positions


@pytest.mark.parametrize("positions", [
    [],
    _replace_point([0.0, 0.0]),
    _replace_point([0.0, 0.0, 0.0, 0.0]),
    _replace_point([0.0, float("nan"), 0.0]),
    _replace_point([0.0, float("inf"), 0.0]),
    _replace_point([True, 0.0, 0.0]),
    _replace_point(["0", 0.0, 0.0]),
    _replace_point(0.0),
])
def test_bad_positions(positions):
    mask = [True] * max(len(positions), 1)
    with pytest.raises(ValueError, match="tactile_pos_xyz"):
        PI05Config(**tactile_kwargs(tactile_pos_xyz=positions, tactile_coverage_mask=mask))


@pytest.mark.parametrize("mask", [[False] * 63, [True] * 62, [True] * 64, [1] * 63, [True] * 62 + [0]])
def test_bad_coverage(mask):
    with pytest.raises(ValueError, match="tactile_coverage_mask"):
        PI05Config(**tactile_kwargs(tactile_coverage_mask=mask))


def test_partial_coverage_ok():
    PI05Config(**tactile_kwargs(tactile_coverage_mask=[False] + [True] * 62))


@pytest.mark.parametrize("scales", [
    [1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, -1.0, 1.0],
    [1.0, 1.0, float("inf")], [1.0, 1.0, float("nan")], [True, 1.0, 1.0],
])
def test_bad_scales(scales):
    with pytest.raises(ValueError, match="tactile_scales_xyz"):
        PI05Config(**tactile_kwargs(tactile_scales_xyz=scales))


@pytest.mark.parametrize("shape", [(63, 3), [63, 3]])
def test_validate_features_ok(shape):
    config = PI05Config(**tactile_kwargs())
    config.input_features, config.output_features = features(tactile_shape=shape)
    config.validate_features()
    assert config.input_features[TACTILE_GELSIGHT_KEY].type is FeatureType.STATE


def test_validate_features_missing_key():
    config = PI05Config(**tactile_kwargs())
    config.input_features, config.output_features = features(tactile_shape=None)
    with pytest.raises(ValueError, match=TACTILE_GELSIGHT_KEY):
        config.validate_features()


@pytest.mark.parametrize("shape", [(62, 3), (63,), (189,), (63, 2), (16, 63, 3)])
def test_validate_features_wrong_shape(shape):
    config = PI05Config(**tactile_kwargs())
    config.input_features, config.output_features = features(tactile_shape=shape)
    with pytest.raises(ValueError, match="shape"):
        config.validate_features()


def test_validate_features_rechecks_fields():
    config = PI05Config(device="cpu")
    config.use_tactile = True  # switched on after construction without the required fields
    config.input_features, config.output_features = features()
    with pytest.raises(ValueError, match="tactile_bundle"):
        config.validate_features()


def test_save_load_round_trip(tmp_path):
    config = PI05Config(**tactile_kwargs(
        tactile_modality="magnetic", tactile_measurement="xyz", tactile_queries=4,
        tactile_window=8, tactile_finger="thumb",
        tactile_coverage_mask=[False] + [True] * 62, tactile_scales_xyz=[1.0, 1.0, 25],
    ))
    config.input_features, config.output_features = features()
    config._save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["type"] == "pi05" and saved["use_tactile"] is True
    assert saved["tactile_pos_xyz"] == gelsight_positions()

    loaded = PreTrainedConfig.from_pretrained(tmp_path)
    assert isinstance(loaded, PI05Config)
    for name in ("use_tactile", "tactile_bundle", "tactile_bundle_sha256", "tactile_bundle_config_sha256",
                 "tactile_latent_dim", "tactile_tubelet_size", "tactile_modality",
                 "tactile_measurement", "tactile_queries", "tactile_window", "tactile_finger",
                 "tactile_coverage_mask", "tactile_scales_xyz"):
        assert getattr(loaded, name) == getattr(config, name), name
    assert loaded.tactile_pos_xyz == gelsight_positions()
    assert all(isinstance(v, float) for p in loaded.tactile_pos_xyz for v in p)
    assert tuple(loaded.input_features[TACTILE_GELSIGHT_KEY].shape) == (63, 3)
    assert loaded.tactile_observation_delta_indices == list(range(-7, 1))
    loaded.validate_features()


def test_round_trip_disabled(tmp_path):
    config = PI05Config(device="cpu")
    config._save_pretrained(tmp_path)
    loaded = PI05Config.from_pretrained(tmp_path)
    assert loaded.use_tactile is False and loaded.tactile_pos_xyz is None
    assert loaded.tactile_observation_delta_indices is None


def test_loads_old_config_without_tactile_fields(tmp_path):
    # Checkpoints saved before task 1 have no tactile keys and must still load, switched off.
    config = PI05Config(device="cpu")
    config._save_pretrained(tmp_path)
    path = tmp_path / "config.json"
    data = json.loads(path.read_text())
    for key in [k for k in data if k.startswith("tactile_") or k == "use_tactile"]:
        del data[key]
    path.write_text(json.dumps(data))
    loaded = PreTrainedConfig.from_pretrained(tmp_path)
    assert loaded.use_tactile is False and loaded.tactile_observation_delta_indices is None


def _yaml_policy(tmp_path, **overrides):
    policy = yaml.safe_load((ROOT / "configs/xtrainer/train_pi05.yaml").read_text())["policy"]
    assert policy.pop("type") == "pi05"
    policy.pop("path")  # handled by TrainPipelineConfig (--policy.path), not a config field
    policy["device"] = "cpu"
    policy.update(overrides)
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    with draccus.config_type("json"):
        return draccus.parse(PI05Config, str(path), args=[])


def test_train_yaml_keeps_tactile_off(tmp_path):
    config = _yaml_policy(tmp_path)
    assert config.use_tactile is False
    assert config.tactile_observation_delta_indices is None


def test_train_yaml_can_enable_tactile(tmp_path):
    kwargs = tactile_kwargs()
    kwargs.pop("device")
    config = _yaml_policy(tmp_path, **kwargs)
    assert config.use_tactile is True
    assert config.tactile_pos_xyz == gelsight_positions()
    # draccus wraps the __post_init__ ValueError in a ParsingError.
    with pytest.raises(draccus.utils.ParsingError) as error:
        _yaml_policy(tmp_path, **{**kwargs, "tactile_bundle_sha256": None})
    assert isinstance(error.value.__cause__, ValueError)
    assert "tactile_bundle_sha256" in str(error.value.__cause__)


@pytest.mark.parametrize(
    "rotation",
    [
        [[0, 1], [-1, 0], [0, 0, 1]],  # ragged
        [[0, 1, 0], [-1, 0, 0]],  # 2x3
        [[0, 1, 0], [-1, 0, 0], [0, 0, math.nan]],  # non-finite
        [[0, 1, 0], [-1, 0, 0], [0, 0, True]],  # bool
        [[2, 0, 0], [0, 1, 0], [0, 0, 1]],  # not orthonormal
        [[0, 1, 0], [1, 0, 0], [0, 0, 1]],  # mirror, det -1
        [[1, 0, 0], [0, 0, 1], [0, 1, 0]],  # swaps Z out (det -1)
        [[1, 0, 0], [0, 0, -1], [0, 1, 0]],  # proper rotation that moves Z
    ],
)
def test_bad_signal_rotation(rotation):
    with pytest.raises(ValueError, match="tactile_signal_rotation"):
        PI05Config(**tactile_kwargs(tactile_signal_rotation=rotation))


def test_signal_rotation_maps_stored_shear_like_positions():
    """[X, Y] = R @ [dx, dy] must use the same axes as the positions: x = +image y, y = -image x."""
    config = PI05Config(**tactile_kwargs())
    rot = config.tactile_signal_rotation
    dx, dy = 0.3, -0.7
    assert [sum(rot[i][j] * v for j, v in enumerate((dx, dy, 0.0))) for i in range(2)] == [dy, -dx]
    # Marker (row 3, col 5) is one pitch along +image x from the centre: canonical (0, -1.8/r).
    assert config.tactile_pos_xyz[3 * 9 + 5][:2] == [0.0, -1.8 / RADIUS_MM]


def test_signal_rotation_round_trip(tmp_path):
    config = PI05Config(**tactile_kwargs())
    config._save_pretrained(tmp_path)
    loaded = PreTrainedConfig.from_pretrained(tmp_path)
    assert loaded.tactile_signal_rotation == [list(row) for row in CONTRACT_ROTATION]


@pytest.mark.parametrize("value,ok", [(1 + 1e-9, True), (1 - 1e-9, True), (1 + 1e-3, False)])
def test_signal_rotation_z_tolerance(value, ok):
    rotation = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, value]]
    if ok:
        PI05Config(**tactile_kwargs(tactile_signal_rotation=rotation))
    else:
        with pytest.raises(ValueError, match="tactile_signal_rotation"):
            PI05Config(**tactile_kwargs(tactile_signal_rotation=rotation))
    off_axis = [[0.0, 1.0, 1e-9], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]  # tiny Z leak within tolerance
    PI05Config(**tactile_kwargs(tactile_signal_rotation=off_axis))


def test_numpy_scalars_are_accepted_and_serialize(tmp_path):
    positions = np.asarray(gelsight_positions(), dtype=np.float32)
    config = PI05Config(**tactile_kwargs(
        tactile_pos_xyz=[list(point) for point in positions],  # lists of np.float32
        tactile_coverage_mask=[np.bool_(True)] * 63,
        tactile_scales_xyz=[np.float64(1.0), np.float32(1.0), np.int64(20)],
        tactile_signal_rotation=[[np.float64(v) for v in row] for row in CONTRACT_ROTATION],
    ))
    assert all(type(v) is float for p in config.tactile_pos_xyz for v in p)
    assert all(type(v) is bool for v in config.tactile_coverage_mask)
    assert config.tactile_scales_xyz == [1.0, 1.0, 20.0] and all(type(v) is float for v in config.tactile_scales_xyz)
    assert all(type(v) is float for row in config.tactile_signal_rotation for v in row)

    config._save_pretrained(tmp_path)
    loaded = PreTrainedConfig.from_pretrained(tmp_path)
    assert loaded.tactile_pos_xyz == positions.astype(float).tolist()
    assert loaded.tactile_coverage_mask == [True] * 63
    assert loaded.tactile_scales_xyz == [1.0, 1.0, 20.0]
    # Converted even when the switch is off, so the config always saves.
    (tmp_path / "off").mkdir()
    PI05Config(device="cpu", tactile_scales_xyz=[np.float32(1.0)] * 3)._save_pretrained(tmp_path / "off")


@pytest.mark.parametrize("override,name", [
    (dict(tactile_coverage_mask=[np.float32(1.0)] * 63), "tactile_coverage_mask"),
    (dict(tactile_scales_xyz=[np.bool_(True), 1.0, 1.0]), "tactile_scales_xyz"),
    (dict(tactile_scales_xyz=[np.float32("nan"), 1.0, 1.0]), "tactile_scales_xyz"),
])
def test_bad_numpy_values(override, name):
    with pytest.raises(ValueError, match=name):
        PI05Config(**tactile_kwargs(**override))


def test_error_message_names_offending_type():
    with pytest.raises(ValueError, match="offending value '0' of type str"):
        PI05Config(**tactile_kwargs(tactile_pos_xyz=_replace_point(["0", 0.0, 0.0])))
    with pytest.raises(ValueError, match="of type int"):
        PI05Config(**tactile_kwargs(tactile_coverage_mask=[True] * 62 + [1]))


def _base_checkpoint(tmp_path):
    """A saved pi05 config without any tactile key, standing in for lerobot/pi05_base."""
    PI05Config(device="cpu")._save_pretrained(tmp_path)
    path = tmp_path / "config.json"
    data = json.loads(path.read_text())
    for key in [k for k in data if k.startswith("tactile_") or k == "use_tactile"]:
        del data[key]
    path.write_text(json.dumps(data))
    return tmp_path


def test_enable_tactile_through_policy_path_overrides(tmp_path):
    """Real training path: `--policy.path=...` + yaml policy fields flattened to CLI strings (train.py)."""
    base = _base_checkpoint(tmp_path)
    fields = tactile_kwargs(
        tactile_modality="magnetic", tactile_measurement="xyz", tactile_queries=4, tactile_window=6,
        tactile_tubelet_size=3, tactile_finger="thumb", tactile_coverage_mask=[False] + [True] * 62,
        tactile_scales_xyz=[0.5, 1.25, 20.0],
    )
    fields.pop("device")
    loaded = PreTrainedConfig.from_pretrained(base, cli_overrides=_flatten_to_cli_args(fields))
    assert isinstance(loaded, PI05Config)
    for name, value in fields.items():
        assert getattr(loaded, name) == value, name
        assert type(getattr(loaded, name)) is type(value), name
    assert all(type(v) is float for p in loaded.tactile_pos_xyz for v in p)
    assert all(type(v) is bool for v in loaded.tactile_coverage_mask)
    assert all(type(v) is float for v in loaded.tactile_scales_xyz)
    assert all(type(v) is float for row in loaded.tactile_signal_rotation for v in row)
    assert loaded.tactile_observation_delta_indices == list(range(-5, 1))

    # Validation runs on this path too: draccus wraps the __post_init__ ValueError.
    for bad in (dict(tactile_bundle_config_sha256=SHA.upper()), dict(tactile_window=16)):
        with pytest.raises(draccus.utils.ParsingError) as error:
            PreTrainedConfig.from_pretrained(base, cli_overrides=_flatten_to_cli_args({**fields, **bad}))
        assert isinstance(error.value.__cause__, ValueError)
    missing = {k: v for k, v in fields.items() if k != "tactile_latent_dim"}
    with pytest.raises(draccus.utils.ParsingError) as error:
        PreTrainedConfig.from_pretrained(base, cli_overrides=_flatten_to_cli_args(missing))
    assert "tactile_latent_dim" in str(error.value.__cause__)
