"""Check X-Trainer metadata before spending time on GPU training (left arm, optional GelSight)."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import pytest

from scripts.xtrainer.train_pi05 import (
    CAMERA_KEYS,
    JOINT_NAMES,
    STATE_DIM,
    TACTILE_CONTRACT,
    TACTILE_KEY,
    build_command,
    tactile_policy_overrides,
    validate_dataset,
    validate_resume,
)


def dataset(tactile=False):
    features = {key: {"shape": [STATE_DIM], "dtype": "float32", "names": list(JOINT_NAMES)}
                for key in ("action", "observation.state")}
    features.update({key: {"dtype": "video", "shape": [480, 640, 3]} for key in CAMERA_KEYS})
    if tactile:
        features[TACTILE_KEY] = {"dtype": "float32", "shape": [63, 3]}
    stats = {key: {"q01": [-1.0] * STATE_DIM, "q99": [1.0] * STATE_DIM}
             for key in ("action", "observation.state")}
    return {"features": features}, stats


def test_left_arm_contract():
    assert STATE_DIM == 7
    assert CAMERA_KEYS == {"observation.images.top", "observation.images.left_wrist"}
    assert JOINT_NAMES[-1] == "left_gripper.pos" and all(name.startswith("left_") for name in JOINT_NAMES)


def test_valid_dataset():
    validate_dataset(*dataset())
    validate_dataset(*dataset(tactile=True))
    validate_dataset(*dataset(tactile=True), tactile=True)


@pytest.mark.parametrize("problem", ["old_camera", "extra_camera", "right_wrist", "gelsight_video", "channels",
                                     "dimension", "fourteen", "joint_order", "stats_length", "nan",
                                     "quantile_order", "tactile_shape", "tactile_dtype"])
def test_bad_dataset(problem):
    info, stats = dataset(tactile=True)
    features = info["features"]
    if problem == "old_camera":
        features["observation.images.base_0_rgb"] = features.pop("observation.images.top")
    elif problem == "extra_camera":
        features["observation.images.extra"] = features["observation.images.top"]
    elif problem == "right_wrist":
        features["observation.images.right_wrist"] = features["observation.images.top"]
    elif problem == "gelsight_video":
        features["observation.images.gelsight"] = {"dtype": "video", "shape": [240, 320, 3]}
    elif problem == "channels":
        features["observation.images.top"]["shape"] = [3, 480, 640]
    elif problem == "dimension":
        features["action"]["shape"] = [32]
    elif problem == "fourteen":
        features["observation.state"]["shape"] = [14]
    elif problem == "joint_order":
        features["observation.state"]["names"].reverse()
    elif problem == "stats_length":
        stats["action"]["q01"] = [0.0] * 32
    elif problem == "nan":
        stats["action"]["q01"][0] = float("nan")
    elif problem == "quantile_order":
        stats["action"]["q01"][0] = 2.0
    elif problem == "tactile_shape":
        features[TACTILE_KEY]["shape"] = [16, 63, 3]
    elif problem == "tactile_dtype":
        features[TACTILE_KEY]["dtype"] = "float64"
    with pytest.raises(ValueError):
        validate_dataset(info, stats)


def test_tactile_flag_needs_the_feature():
    with pytest.raises(ValueError, match="add_tactile_to_dataset"):
        validate_dataset(*dataset(), tactile=True)


def resume_config(**policy):
    features = {key: {"shape": [3, 480, 640]} for key in CAMERA_KEYS}
    features["observation.state"] = {"shape": [STATE_DIM]}
    cfg = {"policy": {"type": "pi05", "input_features": features,
                      "output_features": {"action": {"shape": [STATE_DIM]}},
                      "action_feature_names": JOINT_NAMES, **policy}}
    return cfg


def test_resume_contract(tmp_path):
    cfg = resume_config()
    path = tmp_path / "train_config.json"
    path.write_text(json.dumps(cfg))
    validate_resume(path)
    for field, value in [("use_relative_actions", True), ("use_visual_memory", True),
                         ("use_proprioceptive_memory", True), ("empty_cameras", 1),
                         ("rtc_config", {"enabled": True}), ("n_obs_steps", 2),
                         ("action_feature_names", list(reversed(JOINT_NAMES))), ("use_tactile", True)]:
        invalid = copy.deepcopy(cfg)
        invalid["policy"][field] = value
        path.write_text(json.dumps(invalid))
        with pytest.raises(ValueError):
            validate_resume(path)
    fourteen = copy.deepcopy(cfg)
    fourteen["policy"]["input_features"]["observation.state"]["shape"] = [14]
    path.write_text(json.dumps(fourteen))
    with pytest.raises(ValueError, match="left-arm"):
        validate_resume(path)

    tactile = resume_config(use_tactile=True)
    tactile["policy"]["input_features"][TACTILE_KEY] = {"shape": [63, 3]}
    path.write_text(json.dumps(tactile))
    validate_resume(path)


# ---------------------------------------------------------------- tactile overrides from the contract


def fake_bundle(tmp_path):
    """A bundle directory whose files match a copy of the real contract (hashes rewritten)."""
    contract = json.loads(TACTILE_CONTRACT.read_text(encoding="utf-8"))
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "encoder.pt").write_bytes(b"weights")
    (bundle / "config.json").write_text("{}")
    contract["encoder"]["bundle"] = str(bundle)
    contract["encoder"]["bundle_sha256"] = hashlib.sha256(b"weights").hexdigest()
    contract["encoder"]["bundle_config_sha256"] = hashlib.sha256(b"{}").hexdigest()
    path = tmp_path / "tactile.json"
    path.write_text(json.dumps(contract))
    return path, contract


def test_overrides_follow_the_contract(tmp_path):
    path, contract = fake_bundle(tmp_path)
    fields = tactile_policy_overrides(path)
    radius = contract["geometry"]["radius_mm_by_modality"][contract["encoder"]["modality"]]
    assert fields["use_tactile"] is True
    assert fields["tactile_modality"] == contract["encoder"]["modality"]
    assert fields["tactile_measurement"] == contract["encoder"]["measurement"]
    assert fields["tactile_latent_dim"] == contract["encoder"]["latent_dim"]
    assert fields["tactile_tubelet_size"] == contract["encoder"]["tubelet_size"]
    assert fields["tactile_window"] == contract["encoder"]["window_frames"]
    assert fields["tactile_scales_xyz"] == contract["signal"]["scales_xyz"]
    assert fields["tactile_signal_rotation"] == contract["geometry"]["calibration"]["rotation"]
    assert len(fields["tactile_pos_xyz"]) == 63 and fields["tactile_coverage_mask"] == [True] * 63
    # contract result: canonical x = v / r, y = -u / r (u along image x, v along image y)
    for index, (x, y, z) in enumerate(fields["tactile_pos_xyz"]):
        row, col = divmod(index, 9)
        u, v = (col - 4) * 1.8, (row - 3) * 1.8
        assert math.isclose(x, v / radius, abs_tol=1e-12)
        assert math.isclose(y, -u / radius, abs_tol=1e-12)
        assert z == 0.0


def test_overrides_build_a_valid_policy_config(tmp_path):
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    path, _ = fake_bundle(tmp_path)
    config = PI05Config(device="cpu", **tactile_policy_overrides(path))
    assert config.tactile_observation_key == TACTILE_KEY
    assert config.tactile_observation_delta_indices == list(range(-15, 1))


def test_overrides_check_the_bundle(tmp_path):
    path, contract = fake_bundle(tmp_path)
    (Path(contract["encoder"]["bundle"]) / "encoder.pt").write_bytes(b"other weights")
    with pytest.raises(ValueError, match="bundle_sha256"):
        tactile_policy_overrides(path)
    (Path(contract["encoder"]["bundle"]) / "encoder.pt").unlink()
    with pytest.raises(FileNotFoundError, match="encoder.pt"):
        tactile_policy_overrides(path)


def test_overrides_refuse_a_draft_contract(tmp_path):
    path, contract = fake_bundle(tmp_path)
    contract["status"] = "draft: not decided"
    path.write_text(json.dumps(contract))
    with pytest.raises(ValueError, match="draft"):
        tactile_policy_overrides(path)


def write_dataset(root, tactile):
    meta = root / "meta"
    meta.mkdir(parents=True)
    info, stats = dataset(tactile=tactile)
    (meta / "info.json").write_text(json.dumps({"codebase_version": "v3.0", **info}))
    (meta / "stats.json").write_text(json.dumps(stats))


def test_launcher_with_tactile(tmp_path):
    from lerobot.configs.policies import PreTrainedConfig

    write_dataset(tmp_path / "ds", tactile=True)
    path, _ = fake_bundle(tmp_path)
    args = argparse.Namespace(dataset_root=str(tmp_path / "ds"), repo_id="xtrainer/pi05", resume=None,
                              policy_path=None, steps=None, batch_size=None, device=None, output_dir=None,
                              tactile=True, tactile_contract=str(path))
    cmd = build_command(args)
    overrides = [arg for arg in cmd if arg.startswith("--policy.tactile_") or arg.startswith("--policy.use_tactile")]
    assert "--policy.use_tactile=true" in overrides
    # The flags must decode back to the same values through the real config parser.
    base = tmp_path / "base"
    base.mkdir()
    PreTrainedConfig.get_choice_class("pi05")(device="cpu")._save_pretrained(base)
    loaded = PreTrainedConfig.from_pretrained(base, cli_overrides=[arg.replace("--policy.", "--") for arg in overrides])
    assert loaded.use_tactile is True
    assert loaded.tactile_pos_xyz == tactile_policy_overrides(path)["tactile_pos_xyz"]

    args.tactile = False
    assert not any(arg.startswith(("--policy.tactile_", "--policy.use_tactile")) for arg in build_command(args))
    write_dataset(tmp_path / "plain", tactile=False)
    args.dataset_root, args.tactile = str(tmp_path / "plain"), True
    with pytest.raises(ValueError, match="add_tactile_to_dataset"):
        build_command(args)


def test_resume_of_a_tactile_run_needs_the_tactile_dataset(tmp_path):
    write_dataset(tmp_path / "plain", tactile=False)
    cfg = resume_config(use_tactile=True)
    cfg["policy"]["input_features"][TACTILE_KEY] = {"shape": [63, 3]}
    checkpoint = tmp_path / "train_config.json"
    checkpoint.write_text(json.dumps(cfg))
    args = argparse.Namespace(dataset_root=str(tmp_path / "plain"), repo_id="xtrainer/pi05", resume=str(checkpoint),
                              policy_path=None, steps=None, batch_size=None, device=None, output_dir=None)
    with pytest.raises(ValueError, match="add_tactile_to_dataset"):
        build_command(args)
    write_dataset(tmp_path / "touch", tactile=True)
    args.dataset_root = str(tmp_path / "touch")
    assert "--resume=true" in build_command(args)
