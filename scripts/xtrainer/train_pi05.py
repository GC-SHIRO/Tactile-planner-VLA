"""Launch Pi05 fine-tuning with a local LeRobot v3 dataset."""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Left arm only (doc/tactile_integration.md section 1): two cameras, 7 joints, optional GelSight.
CAMERA_KEYS = {f"observation.images.{name}" for name in ("top", "left_wrist")}
JOINT_NAMES = [f"left_joint{i}.pos" for i in range(1, 7)] + ["left_gripper.pos"]
STATE_DIM = len(JOINT_NAMES)
TACTILE_KEY = "observation.tactile.gelsight"
TACTILE_CONTRACT = ROOT / "configs/xtrainer/tactile.json"


def validate_dataset(info, stats, tactile=False):
    features = info["features"]
    cameras = {key for key, value in features.items()
               if key.startswith("observation.images.") or value.get("dtype") in {"image", "video"}}
    if cameras != CAMERA_KEYS:
        raise ValueError(f"Expected exactly these cameras: {sorted(CAMERA_KEYS)}; got {sorted(cameras)}")
    if TACTILE_KEY in features:
        feature = features[TACTILE_KEY]
        if feature.get("dtype") != "float32" or list(feature.get("shape", [])) != [63, 3]:
            raise ValueError(f"{TACTILE_KEY} must be float32 with shape [63, 3]")
    elif tactile:
        raise ValueError(f"--tactile needs a dataset with {TACTILE_KEY} (see scripts/xtrainer/add_tactile_to_dataset.py)")
    for key in CAMERA_KEYS:
        feature = features[key]
        shape = feature.get("shape", [])
        if (feature.get("dtype") not in {"image", "video"} or len(shape) != 3
                or shape[-1] != 3 or any(not isinstance(n, int) or n <= 0 for n in shape)):
            raise ValueError(f"{key} must be an RGB image/video with shape [height, width, 3]")
    for key in ("action", "observation.state"):
        feature = features[key]
        if feature.get("shape") != [STATE_DIM] or feature.get("dtype") != "float32":
            raise ValueError(f"{key} must have {STATE_DIM} float32 dimensions")
        if feature.get("names") != JOINT_NAMES:
            raise ValueError(f"{key} joint order must be {JOINT_NAMES}")
        for quantile in ("q01", "q99"):
            values = stats.get(key, {}).get(quantile, [])
            if (len(values) != STATE_DIM or any(not isinstance(v, (int, float)) or not math.isfinite(v)
                                                for v in values)):
                raise ValueError(f"Pi05 requires {STATE_DIM} finite {key}/{quantile} normalization statistics")
        if any(lo > hi for lo, hi in zip(stats[key]["q01"], stats[key]["q99"])):
            raise ValueError(f"{key}: q01 must not exceed q99")


def tactile_policy_overrides(contract_path=TACTILE_CONTRACT, root=ROOT):
    """PI05Config tactile fields from the GelSight contract (configs/xtrainer/tactile.json).

    Positions are the nominal marker grid rotated to canonical axes and divided by the radius of the
    chosen modality, with the same rotation the policy applies to the signal. The bundle is checked
    here (both sha256) so a bad path fails before the training job starts.
    """
    contract = json.loads(Path(contract_path).read_text(encoding="utf-8"))
    encoder, layout, geometry = contract["encoder"], contract["layout"], contract["geometry"]
    if contract["status"].startswith("draft") or encoder.get("modality") is None:
        raise ValueError(f"{contract_path} is still a draft; finish task 0 before training with touch")
    rows, cols = layout["grid_rows_cols"]
    pitch = float(layout["marker_pitch_mm"])
    rotation = [[float(v) for v in row] for row in geometry["calibration"]["rotation"]]
    radius = float(geometry["radius_mm_by_modality"][encoder["modality"]])  # as modality_probe.py
    positions = []
    for index in range(rows * cols):
        row, col = divmod(index, cols)
        u, v = (col - cols // 2) * pitch, (row - rows // 2) * pitch
        positions.append([(rotation[i][0] * u + rotation[i][1] * v) / radius + 0.0 for i in range(3)])  # no -0.0
    bundle = Path(encoder["bundle"])
    bundle = bundle if bundle.is_absolute() else Path(root) / bundle
    from lerobot.policies.pi05.tactile import sha256_file

    for name, key in (("encoder.pt", "bundle_sha256"), ("config.json", "bundle_config_sha256")):
        path = bundle / name
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; download the LingBot-Touch bundle (doc/tactile_integration.md section 3)")
        if sha256_file(path) != encoder[key]:
            raise ValueError(f"{path} does not match {contract_path} encoder.{key}")
    return {
        "use_tactile": True,
        "tactile_bundle": str(bundle),
        "tactile_bundle_sha256": encoder["bundle_sha256"],
        "tactile_bundle_config_sha256": encoder["bundle_config_sha256"],
        "tactile_latent_dim": int(encoder["latent_dim"]),
        "tactile_tubelet_size": int(encoder["tubelet_size"]),
        "tactile_window": int(encoder["window_frames"]),
        "tactile_modality": encoder["modality"],
        "tactile_measurement": encoder["measurement"],
        "tactile_pos_xyz": positions,
        "tactile_coverage_mask": [True] * (rows * cols),
        "tactile_scales_xyz": [float(v) for v in contract["signal"]["scales_xyz"]],
        "tactile_signal_rotation": rotation,
    }


def validate_resume(checkpoint):
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    policy = saved["policy"]
    features = policy.get("input_features", {})
    cameras = {key for key in features if key.startswith("observation.images.")}
    if cameras != CAMERA_KEYS or saved.get("rename_map"):
        raise ValueError("Resume checkpoint must use X-Trainer camera names without rename_map; migrate it first")
    if (policy.get("type") != "pi05"
            or features.get("observation.state", {}).get("shape") not in ([STATE_DIM], [policy.get("max_state_dim", 32)])
            or policy.get("output_features", {}).get("action", {}).get("shape") != [STATE_DIM]
            or policy.get("action_feature_names") != JOINT_NAMES):
        raise ValueError(f"Resume checkpoint must have Pi05 X-Trainer left-arm {STATE_DIM}-joint features and joint order")
    if policy.get("use_tactile") and TACTILE_KEY not in features:
        raise ValueError(f"Resume checkpoint has use_tactile but no {TACTILE_KEY} input feature")
    if (policy.get("use_visual_memory") or policy.get("use_proprioceptive_memory")
            or policy.get("use_relative_actions") or policy.get("empty_cameras", 0)
            or policy.get("n_obs_steps", 1) != 1
            or (policy.get("rtc_config") or {}).get("enabled")):
        raise ValueError("Resume checkpoint must use single-frame absolute actions without RTC or empty cameras")


def build_command(args):
    root = Path(args.dataset_root).resolve()
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v3.0":
        raise ValueError("Expected LeRobot v3.0 data; convert raw recordings with convert_raw_to_lerobot.py")
    stats = json.loads((root / "meta/stats.json").read_text(encoding="utf-8"))
    tactile = getattr(args, "tactile", False)
    resumed_tactile = False
    if args.resume:
        checkpoint = Path(args.resume).resolve()
        if checkpoint.is_dir():
            checkpoint /= "train_config.json"
        if checkpoint.is_file():
            resumed_tactile = bool(json.loads(checkpoint.read_text(encoding="utf-8"))["policy"].get("use_tactile"))
    validate_dataset(info, stats, tactile=tactile or resumed_tactile)
    if args.resume:
        checkpoint = Path(args.resume).resolve()
        if checkpoint.is_dir():
            checkpoint /= "train_config.json"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        validate_resume(checkpoint)
        if tactile:
            raise ValueError("--tactile does not apply to --resume: the checkpoint config already decides it")
        command = [sys.executable, "-m", "lerobot.scripts.lerobot_train",
                   f"--config_path={checkpoint}", "--resume=true"]
    else:
        command = [sys.executable, "-m", "lerobot.scripts.lerobot_train",
                   f"--config_path={ROOT / 'configs/xtrainer/train_pi05.yaml'}",
                   "--policy.input_features={}", "--policy.rtc_config=null"]
        policy_path = args.policy_path
        local_base = ROOT / "models/pi05-base"
        if not policy_path and (local_base / "config.json").is_file():
            policy_path = str(local_base)
        if policy_path:
            command.append(f"--policy.path={policy_path}")
            tokenizer = Path(policy_path).expanduser().resolve() / "tokenizer"
            if tokenizer.is_dir():
                command.append(f"--policy.text_tokenizer_name={tokenizer}")
        if tactile:
            from lerobot.configs.parser import _flatten_to_cli_args

            contract = getattr(args, "tactile_contract", TACTILE_CONTRACT)
            command += _flatten_to_cli_args({"policy": tactile_policy_overrides(contract)})
    command += [f"--dataset.root={root}", f"--dataset.repo_id={args.repo_id}"]
    for attr, flag in (("steps", "steps"), ("batch_size", "batch_size"),
                       ("device", "policy.device"), ("output_dir", "output_dir")):
        value = getattr(args, attr)
        if value is not None:
            command.append(f"--{flag}={value}")
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--repo-id", default="xtrainer/pi05")
    parser.add_argument("--policy-path", help="Local base checkpoint or Hugging Face repo ID")
    parser.add_argument("--resume", help="Saved train_config.json or its pretrained_model directory")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device")
    parser.add_argument("--output-dir")
    parser.add_argument("--tactile", action="store_true",
                        help="Train with GelSight tokens; settings come from --tactile-contract")
    parser.add_argument("--tactile-contract", default=str(TACTILE_CONTRACT))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.resume and args.policy_path:
        parser.error("--resume cannot be combined with --policy-path")
    command = build_command(args)
    print(subprocess.list2cmdline(command))
    if not args.dry_run:
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
