"""Launch Pi05 fine-tuning with a local LeRobot v3 dataset."""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Left arm only (doc/archive/tactile_integration.md section 1): two cameras, 7 joints, optional GelSight.
CAMERA_KEYS = {f"observation.images.{name}" for name in ("top", "left_wrist")}
JOINT_NAMES = [f"left_joint{i}.pos" for i in range(1, 7)] + ["left_gripper.pos"]
STATE_DIM = len(JOINT_NAMES)
TACTILE_KEY = "observation.tactile.gelsight"
TACTILE_CONTRACT = ROOT / "configs/xtrainer/tactile.json"
# Stop head (doc/pi05_stop_head.md): per-frame labels and the two lm_head tokens it scores.
STOP_LABEL_KEY = "phase_index"
STOP_WORDS = ("continue", "stop")
STOP_TOKEN_IDS = [6551, 7282]  # PaliGemma tokenizer ids of STOP_WORDS (single tokens, no leading space)


def _scalar(value):
    return value[0] if isinstance(value, list) and len(value) == 1 else value


def validate_dataset(info, stats, tactile=False, stop_head=False):
    features = info["features"]
    if stop_head:
        feature = features.get(STOP_LABEL_KEY)
        if feature is None:
            raise ValueError(f"--stop-head needs a dataset with per-frame {STOP_LABEL_KEY} labels "
                             "(tools/planner/phase_labels_to_lerobot.py, v3 two-state labels)")
        if feature.get("dtype") != "int64" or list(feature.get("shape", [])) != [1]:
            raise ValueError(f"{STOP_LABEL_KEY} must be int64 with shape [1]")
        label_stats = stats.get(STOP_LABEL_KEY, {})
        low, high = (_scalar(label_stats.get(k)) for k in ("min", "max"))
        if low != 0 or high != 1:
            raise ValueError(f"{STOP_LABEL_KEY} must take the values 0 (continue) and 1 (stop); stats give "
                             f"min {low}, max {high}. Unlabelled frames (-1) are ignored by the loss.")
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
            raise FileNotFoundError(f"{path} is missing; download the LingBot-Touch bundle (doc/archive/tactile_integration.md section 3)")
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


def parse_episode_list(text):
    """'3,17,40-42' -> [3, 17, 40, 41, 42] (sorted, unique, non-negative)."""
    episodes = set()
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        low, _, high = part.partition("-")
        low, high = int(low), int(high) if high else int(low)
        if low < 0 or high < low:
            raise ValueError(f"Bad episode range {part!r}")
        episodes.update(range(low, high + 1))
    if not episodes:
        raise ValueError("Empty episode list")
    return sorted(episodes)


def check_stop_tokens(tokenizer_path):
    """The two stop words must still be single tokens with the ids baked into the config."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
    ids = [tokenizer(word, add_special_tokens=False)["input_ids"] for word in STOP_WORDS]
    if ids != [[i] for i in STOP_TOKEN_IDS]:
        raise ValueError(f"{tokenizer_path}: {STOP_WORDS} tokenize to {ids}, expected {STOP_TOKEN_IDS}")


def stop_head_overrides(loss_weight, pos_weight, lora_r):
    """Policy fields and the LoRA run of the stop head; the policy widens its default LoRA targets to the
    VLM language model when stop_head is on (PI05Policy._get_default_peft_targets)."""
    return {
        "policy": {"stop_head": True, "stop_token_ids": STOP_TOKEN_IDS, "stop_loss_weight": loss_weight,
                   "stop_pos_weight": pos_weight},
        "peft": {"method_type": "LORA", "r": lora_r, "lora_alpha": lora_r},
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
    stop_head = getattr(args, "stop_head", False)
    resumed_tactile = resumed_stop = False
    if args.resume:
        checkpoint = Path(args.resume).resolve()
        if checkpoint.is_dir():
            checkpoint /= "train_config.json"
        if checkpoint.is_file():
            saved_policy = json.loads(checkpoint.read_text(encoding="utf-8"))["policy"]
            resumed_tactile = bool(saved_policy.get("use_tactile"))
            resumed_stop = bool(saved_policy.get("stop_head"))
    validate_dataset(info, stats, tactile=tactile or resumed_tactile, stop_head=stop_head or resumed_stop)
    if args.resume:
        checkpoint = Path(args.resume).resolve()
        if checkpoint.is_dir():
            checkpoint /= "train_config.json"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        validate_resume(checkpoint)
        if tactile or stop_head:
            raise ValueError("--tactile / --stop-head do not apply to --resume: the checkpoint config already decides them")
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
        if stop_head:
            from lerobot.configs.parser import _flatten_to_cli_args

            if policy_path and (Path(policy_path).expanduser() / "tokenizer").is_dir():
                check_stop_tokens(Path(policy_path).expanduser().resolve() / "tokenizer")
            command += _flatten_to_cli_args(stop_head_overrides(
                getattr(args, "stop_loss_weight", 0.5), getattr(args, "stop_pos_weight", 1.0),
                getattr(args, "lora_r", 64)))
    command += [f"--dataset.root={root}", f"--dataset.repo_id={args.repo_id}"]
    holdout = getattr(args, "holdout_episodes", None)
    if holdout:
        if args.resume:
            raise ValueError("--holdout-episodes does not apply to --resume: the checkpoint config already decides it")
        episodes = parse_episode_list(holdout)
        total = info.get("total_episodes")
        if isinstance(total, int) and any(e >= total for e in episodes):
            raise ValueError(f"--holdout-episodes must be below total_episodes={total}")
        command.append(f"--dataset.exclude_episodes={json.dumps(episodes)}")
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
    parser.add_argument("--stop-head", action="store_true",
                        help=f"Train the lm_head continue/stop head on {STOP_LABEL_KEY} with LoRA on the VLM "
                             "(doc/pi05_stop_head.md)")
    parser.add_argument("--stop-loss-weight", type=float, default=0.5, help="lambda: flow loss + lambda * CE")
    parser.add_argument("--stop-pos-weight", type=float, default=1.0, help="Class weight of stop frames in the CE")
    parser.add_argument("--lora-r", type=int, default=64, help="LoRA rank (and alpha) with --stop-head")
    parser.add_argument("--holdout-episodes",
                        help="Episodes kept out of training for offline evaluation, e.g. '3,17,40-42' "
                             "(--dataset.exclude_episodes; scripts/xtrainer/eval_stop_head.py reads them back)")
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
