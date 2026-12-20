"""Raw single-arm GelSight recordings -> LeRobot v3 (plan A1): 7 values, two cameras, stride, tactile column."""

import json
import pickle
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from deploy.xtrainer.real.hardware import gelsight_markers as gm  # noqa: E402
from scripts.xtrainer import add_tactile_to_dataset as derived  # noqa: E402
from scripts.xtrainer import convert_raw_to_lerobot as convert  # noqa: E402
from scripts.xtrainer import convert_raw_to_lerobot_turbo as turbo  # noqa: E402

CONTRACT = Path(__file__).resolve().parents[2] / "configs/xtrainer/tactile.json"
PITCH = 32


def marker_image(shift: int = 0) -> np.ndarray:
    img = np.full((240, 320, 3), 180, np.uint8)
    for r in range(7):
        for c in range(9):
            cv2.circle(img, (32 + c * PITCH + shift, 24 + r * PITCH), 4, (40, 40, 40), -1)
    return img


def state(episode: int, frame: int) -> np.ndarray:
    value = np.linspace(-1, 1, 7) + 0.01 * frame + episode
    value[6] = (frame % 5) / 5
    return value  # float64 like the collector


def meta(**overrides) -> dict:
    content = {"format": convert.SINGLE_ARM_FORMAT, "arm": "left", "dof": 7, "task": "screw",
               "started": "2026-12-17T19:13:28", "axis_lock": {"joints": [0.0] * 5},
               "streams": {"top": {"dir": "topImg"}, "left": {"dir": "leftImg"}, "gel1": {"dir": "gel1Img"}}}
    content.update(overrides)
    return content


def write_episode(root: Path, name: str, index: int, frames: int = 5, meta_content: dict | None = None) -> Path:
    episode = root / name
    for folder in ("observation", "topImg", "leftImg", "gel1Img"):
        (episode / folder).mkdir(parents=True)
    (episode / "meta.json").write_text(json.dumps(meta_content or meta()), encoding="utf-8")
    for frame in range(1, frames + 1):  # the collector numbers frames from 1
        s = state(index, frame)
        with (episode / "observation" / f"{frame}.pkl").open("wb") as handle:
            pickle.dump({"joint_positions": s, "control": s, "joint_velocities": s}, handle)
        for folder, value in (("topImg", 10 * frame), ("leftImg", 100 + frame)):
            cv2.imwrite(str(episode / folder / f"{frame}.jpg"), np.full((8, 10, 3), value, np.uint8))
        cv2.imwrite(str(episode / "gel1Img" / f"{frame}.jpg"), marker_image((frame - 1) * (index + 1))[:, :, ::-1],
                    [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return episode


@pytest.fixture
def raw(tmp_path):
    root = tmp_path / "raw"
    write_episode(root, "20261217191328", 0)
    write_episode(root, "20261217191427", 1)
    write_episode(root, "20261217191640", 2)  # left out with --exclude
    return root


def args_for(raw: Path, out: Path, *extra: str):
    parser = convert.argparse.ArgumentParser()
    convert.add_common_arguments(parser)
    parser.add_argument("--images", action="store_true")
    return parser.parse_args(["--raw-root", str(raw), "--output", str(out), "--task", "Tighten the cup lid.",
                              "--images", *extra])


def expected_tactile(episode: Path, kept: list[int]) -> np.ndarray:
    paths = [episode / "gel1Img" / f"{k}.jpg" for k in kept]
    return derived.encode_episode(paths, gm.load_contract(CONTRACT))[0]


def test_single_arm_dataset_with_tactile(raw, tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out = tmp_path / "v3"
    convert.convert(args_for(raw, out, "--fps", "21", "--stride", "2", "--tactile", "--exclude", "20261217191640"))

    info = json.loads((out / "meta/info.json").read_text())
    assert info["fps"] == 21 and info["robot_type"] == "xtrainer_left_gelsight"
    assert info["total_episodes"] == 2 and info["total_frames"] == 6  # raw frames 1, 3, 5 of each
    features = info["features"]
    assert features["observation.state"]["shape"] == [7] and features["action"]["names"] == convert.LEFT_JOINT_NAMES
    assert features[convert.TACTILE_KEY]["shape"] == [63, 3]
    assert not any(k.startswith("observation.images.") and k.split(".")[-1] not in ("top", "left_wrist")
                   for k in features)

    dataset = LeRobotDataset("xtrainer/pi05", root=out)
    rows = [dataset[i] for i in range(len(dataset))]
    for row in rows:
        episode, t = int(row["episode_index"]), int(row["frame_index"])
        raw_frame = 2 * t + 1
        np.testing.assert_array_equal(row["observation.state"].numpy(), state(episode, raw_frame).astype(np.float32))
        top = row["observation.images.top"].numpy()  # CHW float in [0, 1]
        assert abs(top.mean() * 255 - 10 * raw_frame) < 2
    for episode, name in enumerate(("20261217191328", "20261217191427")):
        got = np.stack([r[convert.TACTILE_KEY].numpy() for r in rows if int(r["episode_index"]) == episode])
        np.testing.assert_array_equal(got, expected_tactile(raw / name, [1, 3, 5]))
        assert not got[0].any() and got[1:, :, :2].any()  # reference first, then the markers move
    sources = json.loads((out / "xtrainer_sources.json").read_text())
    assert [e["raw_dir"] for e in sources["episodes"]] == ["20261217191328", "20261217191427"]
    assert sources["stride"] == 2 and sources["excluded"] == ["20261217191640"] and sources["tactile"]
    assert sources["episodes"][0]["raw_frames"] == [1, 5] and sources["format"] == convert.SINGLE_ARM_FORMAT


def test_without_tactile_and_stride(raw, tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out = tmp_path / "v3"
    convert.convert(args_for(raw, out, "--fps", "42"))
    info = json.loads((out / "meta/info.json").read_text())
    assert info["total_episodes"] == 3 and info["total_frames"] == 15
    assert convert.TACTILE_KEY not in info["features"]
    assert len(LeRobotDataset("xtrainer/pi05", root=out)) == 15


def fake_lerobot(monkeypatch, frames, features_seen):
    def create(**kwargs):
        features_seen.append(kwargs["features"])
        kwargs["root"].mkdir()
        return SimpleNamespace(add_frame=frames.append, save_episode=lambda: None, finalize=lambda: None,
                               clear_episode_buffer=lambda: None)
    module = ModuleType("lerobot.datasets.lerobot_dataset")
    module.LeRobotDataset = SimpleNamespace(create=create)
    config = ModuleType("lerobot.configs")
    config.RGBEncoderConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", module)
    monkeypatch.setitem(sys.modules, "lerobot.configs", config)


def test_turbo_matches_the_plain_converter(raw, tmp_path, monkeypatch):
    frames, features = [], []
    fake_lerobot(monkeypatch, frames, features)
    args = turbo.parse_args(["--raw-root", str(raw), "--output", str(tmp_path / "v3"), "--task", "t", "--fps", "21",
                             "--stride", "2", "--tactile", "--tactile-workers", "2", "--workers", "2",
                             "--prefetch", "1", "--exclude", "20261217191640"])
    turbo.convert(args)
    assert features[0]["observation.state"]["shape"] == (7,)
    assert set(features[0]) == {"action", "observation.state", convert.TACTILE_KEY, "observation.images.top",
                                "observation.images.left_wrist"}
    assert len(frames) == 6
    np.testing.assert_array_equal(np.stack([f[convert.TACTILE_KEY] for f in frames[3:]]),
                                  expected_tactile(raw / "20261217191427", [1, 3, 5]))
    np.testing.assert_array_equal(frames[1]["action"], state(0, 3).astype(np.float32))
    assert (tmp_path / "v3/xtrainer_sources.json").is_file()


def run_scan(raw, **kwargs):
    return convert.scan(raw, convert.Options(**kwargs))


def test_layout_is_read_from_meta(raw):
    layout, episodes = run_scan(raw, stride=2)
    assert layout is convert.SINGLE_ARM and [len(kept) for _, kept in episodes] == [3, 3, 3]
    assert [p.stem for p in episodes[0][1]] == ["1", "3", "5"]


def test_rejections(raw, tmp_path):
    with pytest.raises(ValueError, match="--exclude names no episode"):
        run_scan(raw, exclude=("2026xxxx",))
    with pytest.raises(ValueError, match="stride"):
        run_scan(raw, stride=0)

    mixed = tmp_path / "mixed"
    write_episode(mixed, "a", 0)
    (write_episode(mixed, "b", 1) / "meta.json").unlink()
    with pytest.raises(ValueError, match="earlier episodes are"):
        run_scan(mixed)

    for name, content, message in (("format", meta(format="other/2"), "unsupported raw format"),
                                   ("dof", meta(dof=14), "left arm with 7"),
                                   ("streams", meta(streams={"top": {"dir": "topImg"}}), "streams lack")):
        root = tmp_path / name
        write_episode(root, "e", 0, meta_content=content)
        with pytest.raises(ValueError, match=message):
            run_scan(root)

    (raw / "20261217191427/gel1Img/5.jpg").unlink()
    with pytest.raises(ValueError, match="gel1Img has 4 images"):
        run_scan(raw)


def test_tactile_needs_gelsight_and_a_lattice(tmp_path):
    dual = tmp_path / "dual"
    episode = dual / "e"
    (episode / "observation").mkdir(parents=True)
    for frame in range(2):
        with (episode / "observation" / f"{frame}.pkl").open("wb") as handle:
            pickle.dump({"joint_positions": np.zeros(14), "control": np.zeros(14)}, handle)
    with pytest.raises(ValueError, match="--tactile needs GelSight"):
        run_scan(dual, tactile=True)

    root = tmp_path / "raw"
    bad = write_episode(root, "e", 0)
    cv2.imwrite(str(bad / "gel1Img/1.jpg"), np.full((240, 320, 3), 180, np.uint8))  # no markers in the reference
    with pytest.raises(RuntimeError, match="GelSight encoding failed for e"):
        convert.convert(args_for(root, tmp_path / "v3", "--tactile"))


def test_bad_values_are_rejected():
    features = {convert.TACTILE_KEY: {"shape": (63, 3)}}
    with pytest.raises(ValueError, match="Bad GelSight"):
        convert.check_frame({convert.TACTILE_KEY: np.full((63, 3), np.nan, np.float32)}, features, "x")
    with pytest.raises(ValueError, match="7 finite values"):
        convert.vector(np.zeros(14), "x", convert.SINGLE_ARM)
    with pytest.raises(ValueError, match="indices \\[6\\]"):
        convert.vector(np.r_[np.zeros(6), 1.5], "x", convert.SINGLE_ARM)


def test_turbo_default_codec_is_accepted_by_lerobot(tmp_path):
    from lerobot.configs import RGBEncoderConfig

    args = turbo.parse_args(["--raw-root", "r", "--output", str(tmp_path / "o"), "--task", "t"])
    RGBEncoderConfig(vcodec=args.vcodec, crf=args.crf, preset=args.preset)  # raised for the old "libx264"
