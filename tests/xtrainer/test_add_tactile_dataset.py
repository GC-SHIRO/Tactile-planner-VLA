"""add_tactile_to_dataset.py on a tiny synthetic LeRobot v3.0 dataset (no real data, no video decoding)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("datasets")

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("add_tactile_to_dataset", REPO / "scripts/xtrainer/add_tactile_to_dataset.py")
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

LENGTHS = {0: 3, 1: 4}
FACTOR = 2
VIDEO_KEYS = ("observation.images.top", "observation.images.gelsight")
STAT_KEYS = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")


def raw_shift(k: int) -> int:
    """x shift (px) of raw JPEG number k + 1. Distinct and non-linear, so any other raw-frame mapping
    (off by one, every frame, ...) changes the displacements the test expects."""
    return k * k // 2


def _marker_image(shift: int) -> np.ndarray:
    img = np.full((240, 320, 3), 180, np.uint8)
    for r in range(7):
        for c in range(9):
            cv2.circle(img, (32 + 32 * c + shift, 24 + 32 * r), 4, (40, 40, 40), -1)
    return img


def _video_ft(h, w):
    return {"dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channels"], "info": {"video.fps": 21}}


def _scalar(dtype):
    return {"dtype": dtype, "shape": [1], "names": None}


def make_dataset(root: Path, raw: Path) -> None:
    features = {
        "observation.images.top": _video_ft(48, 64),
        "observation.images.gelsight": _video_ft(24, 32),
        "action": {"dtype": "float32", "shape": [7], "names": [f"j{i}" for i in range(7)]},
        "observation.state": {"dtype": "float32", "shape": [7], "names": [f"j{i}" for i in range(7)]},
        "phase_index": _scalar("int64"),
        "timestamp": _scalar("float32"),
        "frame_index": _scalar("int64"),
        "episode_index": _scalar("int64"),
        "index": _scalar("int64"),
        "task_index": _scalar("int64"),
    }
    total = sum(LENGTHS.values())
    info = {"codebase_version": "v3.0", "fps": 21, "features": features, "total_episodes": len(LENGTHS),
            "total_frames": total, "total_tasks": 1}
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    (root / "meta/resample.json").write_text(json.dumps({"factor": FACTOR}), encoding="utf-8")
    labels = {"episodes": [{"episode_index": ep, "raw_dir": f"rec{ep}"} for ep in LENGTHS]}
    (root / "meta/phase_labels.json").write_text(json.dumps(labels), encoding="utf-8")
    pq.write_table(pa.table({"task_index": [0], "task": ["tighten"]}), root / "meta/tasks.parquet")
    for key in VIDEO_KEYS:
        d = root / "videos" / key / "chunk-000"
        d.mkdir(parents=True)
        (d / "file-000.mp4").write_bytes(b"not a real video " + key.encode())
    stats = {k: {"min": [0.0], "max": [1.0], "mean": [0.5], "std": [0.1], "count": [total]} for k in features}
    (root / "meta/stats.json").write_text(json.dumps(stats), encoding="utf-8")

    rows = {k: [] for k in ("action", "observation.state", "phase_index", "timestamp", "frame_index",
                            "episode_index", "index", "task_index")}
    meta = {"episode_index": [], "length": [], "data/chunk_index": [], "data/file_index": [],
            "dataset_from_index": [], "dataset_to_index": []}
    for key in VIDEO_KEYS:
        meta[f"videos/{key}/chunk_index"] = []
        meta[f"stats/{key}/mean"] = []
    meta["stats/action/mean"] = []
    index = 0
    for ep, n in LENGTHS.items():
        gel = raw / f"rec{ep}" / "gel1Img"
        gel.mkdir(parents=True)
        for k in range(FACTOR * n):  # raw is recorded at FACTOR x the dataset rate; JPEGs are numbered from 1
            # lossless PNG bytes under the .jpg name (imread sniffs the content), so shifts stay exact
            ok, buf = cv2.imencode(".png", cv2.cvtColor(_marker_image(raw_shift(k)), cv2.COLOR_RGB2BGR))
            assert ok
            (gel / f"{k + 1}.jpg").write_bytes(buf.tobytes())
        meta["episode_index"].append(ep)
        meta["length"].append(n)
        meta["data/chunk_index"].append(0)
        meta["data/file_index"].append(0)
        meta["dataset_from_index"].append(index)
        meta["dataset_to_index"].append(index + n)
        for key in VIDEO_KEYS:
            meta[f"videos/{key}/chunk_index"].append(0)
            meta[f"stats/{key}/mean"].append([[[0.5]], [[0.5]], [[0.5]]])
        meta["stats/action/mean"].append([0.0] * 7)
        for t in range(n):
            rows["action"].append([float(t)] * 7)
            rows["observation.state"].append([float(ep)] * 7)
            rows["phase_index"].append(0)
            rows["timestamp"].append(t / 21)
            rows["frame_index"].append(t)
            rows["episode_index"].append(ep)
            rows["index"].append(index)
            rows["task_index"].append(0)
            index += 1
    vec = pa.list_(pa.float32(), 7)
    table = pa.table({
        "action": pa.array(rows["action"], type=vec),
        "observation.state": pa.array(rows["observation.state"], type=vec),
        "phase_index": pa.array(rows["phase_index"], type=pa.int64()),
        "timestamp": pa.array(rows["timestamp"], type=pa.float32()),
        **{k: pa.array(rows[k], type=pa.int64()) for k in ("frame_index", "episode_index", "index", "task_index")},
    })
    pq.write_table(table, root / "data/chunk-000/file-000.parquet")
    pq.write_table(pa.table(meta), root / "meta/episodes/chunk-000/file-000.parquet")


@pytest.fixture
def dataset(tmp_path):
    src, raw = tmp_path / "src", tmp_path / "raw"
    make_dataset(src, raw)
    return src, raw, tmp_path / "out"


def test_convert_tiny_dataset(dataset):
    from lerobot.datasets.feature_utils import get_hf_features_from_features
    from lerobot.datasets.io_utils import hf_transform_to_torch, load_info, load_nested_dataset

    src, raw, out = dataset
    before = {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}
    report = tool.main(["--src", str(src), "--raw", str(raw), "--out", str(out), "--workers", "1"])
    assert {p: p.read_bytes() for p in src.rglob("*") if p.is_file()} == before

    info = json.loads((out / "meta/info.json").read_text())
    keys = list(info["features"])
    assert "observation.images.gelsight" not in keys
    assert keys.index(tool.TACTILE_KEY) == keys.index("observation.state") + 1
    assert info["features"][tool.TACTILE_KEY] == {"dtype": "float32", "shape": [63, 3], "names": ["marker", "channel"]}
    assert info["total_frames"] == sum(LENGTHS.values()) and info["fps"] == 21 and info["codebase_version"] == "v3.0"

    # LeRobot's own loader reads the column back as [63, 3] float32 tensors
    meta_info = load_info(out)
    hf = load_nested_dataset(out / "data", features=get_hf_features_from_features(meta_info.features))
    hf.set_transform(hf_transform_to_torch)
    item = hf[4]  # episode 1, frame 1 = raw JPEG 3 (k = 2): markers moved by 2 px along x
    tac = item[tool.TACTILE_KEY]
    assert tuple(tac.shape) == (63, 3) and str(tac.dtype) == "torch.float32"
    for row, t in ((4, 1), (5, 2)):  # 21 Hz frame t <-> raw JPEG FACTOR * t + 1
        dx_px = raw_shift(FACTOR * t) - raw_shift(0)
        np.testing.assert_allclose(hf[row][tool.TACTILE_KEY][:, 0].numpy(), dx_px * 1.8 / 32, rtol=1e-5)
    np.testing.assert_allclose(tac[:, 1].numpy(), 0.0, atol=1e-6)
    assert float(hf[0][tool.TACTILE_KEY].abs().max()) == 0.0  # reference frame
    assert float(hf[3][tool.TACTILE_KEY].abs().max()) == 0.0  # episode 1 frame 0
    np.testing.assert_array_equal(item["action"].numpy(), np.full(7, 1.0, np.float32))  # other columns unchanged

    # gelsight video dropped everywhere; top video hard-linked or copied with identical bytes
    assert not (out / "videos/observation.images.gelsight").exists()
    top = "videos/observation.images.top/chunk-000/file-000.mp4"
    assert (out / top).read_bytes() == (src / top).read_bytes()
    assert sum(report["video_files"].values()) == 1
    ep_meta = pq.read_table(out / "meta/episodes/chunk-000/file-000.parquet")
    assert not [c for c in ep_meta.column_names if "observation.images.gelsight" in c]
    for k in STAT_KEYS:
        assert f"stats/{tool.TACTILE_KEY}/{k}" in ep_meta.column_names
    assert ep_meta.column(f"stats/{tool.TACTILE_KEY}/count").to_pylist() == [[3], [4]]
    stats = json.loads((out / "meta/stats.json").read_text())
    assert "observation.images.gelsight" not in stats
    assert set(stats[tool.TACTILE_KEY]) == set(STAT_KEYS)
    assert stats[tool.TACTILE_KEY]["count"] == [7]
    assert len(stats[tool.TACTILE_KEY]["mean"]) == 3  # LeRobot reduces a [n, 63, 3] feature per channel

    prov = json.loads((out / "meta/tactile.json").read_text())
    assert prov["frames"] == 7 and prov["episodes"] == 2 and len(prov["contract_sha256"]) == 64
    for name in ("tasks.parquet", "phase_labels.json", "resample.json"):
        assert (out / "meta" / name).read_bytes() == (src / "meta" / name).read_bytes()


def test_refuses_existing_output_and_source(dataset):
    src, raw, out = dataset
    out.mkdir()
    with pytest.raises(FileExistsError):
        tool.main(["--src", str(src), "--raw", str(raw), "--out", str(out), "--workers", "1"])
    assert list(out.iterdir()) == []
    for inside in (src, src / "derived"):
        with pytest.raises(ValueError, match="outside --src"):
            tool.main(["--src", str(src), "--raw", str(raw), "--out", str(inside), "--workers", "1"])
    assert not (src / "derived").exists()


def test_missing_jpeg_fails_and_leaves_nothing(dataset):
    src, raw, out = dataset
    (raw / "rec1/gel1Img/7.jpg").unlink()  # 21 Hz frame 3 of episode 1
    with pytest.raises(RuntimeError, match="episode 1"):
        tool.main(["--src", str(src), "--raw", str(raw), "--out", str(out), "--workers", "1"])
    assert not out.exists()


def test_tactile_column_rejects_frame_mismatch():
    tactile = {0: np.zeros((3, 63, 3), np.float32)}
    with pytest.raises(ValueError, match="frame indices"):
        tool.tactile_column(np.array([0, 0]), np.array([0, 1]), tactile)
    col = tool.tactile_column(np.array([0, 0, 0]), np.array([2, 0, 1]), {0: np.arange(3 * 189, dtype=np.float32).reshape(3, 63, 3)})
    assert col[0, 0, 0] == 2 * 189 and col[1, 0, 0] == 0
