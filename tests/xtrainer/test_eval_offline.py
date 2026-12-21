"""Offline action error and touch ablation: selection, metrics and the replay loop with a stub policy."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.xtrainer import eval_offline as ev


def table(episodes=3, n=40, onset=30):
    episode = np.repeat(np.arange(episodes) * 5, n)
    frame = np.tile(np.arange(n), episodes)
    return episode, frame, (frame >= onset).astype(int), frame >= 10  # closed from frame 10


def test_sample_rows_keeps_done_frames_dense_and_weights_by_stride():
    _, frame, labels, _ = table()
    rows, weight = ev.sample_rows(labels, frame, 5, 1)
    assert (labels[rows] == 1).sum() == 30 and (labels[rows] == 0).sum() == 18
    assert weight.sum() == len(frame)


def test_window_repeats_the_first_frame_of_its_own_episode():
    episode, frame, _, _ = table()
    signal = np.arange(len(frame))
    assert ev.tactile_window(signal, episode, 42, 5).tolist() == [40, 40, 40, 41, 42]
    assert ev.tactile_window(signal, episode, 50, 5).tolist() == [46, 47, 48, 49, 50]


def test_donors_come_from_other_episodes_with_the_requested_state():
    episode, frame, labels, closed = table()
    rows = np.arange(len(frame))
    swap = ev.pick_donors("swap", rows, episode, frame, labels, closed, 0)
    flip = ev.pick_donors("flip", rows, episode, frame, labels, closed, 0)
    assert (episode[swap] != episode).all() and (closed[swap] == closed).all()
    assert (episode[flip] != episode).all() and (labels[flip] != labels).all() and closed[flip].all()
    # A frame keeps its donor whatever other frames are evaluated.
    assert ev.pick_donors("swap", rows[7:9], episode, frame, labels, closed, 0).tolist() == swap[7:9].tolist()
    with pytest.raises(ValueError, match="two suitable episodes"):
        ev.pick_donors("swap", rows[:1], episode[:40], frame[:40], labels[:40], closed[:40], 0)


def predictions(chunk=6):
    episode, frame, labels, closed = table()
    n = len(frame)
    target = np.random.default_rng(0).random((n, chunk, 7))
    pad = frame[:, None] + np.arange(chunk) >= 40
    own = target + 0.1
    own[pad] = 1e6  # padded steps must not count
    zero = target + 0.3
    zero[..., 6] = target[..., 6] + 0.05  # better than own on the gripper
    return {"episode": episode, "frame": frame, "labels": labels, "closed": closed, "weight": np.ones(n),
            "target": target, "pad": pad, "state": target[:, 0], "pred_own": own, "pred_zero": zero,
            "stop_own": labels * 0.8 + 0.1, "stop_zero": np.full(n, 0.5), "seed": np.asarray(0)}


def test_errors_ignore_padding_and_count_episodes_against_own():
    rows = {(r["condition"], r["segment"], r["horizon"]): r for r in ev.error_rows(predictions(), [1, 3, 50])}
    assert {h for _, _, h in rows} == {1, 3, 6}  # clipped to the chunk
    own, zero = rows["own", "done", 6], rows["zero", "done", 6]
    assert own["joint6_mae"] == pytest.approx(0.1) and own["change_joint6"] is None
    assert zero["joint6_mae"] == pytest.approx(0.3) and zero["change_joint6"] == pytest.approx(0.2)
    assert zero["episodes_worse_joint6"] == 3 and zero["episodes_worse_gripper"] == 0
    assert rows["hold", "all", 1]["joints_mae"] == 0
    assert rows["own", "continue_open", 6]["frames"] == 30 and rows["own", "continue_closed", 6]["frames"] == 60


def test_weights_restore_the_frame_distribution():
    data = predictions()
    data["pred_own"] = data["target"] + data["labels"][:, None, None]  # error 1 on done frames only
    rows, weight = ev.sample_rows(data["labels"], data["frame"], 5, 1)
    sampled = {k: v[rows] if v.ndim else v for k, v in data.items()} | {"weight": weight}
    for values in (data, sampled):
        row = next(r for r in ev.error_rows(values, [1]) if (r["condition"], r["segment"]) == ("own", "all"))
        assert row["joints_mae"] == pytest.approx(0.25)


def test_stop_rows():
    own, zero = ev.stop_rows(predictions())
    assert own["auc"] == 1.0 and own["stop_prob_done"] == pytest.approx(0.9) and own["change_done"] == 0
    assert zero["auc"] == 0.5 and zero["change_done"] == pytest.approx(0.4)


def test_cli_recompute_and_compare(tmp_path, capsys):
    data = predictions()
    for name, offset in (("touch", 0.0), ("no_touch", 0.2)):
        (tmp_path / name).mkdir()
        run = {k: v for k, v in data.items() if not k.endswith("_zero")} | {"pred_own": data["pred_own"] + offset}
        np.savez(tmp_path / name / "predictions.npz", **run)
    ev.main(["--predictions", str(tmp_path / "touch/predictions.npz"), "--output-dir", str(tmp_path / "out"),
             "--horizons", "3"])
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["episodes"] == [0, 5, 10] and summary["conditions"] == ["own"]
    assert {r["condition"] for r in summary["errors"]} == {"own", "hold"}
    capsys.readouterr()
    ev.main(["--compare", str(tmp_path / "touch"), str(tmp_path / "no_touch"), "--horizons", "3"])
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("| done | 3 |")]
    assert "0.1000" in lines[0] and "0.3000" in lines[1] and "| 3 | 3 | 3 |" in lines[1]
    np.savez(tmp_path / "no_touch/predictions.npz", **(data | {"seed": np.asarray(1)}))
    with pytest.raises(ValueError, match="seed"):
        ev.main(["--compare", str(tmp_path / "touch"), str(tmp_path / "no_touch")])


@pytest.mark.parametrize("extra", [["--conditions", "zero"], ["--conditions", "own,typo"], ["--stride", "0"]])
def test_cli_rejects_bad_arguments(tmp_path, extra):
    with pytest.raises(SystemExit):
        ev.main(["--checkpoint", str(tmp_path), "--dataset-root", "x", "--output-dir", str(tmp_path / "o"), *extra])


class Columns(dict):
    """Stands in for ``hf_dataset``: column selection, numpy format and ``[:]``."""

    def select_columns(self, names):
        return Columns({name: self[name] for name in names})

    def with_format(self, _):
        return self

    def __getitem__(self, key):
        return self if isinstance(key, slice) else super().__getitem__(key)


@pytest.mark.parametrize("use_tactile", [True, False])
def test_replay_changes_only_the_touch_window(monkeypatch, use_tactile):
    torch = pytest.importorskip("torch")
    datasets = pytest.importorskip("lerobot.datasets")
    from deploy.xtrainer import pi05_policy
    from lerobot.datasets import factory

    episode, frame, labels, closed = table()
    n, window = len(frame), 4
    state = np.zeros((n, 7), np.float32)
    state[:, 6] = np.where(closed, 0.4, 0.96)
    signal = np.random.default_rng(1).random((n, 63, 3)).astype(np.float32)
    columns = Columns({"episode_index": episode, "frame_index": frame, "phase_index": labels[:, None],
                       "observation.state": state, ev.TACTILE_KEY: signal})

    class Dataset(torch.utils.data.Dataset):
        hf_dataset = columns

        def __init__(self, *args, **kwargs):
            pass

        def __len__(self):
            return n

        def __getitem__(self, i):
            item = {"episode_index": torch.tensor(episode[i]), "frame_index": torch.tensor(frame[i]),
                    "observation.state": torch.from_numpy(state[i]), "action": torch.zeros(5, 7),
                    "action_is_pad": torch.zeros(5, dtype=torch.bool), "task": "t"}
            if use_tactile:
                item[ev.TACTILE_KEY] = torch.from_numpy(ev.tactile_window(signal, episode, i, window))
            return item

    calls = []

    class Policy:
        config = SimpleNamespace(use_tactile=use_tactile, tactile_window=window, chunk_size=5, max_action_dim=32,
                                 device="cpu", input_features={"observation.state": 0, ev.TACTILE_KEY: 0})

        def predict_action_chunk_with_stop(self, batch, noise):
            calls.append((batch, noise))
            assert "action" not in batch
            touch = batch[ev.TACTILE_KEY].mean((1, 2, 3)) if use_tactile else torch.zeros(len(noise))
            return noise[..., :7] + touch[:, None, None], torch.full((len(noise),), 0.5)

    adapter = SimpleNamespace(policy=Policy(), stop_head=True, preprocessor=dict, postprocessor=lambda a: a)
    monkeypatch.setattr(pi05_policy, "PI05XTrainerPolicy", lambda *a, **k: adapter)
    monkeypatch.setattr(datasets, "LeRobotDataset", Dataset)
    monkeypatch.setattr(datasets, "LeRobotDatasetMetadata", lambda *a, **k: SimpleNamespace(features=columns))
    monkeypatch.setattr(factory, "resolve_delta_timestamps", lambda *a: None)

    def run(batch_size, conditions=None):
        return ev.compute_predictions(SimpleNamespace(
            dataset_root=".", repo_id="r", checkpoint="c", device="cpu", base_model=None, tactile_bundle=None,
            conditions=conditions, stride=5, done_stride=1, seed=3, batch_size=batch_size, num_workers=0,
            grasp_threshold=0.8), [0, 5, 10])

    data = run(7)
    assert len(data["frame"]) == 48 and data["target"].shape == (48, 5, 7)
    if not use_tactile:
        assert ev.conditions_of(data) == ["own"]
        with pytest.raises(ValueError, match="without touch"):
            run(7, ["own", "zero"])
        return
    assert ev.conditions_of(data) == list(ev.CONDITIONS)
    for own, *others in (calls[i:i + 4] for i in range(0, len(calls), 4)):
        for batch, noise in others:
            assert torch.equal(noise, own[1]) and torch.equal(batch["observation.state"], own[0]["observation.state"])
            assert not torch.equal(batch[ev.TACTILE_KEY], own[0][ev.TACTILE_KEY])
    assert (data["donor_flip"][:, 0] != data["episode"]).all()
    np.testing.assert_allclose(run(16)["pred_swap"], data["pred_swap"], atol=1e-6)  # independent of the batch size
