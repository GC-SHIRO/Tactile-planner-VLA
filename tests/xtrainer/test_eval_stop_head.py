"""Offline stop-head evaluation: metrics and the robot-side trigger simulation (no model needed)."""
import json

import numpy as np
import pytest

from scripts.xtrainer import eval_stop_head as ev


def test_auc_matches_the_pairwise_definition():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 200)
    scores = np.round(rng.random(200) + 0.3 * labels, 1)  # rounded: many ties
    pos, neg = scores[labels == 1], scores[labels == 0]
    expected = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))
    assert ev.roc_auc(labels, scores) == pytest.approx(expected)
    assert ev.roc_auc(np.r_[labels, -1, -1], np.r_[scores, 9.0, -9.0]) == pytest.approx(expected)  # -1 ignored
    assert ev.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert ev.roc_auc([0, 0], [0.1, 0.2]) is None


def test_grasp_intervals():
    gripper = np.r_[np.full(5, 0.96), np.full(10, 0.4), np.full(3, 0.96), np.full(2, 0.3), np.full(4, 0.96),
                    np.full(6, 0.5)]
    assert ev.grasp_intervals(gripper, 0.8, 5) == [(5, 15), (24, 30)]  # the 2-frame blip is dropped


def test_first_trigger_uses_the_request_grid_and_the_hold_window():
    probs = np.zeros(40)
    probs[20:] = 0.9
    assert ev.first_trigger(probs, 20, 0.8, 0.0, 1) == 20
    assert ev.first_trigger(probs, 20, 0.8, 0.0, 8) == 24  # requests at 0, 8, 16, 24
    assert ev.first_trigger(probs, 20, 0.8, 0.0, 8, phase=5) == 21
    assert ev.first_trigger(probs, 20, 0.8, 0.4, 8) == 32  # 24 -> 32 is 0.4 s at 20 fps
    probs[22] = 0.1  # one low prediction resets the timer
    assert ev.first_trigger(probs, 20, 0.8, 0.2, 1) == 27  # restarts at 23, 0.2 s later
    assert ev.first_trigger(np.zeros(10), 20, 0.5, 0.0, 1) is None


def test_classify_against_onset_and_grasps():
    grasps = [(10, 20), (30, 40), (50, 60)]
    onset = 55
    assert ev.classify(None, onset, grasps) == "missed"
    assert ev.classify(57, onset, grasps) == "after_onset"
    assert ev.classify(45, onset, grasps) == "early_prev_grasp"  # from the start of grasp 2 on
    assert ev.classify(30, onset, grasps) == "early_prev_grasp"
    assert ev.classify(25, onset, grasps) == "early_earlier"


def episode(n=100, onset=80, high_from=82, early=None):
    labels = np.zeros(n, int)
    labels[onset:] = 1
    probs = np.full(n, 0.05)
    probs[high_from:] = 0.95
    if early is not None:
        probs[early:early + 6] = 0.95
    gripper = np.full(n, 0.96)
    gripper[20:40] = gripper[60:95] = 0.4
    return {"probs": probs, "labels": labels, "gripper": gripper}


def test_grid_rates_and_delays():
    episodes = {0: episode(), 1: episode(early=5), 2: episode(high_from=200)}
    rows = ev.evaluate_grid(episodes, 20.0, [0.5], [0.0, 0.2], [1, 4])
    by = {(r["hold_s"], r["interval"]): r for r in rows}
    single = by[(0.0, 1)]
    assert single["trials"] == 3
    assert single["after_onset_rate"] == pytest.approx(1 / 3) and single["missed_rate"] == pytest.approx(1 / 3)
    assert single["early_earlier_rate"] == pytest.approx(1 / 3) and single["false_stop_rate"] == pytest.approx(1 / 3)
    assert single["delay_s_median"] == pytest.approx(2 / 20)
    held = by[(0.2, 1)]  # the 6-frame blip (0.25 s) still passes a 0.2 s hold
    assert held["false_stop_rate"] == pytest.approx(1 / 3)
    assert by[(0.0, 4)]["trials"] == 12  # every phase of the 4-frame grid is a trial
    assert ev.rank_rows(rows)[0]["false_stop_rate"] == min(r["false_stop_rate"] for r in rows)
    summary = ev.summarize(episodes, rows, 20.0)
    assert summary["frames"] == 300 and summary["done_frames"] == 60 and 0 < summary["auc"] <= 1


def test_cli_regrid_from_saved_probs_and_compare(tmp_path, capsys):
    episodes = {3: episode(), 7: episode(early=25)}
    ev.save_probs(tmp_path / "probs.npz", episodes, 21.0)
    loaded, fps = ev.load_probs(tmp_path / "probs.npz")
    assert fps == 21.0 and sorted(loaded) == [3, 7]
    np.testing.assert_array_equal(loaded[7]["probs"], episodes[7]["probs"])
    ev.main(["--probs", str(tmp_path / "probs.npz"), "--output-dir", str(tmp_path / "out"), "--no-plots",
             "--thresholds", "0.5,0.9", "--holds", "0,0.3", "--intervals", "1,8"])
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["episodes"] == [3, 7] and len(summary["best"]) == 8
    assert (tmp_path / "out/grid.csv").read_text().count("\n") == 9
    ev.main(["--compare", str(tmp_path / "out"), str(tmp_path / "out")])
    assert capsys.readouterr().out.count(str(tmp_path / "out")) >= 2


def test_heldout_episodes_come_from_train_config(tmp_path):
    assert ev.heldout_episodes(tmp_path) is None
    (tmp_path / "train_config.json").write_text(json.dumps({"dataset": {"exclude_episodes": [9, 2]}}))
    assert ev.heldout_episodes(tmp_path) == [2, 9]
