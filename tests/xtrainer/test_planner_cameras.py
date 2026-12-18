import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "planner_images_under_test",
    Path(__file__).resolve().parents[2] / "src" / "lerobot" / "rollout" / "planner_images.py",
)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
select_planner_images = _MODULE.select_planner_images


KEYS = ["observation.images.top", "observation.images.gelsight"]


def test_planner_images_follow_camera_keys_and_skip_the_wrist():
    obs = {
        "observation.images.gelsight": np.zeros((2, 2, 3), dtype=np.uint8),
        "observation.images.left_wrist": np.ones((2, 2, 3), dtype=np.uint8),
        "observation.images.top": np.full((2, 2, 3), 2, dtype=np.uint8),
        "observation.state": np.zeros(7, dtype=np.float32),
    }
    selected = select_planner_images(obs, KEYS)
    assert [key for key, _ in selected] == KEYS
    assert selected[0][1][0, 0, 0] == 2
    assert selected[1][1][0, 0, 0] == 0


def test_missing_gelsight_is_rejected():
    obs = {"observation.images.top": np.zeros((2, 2, 3), dtype=np.uint8)}
    with pytest.raises(KeyError, match="gelsight"):
        select_planner_images(obs, KEYS)
