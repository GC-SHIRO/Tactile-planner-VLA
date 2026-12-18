import numpy as np
import pytest

from tools.dataset_fixes.lerobot_v3_resample_fps import sample_indices, to_hwc_uint8


def test_42hz_to_21hz_keeps_time_and_drops_frames():
    chosen = sample_indices(1171, 42, 21)
    assert chosen[0] == 0
    assert chosen[-1] <= 1170
    assert np.all(np.diff(chosen) >= 1)
    # Last kept frame is the one nearest the last output tick, still inside the episode.
    assert chosen[-1] == int(round((len(chosen) - 1) / 21 * 42))
    assert len(chosen) == int(np.floor(1170 / 42 * 21 + 1e-9)) + 1


def test_42hz_to_30hz_keeps_time_and_drops_frames():
    chosen = sample_indices(1171, 42, 30)
    assert np.all(np.diff(chosen) >= 1)
    assert len(chosen) == int(np.floor(1170 / 42 * 30 + 1e-9)) + 1


def test_upsampling_is_rejected():
    with pytest.raises(ValueError, match="repeat frames"):
        sample_indices(100, 21, 30)
    assert sample_indices(5, 21, 21).tolist() == [0, 1, 2, 3, 4]


def test_single_frame_and_rejected_rates():
    assert sample_indices(1, 42, 30).tolist() == [0]
    with pytest.raises(ValueError):
        sample_indices(10, 0, 30)
    with pytest.raises(ValueError):
        sample_indices(0, 42, 30)


def test_image_comes_back_as_hwc_uint8():
    image = np.zeros((3, 4, 5), dtype=np.float32)
    image[0] = 1
    stored = to_hwc_uint8(image)
    assert stored.shape == (4, 5, 3)
    assert stored.dtype == np.uint8
    assert stored[0, 0].tolist() == [255, 0, 0]
