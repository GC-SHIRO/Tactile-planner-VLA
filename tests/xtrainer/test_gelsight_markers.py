"""Shared GelSight marker encoding on synthetic marker grids (no real data)."""

import json
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from deploy.xtrainer.real.hardware import gelsight_markers as gm  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CONTRACT = REPO / "configs/xtrainer/tactile.json"
PITCH = 32
ORIGIN = (32, 24)  # (x, y) of the top-left marker


def marker_image(shift=(0, 0), rows=7, cols=9, background=180, marker=40) -> np.ndarray:
    """240x320 RGB grey image with dark round markers on a rows x cols lattice, moved by integer ``shift``."""
    img = np.full((240, 320, 3), background, np.uint8)
    for r in range(rows):
        for c in range(cols):
            centre = (ORIGIN[0] + c * PITCH + shift[0], ORIGIN[1] + r * PITCH + shift[1])
            cv2.circle(img, centre, 4, (marker, marker, marker), -1)
    return img


@pytest.fixture(scope="module")
def contract() -> gm.Contract:
    return gm.load_contract(CONTRACT)


def test_reference_finds_full_lattice():
    ref = gm.build_reference(marker_image())
    gm.check_reference(ref)
    assert ref.grid == (7, 9) and ref.centers.shape == (63, 2)
    assert ref.pitch_px == pytest.approx(PITCH, abs=1e-6)
    # row-major: index = row * 9 + col
    np.testing.assert_allclose(ref.centers[10], (ORIGIN[0] + PITCH, ORIGIN[1] + PITCH), atol=1e-6)


def test_incomplete_lattice_is_rejected():
    with pytest.raises(ValueError, match="lattice"):
        gm.check_reference(gm.build_reference(marker_image(cols=8)))


def test_translation_gives_dx_dy_and_mm(contract):
    ref = gm.build_reference(marker_image())
    values, _ = gm.encode(ref, marker_image(shift=(2, 1)))
    assert values.shape == (63, 3)
    np.testing.assert_allclose(values[:, 0], 2.0, atol=1e-9)
    np.testing.assert_allclose(values[:, 1], 1.0, atol=1e-9)
    stored = gm.to_stored(values, ref.pitch_px, contract)
    assert stored.dtype == np.float32 and stored.shape == (63, 3)
    np.testing.assert_allclose(stored[:, 0], 2.0 * 1.8 / PITCH, rtol=1e-6)
    np.testing.assert_allclose(stored[:, 1], 1.0 * 1.8 / PITCH, rtol=1e-6)


def test_identical_frame_stores_exact_zeros(contract):
    img = marker_image()
    ref = gm.build_reference(img)
    values, _ = gm.encode(ref, img.copy())
    np.testing.assert_array_equal(values, 0.0)
    stored = gm.to_stored(values, ref.pitch_px, contract)
    np.testing.assert_array_equal(stored, np.zeros((63, 3), np.float32))


def test_zero_point_soft_threshold(contract):
    values = np.zeros((2, 63, 3))
    values[..., 2] = 10.0
    stored = gm.to_stored(values, PITCH, contract)
    assert stored.shape == (2, 63, 3)
    np.testing.assert_allclose(stored[:, 1:, 2], 10.0 - 2.43 - 1.5, rtol=1e-6)
    np.testing.assert_allclose(stored[:, 0, 2], 10.0 - 2.43 - 2.32 - 3.0, rtol=1e-6)
    values[..., 2] = 3.0  # inside the deadband
    np.testing.assert_array_equal(gm.to_stored(values, PITCH, contract)[..., 2], 0.0)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_raises(contract, bad):
    values = np.zeros((63, 3))
    values[5, 0] = bad
    with pytest.raises(ValueError, match="non-finite"):
        gm.to_stored(values, PITCH, contract)


def test_wrong_shape_raises(contract):
    with pytest.raises(ValueError, match="shape"):
        gm.to_stored(np.zeros((62, 3)), PITCH, contract)
    with pytest.raises(ValueError, match="pitch"):
        gm.to_stored(np.zeros((63, 3)), 0.0, contract)


def test_contract_matches_tactile_json(contract):
    c = json.loads(CONTRACT.read_text(encoding="utf-8"))
    z = c["signal"]["z_baseline_and_deadband"]
    corner = c["layout"]["broken_corner_point"]
    assert contract.baseline == z["baseline"]
    assert contract.deadband == z["deadband"]
    assert contract.corner_deadband == z["corner_deadband"]
    assert contract.z_bias == corner["z_bias"]
    assert contract.corner_index == corner["row"] * 9 + corner["col"] == 0
    assert contract.pitch_mm == c["layout"]["marker_pitch_mm"] == gm.MARKER_PITCH_MM
    assert contract.grid == tuple(c["layout"]["grid_rows_cols"]) == gm.GRID
    assert contract.num_points == c["layout"]["num_points"] == gm.NUM_POINTS
    assert len(contract.sha256) == 64


def test_contract_layout_mismatch_raises(tmp_path):
    c = json.loads(CONTRACT.read_text(encoding="utf-8"))
    c["layout"]["grid_rows_cols"] = [8, 8]
    path = tmp_path / "tactile.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    with pytest.raises(ValueError, match="layout"):
        gm.load_contract(path)


def test_tools_reexport_the_shared_encoder():
    pytest.importorskip("av")
    pytest.importorskip("pandas")
    import importlib.util

    spec = importlib.util.spec_from_file_location("gel_tools_markers", REPO / "tools/gelsight_visualize/markers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.encode is gm.encode
    assert module.build_reference is gm.build_reference
    assert module.Reference is gm.Reference
