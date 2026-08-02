"""Tests for scaling, feature selection, and validity masking.

These cover the contract the model depends on: bands arrive in the channel order
the network was trained with, reflectance is scaled to [0, 1], and nodata
propagates to an explicit validity mask instead of silently becoming a number.
"""

import numpy as np
import pytest

import forest_inference as fi


# --------------------------------------------------------------------------- #
#  Scaling                                                                     #
# --------------------------------------------------------------------------- #
def test_s2_scaling_maps_reflectance_dn_to_unit_range():
    """The training scaling is DN / 10000; 10000 DN must become exactly 1.0."""
    features = np.array([[[0.0, 5000.0, 10000.0]]], dtype=np.float32)
    out = fi.apply_scaling(features, "s2")
    np.testing.assert_allclose(out, [[[0.0, 0.5, 1.0]]], rtol=1e-6)


def test_u8_scaling_maps_255_to_one():
    features = np.array([[[0.0, 51.0, 255.0]]], dtype=np.float32)
    out = fi.apply_scaling(features, "u8")
    np.testing.assert_allclose(out, [[[0.0, 0.2, 1.0]]], rtol=1e-5)


def test_unit_scaling_is_a_passthrough():
    features = np.array([[[0.0, 0.35, 1.0]]], dtype=np.float32)
    np.testing.assert_allclose(fi.apply_scaling(features, "unit"), features)


def test_unknown_scaling_mode_raises():
    with pytest.raises(ValueError):
        fi.apply_scaling(np.zeros((1, 2, 2), np.float32), "not_a_mode")


def test_scaling_always_returns_float32():
    """Integer rasters must not stay integer, or the division would floor."""
    features = np.array([[[10000, 5000]]], dtype=np.uint16)
    assert fi.apply_scaling(features, "s2").dtype == np.float32


def test_every_declared_scaling_mode_is_supported():
    """Guard against a UI label pointing at a mode apply_scaling can't handle."""
    dummy = np.ones((1, 2, 2), np.float32)
    for label, mode in fi.SCALING_MODES.items():
        fi.apply_scaling(dummy, mode)  # must not raise


# --------------------------------------------------------------------------- #
#  Feature selection                                                           #
# --------------------------------------------------------------------------- #
def _raster(n_bands=4, h=3, w=3):
    """A raster whose band i is filled with the value i, so order is checkable."""
    data = np.stack(
        [np.full((h, w), float(i), dtype=np.float32) for i in range(n_bands)]
    )
    return fi.Raster(data=data)


def test_select_features_respects_requested_band_order():
    """Channel order is not cosmetic: the model was trained on B2, B3, B4."""
    raster = _raster()
    out = fi.select_features(raster, [2, 0, 1], scaling_mode="unit")
    assert out.shape == (3, 3, 3)
    assert out[0].mean() == 2.0
    assert out[1].mean() == 0.0
    assert out[2].mean() == 1.0


def test_select_features_applies_scaling():
    raster = fi.Raster(data=np.full((3, 2, 2), 10000.0, dtype=np.float32))
    out = fi.select_features(raster, [0, 1, 2], scaling_mode="s2")
    np.testing.assert_allclose(out, np.ones((3, 2, 2)), rtol=1e-6)


def test_select_features_rejects_out_of_range_band():
    """A wrong sidebar index must fail loudly, not silently wrap around."""
    raster = _raster(n_bands=3)
    with pytest.raises(IndexError):
        fi.select_features(raster, [0, 1, 99], scaling_mode="unit")


def test_raster_shape_properties():
    raster = _raster(n_bands=5, h=7, w=11)
    assert (raster.n_bands, raster.height, raster.width) == (5, 7, 11)


# --------------------------------------------------------------------------- #
#  Validity mask                                                               #
# --------------------------------------------------------------------------- #
def test_pixel_is_invalid_if_any_channel_is_nan():
    features = np.ones((3, 2, 2), np.float32)
    features[1, 0, 0] = np.nan          # one channel only
    valid = fi.valid_mask_from_features(features)
    assert valid[0, 0] == False         # noqa: E712 - explicit is clearer here
    assert valid.sum() == 3


def test_all_finite_features_are_all_valid():
    valid = fi.valid_mask_from_features(np.ones((3, 4, 4), np.float32))
    assert valid.all()


# --------------------------------------------------------------------------- #
#  Display helpers                                                             #
# --------------------------------------------------------------------------- #
def test_make_rgb_returns_uint8_image():
    rng = np.random.default_rng(0)
    features = rng.random((3, 8, 8)).astype(np.float32)
    rgb = fi.make_rgb(features)
    assert rgb.shape == (8, 8, 3)
    assert rgb.dtype == np.uint8


def test_make_rgb_survives_an_all_nan_scene():
    """A fully-masked scene must return black, not crash the app."""
    features = np.full((3, 4, 4), np.nan, dtype=np.float32)
    rgb = fi.make_rgb(features)
    assert rgb.shape == (4, 4, 3)
    assert rgb.sum() == 0


def test_colorize_prediction_uses_the_documented_palette():
    pred = np.array([[1, 0]], dtype=np.uint8)
    valid = np.array([[True, True]])
    img = fi.colorize_prediction(pred, valid)
    assert tuple(img[0, 0]) == fi.COL_FOREST
    assert tuple(img[0, 1]) == fi.COL_BG


def test_colorize_prediction_marks_nodata_white():
    pred = np.array([[1]], dtype=np.uint8)
    valid = np.array([[False]])
    assert tuple(fi.colorize_prediction(pred, valid)[0, 0]) == fi.COL_NODATA


def test_overlay_only_tints_valid_forest_pixels():
    rgb = np.zeros((1, 3, 3), np.uint8)
    pred = np.array([[1, 1, 0]], dtype=np.uint8)
    valid = np.array([[True, False, True]])
    out = fi.overlay_prediction(rgb, pred, valid, alpha=0.5)
    assert out[0, 0].sum() > 0     # valid forest -> tinted
    assert out[0, 1].sum() == 0    # forest but nodata -> untouched
    assert out[0, 2].sum() == 0    # non-forest -> untouched
