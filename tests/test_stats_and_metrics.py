"""Tests for the area statistics and the five accuracy metrics.

Area figures are the platform's headline output, so the pixel-to-hectare
conversion is pinned down explicitly. The metrics are checked against
hand-computed values on small confusion matrices, including the degenerate
cases where a naive implementation divides by zero.
"""

import numpy as np
import pytest

import forest_inference as fi


# --------------------------------------------------------------------------- #
#  Area conversion                                                             #
# --------------------------------------------------------------------------- #
def test_ten_metre_pixels_convert_to_the_documented_hectare_figure():
    """A 10 m pixel is 100 m^2 = 0.01 ha, so 10000 forest pixels = 100 ha."""
    pred = np.ones((100, 100), np.uint8)
    valid = np.ones((100, 100), bool)
    stats = fi.compute_stats(pred, valid, pixel_size_m=10.0)
    assert stats["forest_px"] == 10_000
    assert stats["forest_ha"] == pytest.approx(100.0)
    assert stats["forest_km2"] == pytest.approx(1.0)


def test_forest_percentage_is_computed_over_valid_pixels_only():
    """Nodata must not dilute the percentage, or every masked scene reads low."""
    pred = np.array([[1, 1, 0, 0]], dtype=np.uint8)
    valid = np.array([[True, True, False, False]])
    stats = fi.compute_stats(pred, valid, pixel_size_m=10.0)
    assert stats["valid_px"] == 2
    assert stats["nodata_px"] == 2
    assert stats["forest_pct"] == pytest.approx(100.0)


def test_forest_and_nonforest_percentages_sum_to_one_hundred():
    rng = np.random.default_rng(7)
    pred = (rng.random((20, 20)) > 0.5).astype(np.uint8)
    valid = np.ones((20, 20), bool)
    stats = fi.compute_stats(pred, valid, pixel_size_m=10.0)
    assert stats["forest_pct"] + stats["nonforest_pct"] == pytest.approx(100.0, abs=0.02)


def test_manual_pixel_size_overrides_georeferencing():
    pred = np.ones((10, 10), np.uint8)
    valid = np.ones((10, 10), bool)
    stats = fi.compute_stats(pred, valid, pixel_size_m=20.0)
    assert stats["pixel_area_m2"] == pytest.approx(400.0)
    assert stats["forest_ha"] == pytest.approx(4.0)   # 100 px * 400 m2 = 4 ha


def test_empty_prediction_reports_zero_area_without_dividing_by_zero():
    pred = np.zeros((5, 5), np.uint8)
    valid = np.zeros((5, 5), bool)          # nothing valid at all
    stats = fi.compute_stats(pred, valid, pixel_size_m=10.0)
    assert stats["forest_px"] == 0
    assert stats["forest_pct"] == 0.0


def test_projected_crs_pixel_area_comes_from_the_affine_transform():
    """With a metric CRS the area is exact, read straight off the transform."""
    affine = pytest.importorskip("affine")
    rasterio = pytest.importorskip("rasterio")
    raster = fi.Raster(
        data=np.zeros((1, 4, 4), np.float32),
        transform=affine.Affine(10.0, 0.0, 500000.0, 0.0, -10.0, 4000000.0),
        crs=rasterio.crs.CRS.from_epsg(32631),      # UTM, metres
    )
    area, note = fi.pixel_area_m2(raster)
    assert area == pytest.approx(100.0)
    assert "32631" in note


def test_missing_georeferencing_falls_back_to_the_default_pixel_size():
    raster = fi.Raster(data=np.zeros((1, 4, 4), np.float32))
    area, note = fi.pixel_area_m2(raster)
    assert area == pytest.approx(100.0)             # 10 m default
    assert "no georeferencing" in note


# --------------------------------------------------------------------------- #
#  Accuracy metrics                                                            #
# --------------------------------------------------------------------------- #
def test_perfect_prediction_scores_one_on_every_metric():
    gt = np.array([[1, 1, 0, 0]], dtype=np.float32)
    pred = np.array([[1, 1, 0, 0]], dtype=np.uint8)
    m = fi.compute_metrics(pred, gt)
    assert m["accuracy"] == pytest.approx(100.0, abs=0.01)
    assert m["f1"] == pytest.approx(1.0, abs=1e-3)
    assert m["kappa"] == pytest.approx(1.0, abs=1e-3)
    assert (m["FP"], m["FN"]) == (0, 0)


def test_confusion_counts_are_correct_on_a_hand_checked_case():
    #        TP  FN  FP  TN
    gt = np.array([[1, 1, 0, 0]], dtype=np.float32)
    pred = np.array([[1, 0, 1, 0]], dtype=np.uint8)
    m = fi.compute_metrics(pred, gt)
    assert (m["TP"], m["FN"], m["FP"], m["TN"]) == (1, 1, 1, 1)
    assert m["precision"] == pytest.approx(0.5, abs=1e-3)   # 1 / (1+1)
    assert m["recall"] == pytest.approx(0.5, abs=1e-3)      # 1 / (1+1)
    assert m["f1"] == pytest.approx(0.5, abs=1e-3)
    assert m["accuracy"] == pytest.approx(50.0, abs=0.01)


def test_kappa_is_zero_for_chance_level_agreement():
    """Predicting the majority class on a balanced scene earns no credit."""
    gt = np.array([[1, 1, 0, 0]], dtype=np.float32)
    pred = np.ones((1, 4), dtype=np.uint8)          # everything forest
    assert fi.compute_metrics(pred, gt)["kappa"] == pytest.approx(0.0, abs=1e-3)


def test_nan_ground_truth_pixels_are_excluded_from_metrics():
    """Unlabelled pixels must not be scored as errors."""
    gt = np.array([[1, 1, np.nan, np.nan]], dtype=np.float32)
    pred = np.array([[1, 1, 0, 0]], dtype=np.uint8)
    m = fi.compute_metrics(pred, gt)
    assert m["TP"] + m["FP"] + m["FN"] + m["TN"] == 2      # only 2 labelled
    assert m["accuracy"] == pytest.approx(100.0, abs=0.01)


def test_metrics_do_not_blow_up_when_no_forest_is_predicted():
    """Empty prediction is a real user case; it must return 0, not NaN."""
    gt = np.array([[1, 1, 0, 0]], dtype=np.float32)
    pred = np.zeros((1, 4), dtype=np.uint8)
    m = fi.compute_metrics(pred, gt)
    assert m["precision"] == pytest.approx(0.0, abs=1e-3)
    assert m["recall"] == pytest.approx(0.0, abs=1e-3)
    assert np.isfinite(m["kappa"])


# --------------------------------------------------------------------------- #
#  Error map                                                                   #
# --------------------------------------------------------------------------- #
def test_detailed_error_map_separates_false_positives_from_false_negatives():
    gt = np.array([[1, 1, 0, 0]], dtype=np.float32)
    pred = np.array([[1, 0, 1, 0]], dtype=np.uint8)
    valid = np.ones((1, 4), bool)
    img = fi.build_error_map(pred, gt, valid, style="detailed")
    assert tuple(img[0, 0]) == fi.COL_FOREST   # TP
    assert tuple(img[0, 1]) == fi.COL_ERROR    # FN
    assert tuple(img[0, 2]) == fi.COL_FP       # FP -> distinct colour
    assert tuple(img[0, 3]) == fi.COL_BG       # TN


def test_simple_error_map_collapses_all_errors_to_one_colour():
    gt = np.array([[1, 0]], dtype=np.float32)
    pred = np.array([[0, 1]], dtype=np.uint8)
    valid = np.ones((1, 2), bool)
    img = fi.build_error_map(pred, gt, valid, style="simple")
    assert tuple(img[0, 0]) == fi.COL_ERROR
    assert tuple(img[0, 1]) == fi.COL_ERROR
