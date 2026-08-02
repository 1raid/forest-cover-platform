"""Tests for the sliding-window inference engine.

The engine takes any `prob_patch_fn`, so it can be exercised with a deterministic
fake instead of the trained network. That means the tiling, edge coverage,
overlap averaging, NaN skipping, and thresholding are all verified with no GPU,
no torch, and no checkpoint.
"""

import numpy as np

import forest_inference as fi


def constant_prob(value):
    """A prob function that returns the same probability for every pixel."""
    def _fn(patch):
        return np.full(patch.shape[1:], value, dtype=np.float32)
    return _fn


def left_half_prob(patch):
    """High probability on the left half of the patch, low on the right."""
    p = np.zeros(patch.shape[1:], np.float32)
    p[:, : patch.shape[2] // 2] = 1.0
    return p


# --------------------------------------------------------------------------- #
#  Shape & coverage                                                            #
# --------------------------------------------------------------------------- #
def test_output_shape_matches_input_scene():
    features = np.ones((3, 128, 96), np.float32)
    prob, pred = fi.infer_full_image(features, constant_prob(0.9),
                                     patch_size=64, stride=32, threshold=0.8)
    assert prob.shape == (128, 96)
    assert pred.shape == (128, 96)


def test_every_pixel_is_covered_when_dimensions_are_not_multiples_of_stride():
    """Edge passes must reach the last column and row, leaving no gap."""
    features = np.ones((3, 100, 70), np.float32)   # neither divides by 64 or 32
    prob, _ = fi.infer_full_image(features, constant_prob(1.0),
                                  patch_size=64, stride=32, threshold=0.5)
    # A constant prob of 1.0 means any uncovered pixel would remain 0.
    assert prob.min() > 0.99, "some pixels were never visited by the window"


def test_scene_smaller_than_one_patch_is_padded_and_cropped_back():
    features = np.ones((3, 20, 25), np.float32)
    prob, pred = fi.infer_full_image(features, constant_prob(1.0),
                                     patch_size=64, stride=32, threshold=0.5)
    assert prob.shape == (20, 25)
    assert pred.shape == (20, 25)
    assert pred.all()


# --------------------------------------------------------------------------- #
#  Probability values & overlap averaging                                      #
# --------------------------------------------------------------------------- #
def test_constant_probability_is_preserved_through_overlap_averaging():
    """Averaging N identical overlapping predictions must not drift the value."""
    features = np.ones((3, 128, 128), np.float32)
    prob, _ = fi.infer_full_image(features, constant_prob(0.42),
                                  patch_size=64, stride=32, threshold=0.5)
    np.testing.assert_allclose(prob, 0.42, atol=1e-5)


def test_probabilities_stay_within_unit_range():
    features = np.ones((3, 96, 96), np.float32)
    prob, _ = fi.infer_full_image(features, left_half_prob,
                                  patch_size=64, stride=32, threshold=0.5)
    assert prob.min() >= 0.0 and prob.max() <= 1.0


def test_spatial_structure_is_preserved():
    """A left-biased prob function must produce a left-biased map."""
    features = np.ones((3, 128, 128), np.float32)
    prob, _ = fi.infer_full_image(features, left_half_prob,
                                  patch_size=64, stride=64, threshold=0.5)
    assert prob[:, :32].mean() > prob[:, -32:].mean()


# --------------------------------------------------------------------------- #
#  NaN / nodata handling                                                       #
# --------------------------------------------------------------------------- #
def test_patches_containing_nan_are_skipped():
    """A fully-NaN scene yields no contributions, so the map stays zero."""
    features = np.full((3, 128, 128), np.nan, dtype=np.float32)
    prob, pred = fi.infer_full_image(features, constant_prob(1.0),
                                     patch_size=64, stride=32, threshold=0.5)
    assert prob.sum() == 0
    assert pred.sum() == 0


def test_nan_region_does_not_poison_the_valid_region():
    """Clean areas must still be predicted when part of the scene is nodata."""
    features = np.ones((3, 128, 128), np.float32)
    features[:, :64, :64] = np.nan
    prob, _ = fi.infer_full_image(features, constant_prob(1.0),
                                  patch_size=64, stride=64, threshold=0.5)
    assert prob[64:, 64:].mean() > 0.99   # clean quadrant predicted
    assert np.isfinite(prob).all()        # no NaN leaked into the output


# --------------------------------------------------------------------------- #
#  Thresholding                                                                #
# --------------------------------------------------------------------------- #
def test_threshold_is_applied_strictly_above():
    features = np.ones((3, 64, 64), np.float32)
    _, pred = fi.infer_full_image(features, constant_prob(0.80),
                                  patch_size=64, stride=64, threshold=0.80)
    assert pred.sum() == 0, "prob equal to the threshold must not count as forest"


def test_threshold_prob_rebinarises_a_cached_map():
    """This is what makes the UI slider instant: no re-inference."""
    prob = np.array([[0.1, 0.5, 0.9]], dtype=np.float32)
    np.testing.assert_array_equal(fi.threshold_prob(prob, 0.8), [[0, 0, 1]])
    np.testing.assert_array_equal(fi.threshold_prob(prob, 0.4), [[0, 1, 1]])
    assert fi.threshold_prob(prob, 0.8).dtype == np.uint8


def test_lower_threshold_never_predicts_less_forest():
    """Monotonicity: relaxing the cut-off can only add forest, never remove it."""
    rng = np.random.default_rng(42)
    prob = rng.random((32, 32)).astype(np.float32)
    counts = [fi.threshold_prob(prob, t).sum() for t in (0.2, 0.5, 0.8)]
    assert counts[0] >= counts[1] >= counts[2]


# --------------------------------------------------------------------------- #
#  Progress callback                                                           #
# --------------------------------------------------------------------------- #
def test_progress_callback_runs_and_ends_at_one():
    seen = []
    features = np.ones((3, 128, 128), np.float32)
    fi.infer_full_image(features, constant_prob(0.5), patch_size=64, stride=32,
                        threshold=0.5, progress_cb=seen.append)
    assert seen and seen[-1] == 1.0
    assert all(0.0 <= v <= 1.0 for v in seen)
