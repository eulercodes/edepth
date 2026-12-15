import numpy as np
import pytest
import torch

from edepth.metrics import (
    METRIC_NAMES,
    MetricMeter,
    depth_metrics,
    eval_crop_mask,
    relative_to_depth,
    valid_depth_mask,
)


def numpy_reference(p, g):
    thresh = np.maximum(p / g, g / p)
    d = np.log(p) - np.log(g)
    return {
        "abs_rel": np.mean(np.abs(p - g) / g),
        "sq_rel": np.mean((p - g) ** 2 / g),
        "rmse": np.sqrt(np.mean((p - g) ** 2)),
        "rmse_log": np.sqrt(np.mean(d**2)),
        "log10": np.mean(np.abs(np.log10(p) - np.log10(g))),
        "silog": 100 * np.sqrt(np.mean(d**2) - np.mean(d) ** 2),
        "d1": np.mean(thresh < 1.25),
        "d2": np.mean(thresh < 1.25**2),
        "d3": np.mean(thresh < 1.25**3),
    }


def test_metrics_match_numpy_reference():
    rng = np.random.default_rng(0)
    g = rng.uniform(0.5, 9, (2, 30, 40)).astype(np.float32)
    p = (g * rng.uniform(0.7, 1.4, g.shape)).astype(np.float32)
    mask = rng.random(g.shape) < 0.8
    got = depth_metrics(torch.from_numpy(p), torch.from_numpy(g), torch.from_numpy(mask))
    for i in range(2):
        ref = numpy_reference(p[i][mask[i]], g[i][mask[i]])
        for k in METRIC_NAMES:
            assert float(got[k][i]) == pytest.approx(ref[k], rel=2e-4, abs=1e-6), k


def test_perfect_prediction():
    g = torch.rand(1, 1, 16, 16) + 1
    m = depth_metrics(g, g, torch.ones_like(g, dtype=torch.bool))
    for k in ("abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "silog"):
        assert float(m[k]) < 1e-5, k
    assert float(m["d1"]) == 1.0


def test_silog_metric_is_scale_invariant_unlike_v1s_085_variant():
    g = torch.rand(1, 1, 32, 32) + 1
    m = torch.ones_like(g, dtype=torch.bool)
    assert float(depth_metrics(g * 3, g, m)["silog"]) < 1e-2


def test_image_without_valid_pixels_is_nan_and_skipped_by_the_meter():
    g = torch.rand(2, 1, 8, 8) + 1
    mask = torch.ones_like(g, dtype=torch.bool)
    mask[1] = False
    per = depth_metrics(g * 1.1, g, mask)
    assert torch.isnan(per["abs_rel"][1]) and torch.isfinite(per["abs_rel"][0])
    meter = MetricMeter()
    meter.update(per)
    assert meter.num_images == 1
    assert meter.compute()["abs_rel"] == pytest.approx(float(per["abs_rel"][0]))


def test_meter_averages_over_images_not_over_pixels():
    meter = MetricMeter()
    g = torch.ones(2, 1, 4, 4) * 2
    p = g.clone()
    p[0] = 2.2  # 10 % error on image 0
    mask = torch.zeros_like(g, dtype=torch.bool)
    mask[0] = True  # image 0: 16 valid pixels
    mask[1, :, 0, 0] = True  # image 1: a single valid pixel, perfect
    meter.update(depth_metrics(p, g, mask))
    assert meter.compute()["abs_rel"] == pytest.approx(0.05, rel=1e-4)  # (0.1 + 0) / 2


def test_valid_depth_mask():
    gt = torch.tensor([0.0, 0.05, 1.0, 10.0, 11.0, float("nan"), float("inf")])
    assert valid_depth_mask(gt, 0.1, 10.0).tolist() == [False, False, True, False, False, False, False]


def test_crops():
    assert eval_crop_mask(480, 640, None).all()
    eigen = eval_crop_mask(480, 640, "eigen")
    assert eigen.sum() == (471 - 45) * (601 - 41)
    garg = eval_crop_mask(352, 1216, "garg")
    assert garg[: int(0.408 * 352)].sum() == 0 and garg.any()
    with pytest.raises(ValueError):
        eval_crop_mask(10, 10, "nope")


def test_relative_alignment_recovers_depth_from_scaled_shifted_disparity():
    """A relative model is only defined up to scale/shift of disparity; the protocol must undo it."""
    gt = torch.rand(2, 1, 24, 24) * 6 + 1
    mask = torch.ones_like(gt, dtype=torch.bool)
    disp = 1.0 / gt
    pred = 3.7 * disp + 0.21  # unknown affine transform of the true disparity
    depth = relative_to_depth(pred, gt, mask, 0.1, 10.0)
    assert torch.allclose(depth, gt, rtol=1e-3)
    assert float(depth_metrics(depth, gt, mask)["abs_rel"].max()) < 1e-3


def test_relative_alignment_clamps_to_valid_range():
    gt = torch.rand(1, 1, 16, 16) * 3 + 1
    mask = torch.ones_like(gt, dtype=torch.bool)
    pred = torch.randn(1, 1, 16, 16)
    depth = relative_to_depth(pred, gt, mask, 0.5, 8.0)
    assert depth.min() >= 0.5 - 1e-5 and depth.max() <= 8.0 + 1e-5 and torch.isfinite(depth).all()
