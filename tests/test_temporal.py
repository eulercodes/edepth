import numpy as np
import pytest

from edepth.temporal import TemporalSmoother


def _scene(seed=0, size=48):
    rng = np.random.default_rng(seed)
    base = cv2_blur(rng.random((size, size)).astype(np.float32)) + 0.5
    frame = (rng.random((size, size, 3)) * 255).astype(np.uint8)
    return base, frame


def cv2_blur(x):
    import cv2

    return cv2.GaussianBlur(x, (0, 0), 4)


def _flicker(frames):
    return float(np.stack(frames).std(axis=0).mean())


def test_relative_smoothing_removes_scale_flicker():
    rng = np.random.default_rng(1)
    base, frame = _scene()
    raw = [rng.uniform(0.5, 2.0) * base + rng.uniform(-0.5, 0.5) for _ in range(30)]  # per-frame scale/shift
    sm = TemporalSmoother("relative", smooth=0.8)
    out = [sm.update(d, frame) for d in raw]
    assert _flicker(out) < 0.1 * _flicker(raw)
    assert all((o >= 0).all() for o in out)


def test_zero_smooth_is_identity():
    base, frame = _scene()
    sm = TemporalSmoother("relative", smooth=0.0)
    np.testing.assert_allclose(sm.update(base, frame), base)
    np.testing.assert_allclose(sm.update(2 * base, frame), 2 * base)


def test_scene_cut_resets():
    base, _ = _scene(0)
    dark = np.zeros((48, 48, 3), np.uint8)
    bright = np.full((48, 48, 3), 255, np.uint8)
    new = base * 3.0 + 2.0  # positively related to ``base``, so only the frame difference can trigger a reset

    sm = TemporalSmoother("relative", smooth=0.9)
    for _ in range(5):
        sm.update(base, dark)
    np.testing.assert_allclose(sm.update(new, bright), new, rtol=1e-6)  # cut: no blending with the old scene

    sm = TemporalSmoother("relative", smooth=0.9)
    for _ in range(5):
        sm.update(base, dark)
    out = sm.update(new, dark)  # same thumbnail: aligned to the old scale instead of passed through
    assert not np.allclose(out, new, rtol=1e-3)


def test_metric_mode_blends_without_alignment():
    base, frame = _scene()
    sm = TemporalSmoother("metric", smooth=0.5)
    sm.update(base, frame)
    out = sm.update(base + 1.0, frame)
    np.testing.assert_allclose(out, base + 0.5, atol=1e-5)  # plain EMA, depth in metres is not re-scaled


def test_inverted_frame_is_treated_as_cut():
    base, frame = _scene()
    sm = TemporalSmoother("relative", smooth=0.8)
    sm.update(base, frame)
    inv = base.max() - base  # negatively correlated with previous output -> no valid scale
    np.testing.assert_allclose(sm.update(inv, frame), inv, rtol=1e-6)


def test_validation():
    with pytest.raises(ValueError):
        TemporalSmoother("relative", smooth=1.0)
    with pytest.raises(ValueError):
        TemporalSmoother("weird")
