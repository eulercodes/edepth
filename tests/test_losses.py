import numpy as np
import pytest
import torch

from edepth.config import LossConfig
from edepth.losses import (
    BerHuLoss,
    GradientMatchingLoss,
    ScaleShiftInvariantLoss,
    SiLogLoss,
    build_loss,
    lsq_scale_shift,
    robust_normalize,
)


def rand_case(b=3, h=24, w=32, valid=0.7, seed=0):
    g = torch.Generator().manual_seed(seed)
    target = torch.rand(b, 1, h, w, generator=g) * 9 + 0.5
    pred = target * (1 + 0.1 * torch.randn(b, 1, h, w, generator=g))
    mask = torch.rand(b, 1, h, w, generator=g) < valid
    return pred.abs() + 1e-3, target, mask


# ------------------------------------------------------------------ SiLog
def numpy_silog(pred, target, mask, lam, alpha, eps=1e-6):
    vals = []
    for p, t, m in zip(pred[:, 0].numpy(), target[:, 0].numpy(), mask[:, 0].numpy()):
        g = np.log(p[m]) - np.log(t[m])
        vals.append(alpha * np.sqrt(max((g**2).mean() - lam * g.mean() ** 2, 0) + eps))
    return float(np.mean(vals))


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.85, 1.0])
def test_silog_matches_numpy_reference(lam):
    pred, target, mask = rand_case()
    got = SiLogLoss(lam=lam, alpha=10.0)(pred, target, mask)
    assert float(got) == pytest.approx(numpy_silog(pred, target, mask, lam, 10.0), rel=1e-4)


def test_silog_is_zero_for_perfect_and_scale_invariant_for_lambda_one():
    pred, target, mask = rand_case()
    assert float(SiLogLoss(lam=1.0, eps=1e-12)(target, target, mask)) < 1e-4
    a = SiLogLoss(lam=1.0)(target * 2.7, target, mask)
    assert float(a) < 0.02  # pure scale error costs ~nothing at lambda=1
    assert float(SiLogLoss(lam=0.85)(target * 2.7, target, mask)) > 1.0  # but is penalised at 0.85


def test_masked_pixels_have_no_influence():
    pred, target, mask = rand_case()
    corrupted = pred.clone()
    corrupted[~mask] = 1e6
    for loss in (SiLogLoss(), ScaleShiftInvariantLoss(), GradientMatchingLoss(), BerHuLoss()):
        assert float(loss(pred, target, mask)) == pytest.approx(
            float(loss(corrupted, target, mask)), rel=1e-4
        ), loss


def test_all_invalid_gives_zero_loss_with_a_graph():
    pred = torch.rand(2, 1, 8, 8, requires_grad=True)
    target = torch.zeros(2, 1, 8, 8)
    for loss in (SiLogLoss(), ScaleShiftInvariantLoss(), GradientMatchingLoss(), BerHuLoss()):
        out = loss(pred, target, torch.zeros_like(target, dtype=torch.bool))
        assert float(out.detach()) == 0.0
        out.backward()  # must not raise
    # default mask (target > 0) also yields "nothing valid"
    assert float(SiLogLoss()(pred, target).detach()) == 0.0


def test_image_with_no_valid_pixels_is_excluded_not_averaged_as_zero():
    pred, target, mask = rand_case(b=2)
    mask2 = mask.clone()
    mask2[1] = False
    full = SiLogLoss()(pred[:1], target[:1], mask[:1])
    assert float(SiLogLoss()(pred, target, mask2)) == pytest.approx(float(full), rel=1e-5)


# ------------------------------------------------------------------ SSI
def test_ssi_is_invariant_to_scale_and_shift_of_the_prediction():
    pred, target, mask = rand_case()
    loss = ScaleShiftInvariantLoss()
    base = float(loss(pred, target, mask))
    assert float(loss(pred * 3.1 + 0.7, target, mask)) == pytest.approx(base, rel=1e-3, abs=1e-4)
    assert float(loss(target * 5 - 2, target, mask)) < 1e-4


def test_ssi_penalises_structure_errors():
    pred, target, mask = rand_case()
    loss = ScaleShiftInvariantLoss()
    # NB: an independent tensor - rand_like(pred) would replay the seed-0 stream that built `target`
    unrelated = torch.rand(pred.shape, generator=torch.Generator().manual_seed(123))
    assert float(loss(unrelated, target, mask)) > 5 * float(loss(pred, target, mask))


def test_ssi_trim_ignores_the_worst_pixels():
    pred, target, mask = rand_case(valid=1.0)
    bad = pred.clone()
    bad[:, :, :2, :2] = 1e3  # a few wild outliers (4 of 768 px per image)
    plain = float(ScaleShiftInvariantLoss(trim=0.0)(bad, target, mask))
    trimmed = float(ScaleShiftInvariantLoss(trim=0.1)(bad, target, mask))
    assert trimmed < plain
    assert float(ScaleShiftInvariantLoss(trim=0.1)(pred, target, mask)) < plain


def test_ssi_gradient_is_finite_and_nonzero():
    pred, target, mask = rand_case()
    pred.requires_grad_(True)
    ScaleShiftInvariantLoss(trim=0.2)(pred, target, mask).backward()
    assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0


def test_robust_normalize_statistics():
    x = torch.rand(2, 500) * 4 + 3
    m = torch.ones_like(x, dtype=torch.bool)
    z = robust_normalize(x, m)
    assert z.median(1).values.abs().max() < 1e-3
    assert z.abs().mean(1) == pytest.approx(1.0, abs=1e-3)


def test_lsq_scale_shift_recovers_exact_affine_map():
    p = torch.rand(2, 400)
    s_true, t_true = torch.tensor([[2.5], [0.3]]), torch.tensor([[-1.0], [4.0]])
    m = torch.rand(2, 400) < 0.6
    s, t = lsq_scale_shift(p, s_true * p + t_true, m)
    assert torch.allclose(s, s_true, atol=1e-4) and torch.allclose(t, t_true, atol=1e-4)


def test_lsq_degenerate_prediction_does_not_blow_up():
    p = torch.ones(1, 100)
    s, t = lsq_scale_shift(p, torch.rand(1, 100), torch.ones(1, 100, dtype=torch.bool))
    assert torch.isfinite(s).all() and torch.isfinite(t).all() and float(s) == 0.0


# ------------------------------------------------------------------ GM
def test_gradient_matching_zero_for_affine_copy_and_positive_for_noise():
    pred, target, mask = rand_case(valid=1.0)
    loss = GradientMatchingLoss(scales=3)
    assert float(loss(target * 2 + 1, target, mask)) < 1e-3
    assert float(loss(pred + 0.5 * torch.randn_like(pred), target, mask)) > float(loss(pred, target, mask))


def test_gradient_matching_ignores_pairs_that_touch_invalid_pixels():
    h, w = 16, 16
    target = torch.rand(1, 1, h, w) + 1
    pred = target.clone()
    mask = torch.ones(1, 1, h, w, dtype=torch.bool)
    mask[:, :, :, 8] = False  # a vertical stripe of invalid pixels
    pred[:, :, :, 8] = 100.0  # garbage inside the stripe must not leak through its neighbours' gradients
    assert float(GradientMatchingLoss(scales=1)(pred, target, mask)) < 1e-3


# ------------------------------------------------------------------ BerHu / composite / API
def test_berhu_matches_definition_on_a_simple_case():
    pred = torch.tensor([[[[1.0, 2.0], [3.0, 10.0]]]])
    target = torch.tensor([[[[1.0, 1.0], [1.0, 1.0]]]])
    mask = torch.ones_like(target, dtype=torch.bool)
    # |e| = [0,1,2,9]; c = 0.2*9 = 1.8; losses = [0, 1, (4+3.24)/3.6, (81+3.24)/3.6]
    expect = np.mean([0, 1, (4 + 1.8**2) / 3.6, (81 + 1.8**2) / 3.6])
    assert float(BerHuLoss(0.2)(pred, target, mask)) == pytest.approx(expect, rel=1e-5)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="differ"):
        SiLogLoss()(torch.rand(1, 1, 8, 8), torch.rand(1, 1, 8, 9))


def test_accepts_bhw_and_b1hw_equivalently():
    pred, target, mask = rand_case()
    a = SiLogLoss()(pred, target, mask)
    b = SiLogLoss()(pred[:, 0], target[:, 0], mask[:, 0])
    assert float(a) == pytest.approx(float(b))


def test_composite_loss_weights_and_reports_parts():
    pred, target, mask = rand_case()
    comp = build_loss(LossConfig(terms={"ssi": 1.0, "gm": 2.0}))
    total, parts = comp(pred, target, mask)
    assert set(parts) == {"ssi", "gm"}
    assert float(total) == pytest.approx(float(parts["ssi"]) + 2 * float(parts["gm"]), rel=1e-5)
    assert all(not v.requires_grad for v in parts.values())


def test_works_under_bfloat16_inputs():
    pred, target, mask = rand_case()
    out = SiLogLoss()(pred.bfloat16(), target, mask)
    assert out.dtype == torch.float32 and torch.isfinite(out)
