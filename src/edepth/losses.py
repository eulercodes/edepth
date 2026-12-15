"""Depth losses with correct masking.

All losses take ``pred, target`` of shape ``(B, 1, H, W)`` (or ``(B, H, W)``) and a boolean
``mask`` of the same shape marking valid ground-truth pixels, and return a scalar.  Statistics
are computed *per image* over valid pixels and then averaged over the images that have any,
so an image with 5 % valid pixels (sparse LiDAR) weighs as much as a dense one.

Which loss for which output (see docs/LITERATURE.md):

``ssi`` + ``gm``   affine-invariant *disparity*  (MiDaS / DPT / Depth Anything)
``silog``          metric depth                   (Eigen et al. 2014; BTS, AdaBins, ZoeDepth ...)
``berhu``          metric depth                   (Laina et al. 2016)

v1's losses all crashed (``apply_mask_safely`` returned a ``(tensor, count)`` tuple that the loss
code then treated as a tensor) and compared a sigmoid output in [0, 1] with metric targets.
"""

from __future__ import annotations

import torch
from torch import nn

from .config import LossConfig

_EPS = 1e-6


# --------------------------------------------------------------------------- helpers
def _prepare(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """-> float32 ``(B, H, W)`` pred / target and bool mask; validates shapes."""
    if pred.shape != target.shape:
        raise ValueError(f"pred {tuple(pred.shape)} and target {tuple(target.shape)} differ")
    if pred.ndim == 4:
        if pred.shape[1] != 1:
            raise ValueError("expected a single channel")
        pred, target = pred[:, 0], target[:, 0]
        mask = mask[:, 0] if mask is not None and mask.ndim == 4 else mask
    if pred.ndim != 3:
        raise ValueError(f"expected (B,H,W) or (B,1,H,W), got {tuple(pred.shape)}")
    target = target.float()
    if mask is None:
        mask = torch.isfinite(target) & (target > 0)
    if mask.shape != pred.shape:
        raise ValueError(f"mask {tuple(mask.shape)} does not match {tuple(pred.shape)}")
    mask = mask.bool() & torch.isfinite(target)
    return pred.float(), torch.where(mask, target, torch.zeros_like(target)), mask


def _zero(pred: torch.Tensor) -> torch.Tensor:
    return pred.sum() * 0.0  # keeps the graph alive when nothing is valid


def _mean_over_valid_images(per_image: torch.Tensor, valid: torch.Tensor, pred: torch.Tensor):
    return per_image[valid].mean() if bool(valid.any()) else _zero(pred)


def robust_normalize(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MiDaS normalisation of ``(B, N)`` values: subtract the masked median, divide by the
    masked mean absolute deviation.  Rows without valid pixels must be removed beforehand."""
    n = mask.sum(1, keepdim=True).clamp_min(1)
    med = torch.nanmedian(torch.where(mask, x, torch.full_like(x, float("nan"))), dim=1, keepdim=True).values
    scale = ((x - med).abs() * mask).sum(1, keepdim=True) / n
    return (x - med) / (scale + _EPS)


def lsq_scale_shift(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
    """Closed-form least-squares ``s, t`` minimising ``sum_mask (s*pred + t - target)^2`` per row.

    ``(B, N)`` inputs, returns two ``(B, 1)`` tensors.  Degenerate rows (constant prediction)
    fall back to ``s = 0, t = mean(target)``.
    """
    m = mask.to(pred.dtype)
    n = m.sum(1, keepdim=True).clamp_min(1)
    sp, st = (pred * m).sum(1, keepdim=True), (target * m).sum(1, keepdim=True)
    spp, spt = (pred * pred * m).sum(1, keepdim=True), (pred * target * m).sum(1, keepdim=True)
    det = n * spp - sp * sp
    ok = det.abs() > 1e-8 * n * n
    safe = torch.where(ok, det, torch.ones_like(det))
    s = torch.where(ok, (n * spt - sp * st) / safe, torch.zeros_like(det))
    t = torch.where(ok, (spp * st - sp * spt) / safe, st / n)
    return s, t


# --------------------------------------------------------------------------- losses
class SiLogLoss(nn.Module):
    """Scale-invariant log loss (Eigen et al., NeurIPS 2014) in the form used by BTS / AdaBins.

    ``alpha * sqrt( mean(g^2) - lambda * mean(g)^2 )`` with ``g = log(pred) - log(target)``.
    ``lambda = 1`` is fully scale invariant; ``0.85`` keeps some absolute-scale signal, which is
    what you want when training *metric* depth.  Needs strictly positive predictions.
    """

    def __init__(self, lam: float = 0.85, alpha: float = 10.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.lam, self.alpha, self.eps = lam, alpha, eps

    def forward(self, pred, target, mask=None):
        pred, target, mask = _prepare(pred, target, mask)
        g = torch.log(pred.clamp_min(_EPS)) - torch.log(target.clamp_min(_EPS))
        m = mask.flatten(1).to(g.dtype)
        g = g.flatten(1) * m
        n = m.sum(1).clamp_min(1)
        mean, mean_sq = g.sum(1) / n, (g * g).sum(1) / n
        per_image = self.alpha * torch.sqrt((mean_sq - self.lam * mean**2).clamp_min(0) + self.eps)
        return _mean_over_valid_images(per_image, m.sum(1) > 0, pred)


class ScaleShiftInvariantLoss(nn.Module):
    """Affine-invariant L1 loss (MiDaS, Ranftl et al. TPAMI 2022; Depth Anything L_ssi).

    Prediction and target are each normalised per image (median / mean absolute deviation) so the
    unknown scale and shift of relative predictions drop out, then compared with an L1 loss.
    ``trim`` > 0 ignores that fraction of highest-error pixels per image (robust to label noise).
    """

    def __init__(self, trim: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= trim < 1.0:
            raise ValueError("trim must be in [0, 1)")
        self.trim = trim

    def forward(self, pred, target, mask=None):
        pred, target, mask = _prepare(pred, target, mask)
        p, t, m = pred.flatten(1), target.flatten(1), mask.flatten(1)
        valid = m.any(1)
        if not bool(valid.any()):
            return _zero(pred)
        p, t, m = p[valid], t[valid], m[valid]
        err = (robust_normalize(p, m) - robust_normalize(t, m)).abs()
        n = m.sum(1)
        if self.trim > 0:
            err = torch.where(m, err, torch.full_like(err, -1.0))  # invalid sort last
            err, _ = err.sort(dim=1, descending=True)
            k = (n.float() * self.trim).floor().long()
            rank = torch.arange(err.shape[1], device=err.device)[None]
            keep = (rank >= k[:, None]) & (rank < n[:, None])
        else:
            keep = m
        return ((err * keep).sum(1) / keep.sum(1).clamp_min(1)).mean()


class GradientMatchingLoss(nn.Module):
    """Multi-scale gradient matching on the aligned residual (MiDaS Eq. 11, Depth Anything L_gm).

    Penalises differences between the *spatial gradients* of prediction and target, which
    sharpens depth discontinuities.  Scale ``k`` subsamples by ``2**k``.  Only pixel pairs where
    both neighbours are valid contribute (v1 rolled masks around gradient borders incorrectly).
    """

    def __init__(self, scales: int = 4) -> None:
        super().__init__()
        self.scales = scales

    def forward(self, pred, target, mask=None):
        pred, target, mask = _prepare(pred, target, mask)
        b, h, w = pred.shape
        p, t, m = pred.flatten(1), target.flatten(1), mask.flatten(1)
        valid = m.any(1)
        if not bool(valid.any()):
            return _zero(pred)
        p, t, m = p[valid], t[valid], m[valid]
        res = (robust_normalize(p, m) - robust_normalize(t, m)).view(-1, h, w)
        m = m.view(-1, h, w)
        total = res.new_zeros(())
        for k in range(self.scales):
            step = 2**k
            r, mk = res[:, ::step, ::step], m[:, ::step, ::step]
            if r.shape[1] < 2 or r.shape[2] < 2:
                break
            dx, mx = (r[:, :, 1:] - r[:, :, :-1]).abs(), mk[:, :, 1:] & mk[:, :, :-1]
            dy, my = (r[:, 1:, :] - r[:, :-1, :]).abs(), mk[:, 1:, :] & mk[:, :-1, :]
            num = (dx * mx).flatten(1).sum(1) + (dy * my).flatten(1).sum(1)
            den = (mx.flatten(1).sum(1) + my.flatten(1).sum(1)).clamp_min(1)
            total = total + (num / den).mean()
        return total


class BerHuLoss(nn.Module):
    """Reverse Huber (Laina et al. 2016): L1 below ``c``, L2 above; ``c = frac * max|err|``."""

    def __init__(self, frac: float = 0.2) -> None:
        super().__init__()
        self.frac = frac

    def forward(self, pred, target, mask=None):
        pred, target, mask = _prepare(pred, target, mask)
        e = (pred - target).abs().flatten(1)
        m = mask.flatten(1)
        valid = m.any(1)
        if not bool(valid.any()):
            return _zero(pred)
        e, m = e[valid], m[valid]
        c = (self.frac * (e * m).amax(1, keepdim=True)).detach().clamp_min(_EPS)
        loss = torch.where(e <= c, e, (e * e + c * c) / (2 * c))
        return ((loss * m).sum(1) / m.sum(1).clamp_min(1)).mean()


class CompositeLoss(nn.Module):
    """Weighted sum of named terms.  ``forward`` returns ``(total, {name: detached value})``."""

    def __init__(self, terms: dict[str, nn.Module], weights: dict[str, float]) -> None:
        super().__init__()
        self.terms = nn.ModuleDict(terms)
        self.weights = dict(weights)

    def forward(self, pred, target, mask=None):
        total = pred.new_zeros((), dtype=torch.float32)
        parts: dict[str, torch.Tensor] = {}
        for name, fn in self.terms.items():
            w = self.weights[name]
            if w == 0:
                continue
            value = fn(pred, target, mask)
            parts[name] = value.detach()
            total = total + w * value
        return total, parts


def build_loss(cfg: LossConfig) -> CompositeLoss:
    factories = {
        "ssi": lambda: ScaleShiftInvariantLoss(trim=cfg.ssi_trim),
        "gm": lambda: GradientMatchingLoss(scales=cfg.gm_scales),
        "silog": lambda: SiLogLoss(lam=cfg.silog_lambda, alpha=cfg.silog_alpha),
        "berhu": lambda: BerHuLoss(),
    }
    return CompositeLoss({k: factories[k]() for k in cfg.terms}, cfg.terms)


__all__ = [
    "BerHuLoss",
    "CompositeLoss",
    "GradientMatchingLoss",
    "ScaleShiftInvariantLoss",
    "SiLogLoss",
    "build_loss",
    "lsq_scale_shift",
    "robust_normalize",
]
