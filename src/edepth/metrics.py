"""Standard depth-estimation metrics and evaluation-protocol helpers.

Conventions (identical to the NYUv2 / KITTI literature):

``abs_rel``  mean |d - d*| / d*             ``sq_rel``    mean (d - d*)^2 / d*
``rmse``     sqrt(mean (d - d*)^2)          ``rmse_log``  sqrt(mean (log d - log d*)^2)
``log10``    mean |log10 d - log10 d*|      ``silog``     100 * sqrt(mean g^2 - mean(g)^2)
``d1/d2/d3`` fraction with max(d/d*, d*/d) < 1.25 / 1.25^2 / 1.25^3

``silog`` here is the *KITTI-benchmark* definition (variance of the log error, lambda = 1, x100).
v1 reported it with lambda = 0.85, which is a training-loss weighting, not the benchmark metric.
Per-image values are averaged over images (v1 averaged per-batch means).
"""

from __future__ import annotations

import torch

from .losses import lsq_scale_shift

METRIC_NAMES = ("abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "silog", "d1", "d2", "d3")
_EPS = 1e-6


def valid_depth_mask(gt: torch.Tensor, min_depth: float, max_depth: float) -> torch.Tensor:
    return torch.isfinite(gt) & (gt > min_depth) & (gt < max_depth)


def eval_crop_mask(height: int, width: int, kind: str | None, device=None) -> torch.Tensor:
    """Boolean ``(H, W)`` mask of the standard evaluation crop.

    ``"garg"``: KITTI (Garg et al., ECCV 2016).  ``"eigen"``: NYUv2 (Eigen et al., 2014), defined
    for 480x640 frames and scaled proportionally for other sizes.
    """
    m = torch.zeros(height, width, dtype=torch.bool, device=device)
    if kind is None:
        m[:] = True
    elif kind == "garg":
        m[
            int(0.40810811 * height) : int(0.99189189 * height),
            int(0.03594771 * width) : int(0.96405229 * width),
        ] = True
    elif kind == "eigen":
        m[
            int(45 / 480 * height) : int(471 / 480 * height), int(41 / 640 * width) : int(601 / 640 * width)
        ] = True
    else:
        raise ValueError(f"unknown crop {kind!r}")
    return m


def relative_to_depth(
    pred_disp: torch.Tensor,
    gt_depth: torch.Tensor,
    mask: torch.Tensor,
    min_depth: float,
    max_depth: float,
) -> torch.Tensor:
    """Evaluation protocol for *relative* models (MiDaS / Depth Anything zero-shot tables).

    Fit scale and shift in **disparity** space (least squares against ``1 / gt``) per image, clamp
    to the valid range, invert to depth.  ``(B, 1, H, W)`` in and out.
    """
    b = pred_disp.shape[0]
    p = pred_disp.reshape(b, -1).float()
    gt_disp = torch.where(mask, 1.0 / gt_depth.clamp_min(_EPS), torch.zeros_like(gt_depth)).reshape(b, -1)
    s, t = lsq_scale_shift(p, gt_disp, mask.reshape(b, -1))
    disp = (s * p + t).clamp(min=1.0 / max_depth, max=1.0 / max(min_depth, _EPS))
    return (1.0 / disp).reshape_as(pred_disp)


def depth_metrics(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-image metrics, each a ``(B,)`` tensor (NaN for images without valid pixels)."""
    b = pred.shape[0]
    p = pred.reshape(b, -1).double().clamp_min(_EPS)
    g = gt.reshape(b, -1).double().clamp_min(_EPS)
    m = mask.reshape(b, -1)
    n = m.sum(1).double()
    nan = torch.full_like(n, float("nan"))

    def mean(x: torch.Tensor) -> torch.Tensor:
        return torch.where(n > 0, (x * m).sum(1) / n.clamp_min(1), nan)

    diff = p - g
    log_diff = torch.log(p) - torch.log(g)
    ratio = torch.maximum(p / g, g / p)
    out = {
        "abs_rel": mean(diff.abs() / g),
        "sq_rel": mean(diff**2 / g),
        "rmse": mean(diff**2).sqrt(),
        "rmse_log": mean(log_diff**2).sqrt(),
        "log10": mean((torch.log10(p) - torch.log10(g)).abs()),
        "silog": 100.0 * (mean(log_diff**2) - mean(log_diff) ** 2).clamp_min(0).sqrt(),
        "d1": mean((ratio < 1.25).double()),
        "d2": mean((ratio < 1.25**2).double()),
        "d3": mean((ratio < 1.25**3).double()),
    }
    return {k: v.float() for k, v in out.items()}


class MetricMeter:
    """Accumulates per-image metrics (sum + image count) so results can be all-reduced."""

    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        self.sums = torch.zeros(len(METRIC_NAMES), dtype=torch.float64, device=self.device)
        self.count = torch.zeros(len(METRIC_NAMES), dtype=torch.float64, device=self.device)

    def update(self, per_image: dict[str, torch.Tensor]) -> None:
        for i, name in enumerate(METRIC_NAMES):
            v = per_image[name].detach().double().to(self.device)
            ok = torch.isfinite(v)
            self.sums[i] += v[ok].sum()
            self.count[i] += ok.sum()

    def all_reduce(self) -> None:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(self.sums)
            torch.distributed.all_reduce(self.count)

    def compute(self) -> dict[str, float]:
        mean = self.sums / self.count.clamp_min(1)
        return {
            name: (float(mean[i]) if self.count[i] > 0 else float("nan"))
            for i, name in enumerate(METRIC_NAMES)
        }

    @property
    def num_images(self) -> int:
        return int(self.count.max().item())


__all__ = [
    "METRIC_NAMES",
    "MetricMeter",
    "depth_metrics",
    "eval_crop_mask",
    "relative_to_depth",
    "valid_depth_mask",
]
