"""Validation / benchmark loop shared by the trainer and ``edepth eval``."""

from __future__ import annotations

import contextlib
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from .config import DataConfig, ModelConfig
from .metrics import (
    MetricMeter,
    depth_metrics,
    eval_crop_mask,
    relative_to_depth,
    valid_depth_mask,
)


def autocast_context(device: torch.device, precision: str):
    """``torch.autocast`` for bf16/fp16, a no-op for fp32 (and for fp16 on CPU)."""
    if precision == "fp32" or (precision == "fp16" and device.type != "cuda"):
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    model_cfg: ModelConfig,
    data_cfg: DataConfig,
    device: torch.device,
    precision: str = "fp32",
    max_batches: int | None = None,
    input_size: int | None = None,
) -> dict[str, float]:
    """Mean per-image metrics over ``loader``.

    * ground truth is compared at its **native resolution** (the prediction is resized to it);
    * pixels outside ``[data.min_depth, data.max_depth]`` and outside the optional evaluation
      crop (``data.eval_crop``) are ignored;
    * ``mode="relative"`` models are aligned to the ground truth per image (least squares in
      disparity space) before computing depth metrics - the zero-shot protocol of MiDaS /
      Depth Anything.  ``mode="metric"`` models are evaluated as they are.
    """
    was_training = model.training
    model.eval()
    meter = MetricMeter(device)
    inner: Any = model.module if hasattr(model, "module") else model
    try:
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            image = batch["image"].to(device, non_blocking=True)
            gt = batch["depth"].to(device, non_blocking=True)
            with autocast_context(device, precision):
                if input_size is not None and hasattr(inner, "predict"):
                    pred = inner.predict(image, input_size=input_size)
                else:
                    pred = model(image)
            pred = pred.float()
            if pred.shape[-2:] != gt.shape[-2:]:
                pred = F.interpolate(pred, size=gt.shape[-2:], mode="bilinear", align_corners=False)

            mask = valid_depth_mask(gt, data_cfg.min_depth, data_cfg.max_depth)
            crop = eval_crop_mask(gt.shape[-2], gt.shape[-1], data_cfg.eval_crop, device=device)
            mask = mask & crop[None, None]

            if model_cfg.mode == "relative":
                pred = relative_to_depth(pred, gt, mask, data_cfg.min_depth, data_cfg.max_depth)
            else:
                pred = pred.clamp(data_cfg.min_depth, data_cfg.max_depth)
            meter.update(depth_metrics(pred, gt, mask))
    finally:
        model.train(was_training)
    meter.all_reduce()
    return meter.compute()
