"""Joint image/depth transforms (numpy + OpenCV, no albumentations).

Rules that matter for depth:

* Depth is resized with **nearest neighbour** only.  Bilinear would blend valid depth with the
  zero "no measurement" value and invent wrong depths along holes and edges.
* Only transforms that keep the scene physically plausible are used: horizontal flip, crop,
  photometric jitter.  No rotations / vertical flips - cameras have a gravity prior.
* Randomness comes from the global ``random`` module, which PyTorch re-seeds in every
  DataLoader worker (a per-instance ``numpy`` generator would be identical in all workers).
"""

from __future__ import annotations

import random

import cv2
import numpy as np
import torch

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def normalize_image(image_u8: np.ndarray) -> torch.Tensor:
    """``(H, W, 3)`` uint8 RGB -> ``(3, H, W)`` float32, ImageNet-normalised."""
    img = (image_u8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))


def denormalize_image(x: torch.Tensor) -> np.ndarray:
    """Inverse of :func:`normalize_image` for a ``(3, H, W)`` tensor -> ``(H, W, 3)`` uint8."""
    img = x.detach().cpu().float().numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
    return (np.clip(img, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def _jitter(img: np.ndarray) -> np.ndarray:
    """Brightness, contrast, saturation and gamma jitter on a float image in [0, 1]."""
    img = img * random.uniform(0.8, 1.2)
    mean = img.mean()
    img = (img - mean) * random.uniform(0.8, 1.2) + mean
    gray = img @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    img = gray[..., None] + (img - gray[..., None]) * random.uniform(0.8, 1.2)
    img = np.clip(img, 0.0, 1.0) ** random.uniform(0.9, 1.1)
    return img.astype(np.float32)


class TrainTransform:
    """Random rescale -> random crop to ``size`` -> h-flip -> colour jitter -> normalise."""

    def __init__(
        self,
        size: tuple[int, int],
        random_scale: tuple[float, float] = (1.0, 1.0),
        hflip: bool = True,
        color_jitter: bool = True,
    ) -> None:
        self.size, self.random_scale = size, random_scale
        self.hflip, self.color_jitter = hflip, color_jitter

    def __call__(self, image: np.ndarray, depth: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        th, tw = self.size
        h, w = depth.shape
        # smallest scale that still covers the crop, times a random zoom
        s = max(th / h, tw / w) * random.uniform(*self.random_scale)
        nh, nw = max(th, round(h * s)), max(tw, round(w * s))
        if (nh, nw) != (h, w):
            interp = cv2.INTER_LINEAR if nh * nw >= h * w else cv2.INTER_AREA
            image = cv2.resize(image, (nw, nh), interpolation=interp)
            depth = cv2.resize(depth, (nw, nh), interpolation=cv2.INTER_NEAREST)
        y, x = random.randint(0, nh - th), random.randint(0, nw - tw)
        image, depth = image[y : y + th, x : x + tw], depth[y : y + th, x : x + tw]
        if self.hflip and random.random() < 0.5:
            image, depth = image[:, ::-1], depth[:, ::-1]
        img = image.astype(np.float32) / 255.0
        if self.color_jitter:
            img = _jitter(img)
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        return (
            torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))),
            torch.from_numpy(np.ascontiguousarray(depth))[None],
        )


class EvalTransform:
    """Normalise only.  Evaluation runs at native resolution (the model snaps to the patch grid)."""

    def __call__(self, image: np.ndarray, depth: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return normalize_image(image), torch.from_numpy(np.ascontiguousarray(depth))[None]
