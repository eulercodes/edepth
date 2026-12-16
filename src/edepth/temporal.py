"""Temporal smoothing for video predictions.

A single-image depth model re-estimates the scale of every frame, so relative-mode video flickers.
:class:`TemporalSmoother` aligns each frame to the previous *smoothed* output with a least-squares
scale and shift (relative mode only) and blends the two.  It adds no model and no training, and
resets itself at scene cuts.  It is a post-process, not a temporal model: fast motion and
disocclusions are not handled.
"""

from __future__ import annotations

import cv2
import numpy as np


class TemporalSmoother:
    """``smooth`` in ``[0, 1)``: weight of the previous output (0 disables smoothing)."""

    def __init__(self, mode: str, smooth: float = 0.8, cut_threshold: float = 0.25, align_size: int = 64):
        if mode not in ("relative", "metric"):
            raise ValueError(f"mode must be 'relative' or 'metric', got {mode!r}")
        if not 0.0 <= smooth < 1.0:
            raise ValueError(f"smooth must be in [0, 1), got {smooth}")
        self.mode, self.smooth = mode, smooth
        self.cut_threshold, self.align_size = cut_threshold, align_size
        self.reset()

    def reset(self) -> None:
        self._prev: np.ndarray | None = None
        self._prev_thumb: np.ndarray | None = None

    @staticmethod
    def _thumb(frame: np.ndarray) -> np.ndarray:
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        return cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    def update(self, depth: np.ndarray, frame: np.ndarray | None = None) -> np.ndarray:
        """Smooth one frame's ``(H, W)`` prediction. ``frame`` (RGB uint8) enables scene-cut detection."""
        depth = depth.astype(np.float32, copy=False)
        thumb = self._thumb(frame) if frame is not None else None
        if self.smooth == 0.0:
            return depth
        cut = (
            thumb is not None
            and self._prev_thumb is not None
            and float(np.abs(thumb - self._prev_thumb).mean()) > self.cut_threshold
        )
        if cut or self._prev is None or self._prev.shape != depth.shape:
            return self._start(depth, thumb)

        aligned = depth
        if self.mode == "relative":
            s, t = self._fit(depth, self._prev)
            if s <= 0:  # frame is unrelated to the previous one: treat as a cut
                return self._start(depth, thumb)
            aligned = np.maximum(s * depth + t, 0.0)
        out = self.smooth * self._prev + (1.0 - self.smooth) * aligned
        self._prev, self._prev_thumb = out, thumb
        return out

    def _start(self, depth: np.ndarray, thumb: np.ndarray | None) -> np.ndarray:
        self._prev, self._prev_thumb = depth, thumb
        return depth

    def _fit(self, cur: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
        """Least-squares ``s, t`` with ``s * cur + t ~ ref`` on a small grid."""
        size = (self.align_size, self.align_size)
        c = cv2.resize(cur, size, interpolation=cv2.INTER_AREA).ravel().astype(np.float64)
        r = cv2.resize(ref, size, interpolation=cv2.INTER_AREA).ravel().astype(np.float64)
        var = c.var()
        if var < 1e-12:
            return 1.0, float(r.mean() - c.mean())
        s = float(((c - c.mean()) * (r - r.mean())).mean() / var)
        return s, float(r.mean() - s * c.mean())
