"""Depth visualisation helpers (OpenCV colormaps only - no matplotlib needed at runtime)."""

from __future__ import annotations

import cv2
import numpy as np

_CMAPS = {
    "turbo": cv2.COLORMAP_TURBO,
    "inferno": cv2.COLORMAP_INFERNO,
    "magma": cv2.COLORMAP_MAGMA,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "spectral": cv2.COLORMAP_JET,
}


def colorize(
    values: np.ndarray,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "turbo",
    invalid: np.ndarray | None = None,
) -> np.ndarray:
    """``(H, W)`` float map -> ``(H, W, 3)`` uint8 **RGB**.

    Without ``vmin`` / ``vmax`` the 2nd and 98th percentile are used, so a few outlier pixels
    (sky, sensor holes) do not wash out the whole image - v1 normalised by raw min/max.
    """
    if cmap not in _CMAPS:
        raise ValueError(f"unknown colormap {cmap!r}; choose from {sorted(_CMAPS)}")
    v = np.asarray(values, dtype=np.float32)
    ok = np.isfinite(v) if invalid is None else (np.isfinite(v) & ~invalid)
    if not ok.any():
        return np.zeros((*v.shape, 3), dtype=np.uint8)
    lo = float(np.percentile(v[ok], 2)) if vmin is None else vmin
    hi = float(np.percentile(v[ok], 98)) if vmax is None else vmax
    norm = np.clip((v - lo) / max(hi - lo, 1e-8), 0.0, 1.0)
    rgb = cv2.cvtColor(cv2.applyColorMap((norm * 255).astype(np.uint8), _CMAPS[cmap]), cv2.COLOR_BGR2RGB)
    rgb[~ok] = 0
    return rgb


def side_by_side(image_rgb: np.ndarray, depth_rgb: np.ndarray, gap: int = 0) -> np.ndarray:
    """Concatenate an RGB image and its colourised depth horizontally."""
    h = image_rgb.shape[0]
    if depth_rgb.shape[0] != h:
        w = round(depth_rgb.shape[1] * h / depth_rgb.shape[0])
        depth_rgb = cv2.resize(depth_rgb, (w, h), interpolation=cv2.INTER_NEAREST)
    parts = [image_rgb] + ([np.zeros((h, gap, 3), np.uint8)] if gap else []) + [depth_rgb]
    return np.concatenate(parts, axis=1)


def grid_size(n: int) -> tuple[int, int]:
    cols = int(np.ceil(np.sqrt(n)))
    return int(np.ceil(n / cols)), cols
