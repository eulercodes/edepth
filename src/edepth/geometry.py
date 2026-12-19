"""Depth maps -> 3D: point clouds (PLY) and surface normals.

Conventions: pinhole camera, ``x`` right, ``y`` down, ``z`` forward (the OpenCV convention);
``depth`` is the z coordinate in metres.  Only *metric* depth gives a metric point cloud: relative
(disparity) predictions are defined up to an unknown scale and shift per image, so
:func:`relative_to_pseudo_depth` produces a **distorted, unitless** depth that is good enough to look
at but not to measure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics in pixels."""

    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_hfov(cls, width: int, height: int, hfov_deg: float) -> Intrinsics:
        """Square pixels, principal point at the image centre, horizontal field of view in degrees."""
        if not 0.0 < hfov_deg < 180.0:
            raise ValueError(f"hfov must be in (0, 180) degrees, got {hfov_deg}")
        f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        return cls(f, f, (width - 1) / 2.0, (height - 1) / 2.0)

    @classmethod
    def from_focal(cls, width: int, height: int, fx: float, fy: float | None = None) -> Intrinsics:
        return cls(fx, fx if fy is None else fy, (width - 1) / 2.0, (height - 1) / 2.0)


def relative_to_pseudo_depth(disparity: np.ndarray) -> np.ndarray:
    """Unitless depth in ``[1, 10]`` from a relative disparity map (visualisation only, shape is distorted)."""
    d = disparity.astype(np.float32)
    lo, hi = float(d.min()), float(d.max())
    norm = (d - lo) / (hi - lo) if hi > lo else np.full_like(d, 0.5)
    return 1.0 / (0.1 + 0.9 * norm)


def _check_depth(depth: np.ndarray) -> np.ndarray:
    if depth.ndim != 2:
        raise ValueError(f"depth must be (H, W), got shape {depth.shape}")
    return depth.astype(np.float32, copy=False)


def point_map(depth: np.ndarray, k: Intrinsics) -> np.ndarray:
    """Back-project every pixel: ``(H, W, 3)`` camera-space points ``(x, y, z)``."""
    depth = _check_depth(depth)
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    x = (u - k.cx) * depth / k.fx
    y = (v - k.cy) * depth / k.fy
    return np.stack([x, y, depth], axis=-1)


def depth_to_points(
    depth: np.ndarray,
    k: Intrinsics,
    colors: np.ndarray | None = None,
    stride: int = 1,
    max_depth: float | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Valid pixels as an ``(N, 3)`` float32 cloud (and ``(N, 3)`` uint8 colours if ``colors`` is given).

    Pixels with non-finite or non-positive depth, or depth beyond ``max_depth``, are dropped.
    ``stride`` keeps every ``stride``-th row and column.
    """
    depth = _check_depth(depth)
    if stride < 1:
        raise ValueError("stride must be >= 1")
    if colors is not None and colors.shape[:2] != depth.shape:
        raise ValueError(f"colors {colors.shape[:2]} must match depth {depth.shape}")
    pts = point_map(depth, k)[::stride, ::stride]
    d = depth[::stride, ::stride]
    valid = np.isfinite(d) & (d > 0)
    if max_depth is not None:
        valid &= d <= max_depth
    cols = colors[::stride, ::stride][valid] if colors is not None else None
    return pts[valid].astype(np.float32), cols


def depth_to_normals(
    depth: np.ndarray, k: Intrinsics, max_rel_jump: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """Surface normals from a depth map.

    Returns ``(normals, valid)``: ``(H, W, 3)`` unit vectors facing the camera (so a fronto-parallel
    wall has normal ``(0, 0, -1)``) and an ``(H, W)`` bool mask.  A pixel is invalid if its depth or
    a neighbour's is not finite/positive, or if depth jumps by more than ``max_rel_jump`` (relative)
    across it - an occlusion edge, where a normal would be meaningless.  Invalid pixels hold zeros.
    """
    depth = _check_depth(depth)
    good = np.isfinite(depth) & (depth > 0)
    safe = np.where(good, depth, 0.0).astype(np.float32)
    pts = point_map(safe, k)

    def central(a: np.ndarray, axis: int) -> np.ndarray:
        out = np.zeros_like(a)
        sl = [slice(None)] * a.ndim
        lo, hi, mid = list(sl), list(sl), list(sl)
        lo[axis], hi[axis], mid[axis] = slice(0, -2), slice(2, None), slice(1, -1)
        out[tuple(mid)] = a[tuple(hi)] - a[tuple(lo)]
        return out

    dx, dy = central(pts, 1), central(pts, 0)
    n = np.cross(dy, dx)  # faces the camera for a camera looking down +z
    norm = np.linalg.norm(n, axis=-1, keepdims=True)

    jump_x = np.abs(central(safe, 1)) > max_rel_jump * safe
    jump_y = np.abs(central(safe, 0)) > max_rel_jump * safe

    ok = good.copy()
    for axis in (0, 1):  # all four neighbours must be valid, and the 1-pixel border is dropped
        ok[...] &= np.roll(good, 1, axis) & np.roll(good, -1, axis)
    ok[0, :] = ok[-1, :] = False
    ok[:, 0] = ok[:, -1] = False
    ok &= ~(jump_x | jump_y) & (norm[..., 0] > 1e-12)

    n = np.where(ok[..., None], n / np.maximum(norm, 1e-12), 0.0).astype(np.float32)
    # make sure every normal faces the camera (towards the origin)
    facing_away = (n * pts).sum(-1) > 0
    n[facing_away] *= -1
    return n, ok


def normals_to_rgb(normals: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """The usual normal-map picture: ``(n + 1) / 2`` as uint8 RGB; invalid pixels are black."""
    rgb = ((normals * 0.5 + 0.5) * 255.0).clip(0, 255).astype(np.uint8)
    if valid is not None:
        rgb[~valid] = 0
    return rgb


def write_ply(path: str | Path, points: np.ndarray, colors: np.ndarray | None = None) -> Path:
    """Binary little-endian PLY (opens in MeshLab, CloudCompare, Blender, Open3D). No extra dependency."""
    points = np.ascontiguousarray(points, dtype="<f4")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must be (N, 3), got {points.shape}")
    dtype = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(points)}"]
    header += ["property float x", "property float y", "property float z"]
    if colors is not None:
        if colors.shape != points.shape:
            raise ValueError("colors must have the same shape as points")
        dtype += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
        header += ["property uchar red", "property uchar green", "property uchar blue"]
    header.append("end_header")
    rec = np.empty(len(points), dtype=dtype)
    rec["x"], rec["y"], rec["z"] = points[:, 0], points[:, 1], points[:, 2]
    if colors is not None:
        rec["red"], rec["green"], rec["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(rec.tobytes())
    return path
