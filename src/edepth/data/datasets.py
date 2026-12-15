"""One dataset class, two ways to list files.

v1 shipped four dataset classes (NYU, KITTI, UnrealStereo4K, ENRICH), 1 000 lines of near-copy
code, with a ``__getitem__`` whose keys did not match what the trainer read.  Every depth
dataset is the same thing - pairs of (RGB file, depth file) plus a depth scale - so one class
covers them:

* ``folder``   ``<root>/<split>/rgb/<stem>.{jpg,png}`` + ``<root>/<split>/depth/<stem>.png``
* ``filelist`` text file, one ``rgb_path depth_path`` pair per line, relative to ``root``
               (the format used by BTS / AdaBins / Depth-Anything split files)

Samples are dicts: ``image (3,H,W) float``, ``depth (1,H,W) float [m, 0 = invalid]``,
``mask (1,H,W) bool`` and ``name``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import DataConfig
from .transforms import EvalTransform, TrainTransform

PathLike = str | Path
Transform = Callable[[np.ndarray, np.ndarray], tuple[torch.Tensor, torch.Tensor]]
_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def read_rgb(path: PathLike) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_depth(path: PathLike, scale: float) -> np.ndarray:
    """Depth in metres as float32; non-finite and non-positive values become 0 (= invalid).

    ``.npy`` files are taken to be already in metres when ``scale == 1``; 16-bit PNG/TIFF store
    ``metres * scale`` (NYU: 1000, KITTI: 256).
    """
    path = Path(path)
    if path.suffix.lower() == ".npy":
        depth = np.load(path, allow_pickle=False).astype(np.float32)
    else:
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"cannot read depth map: {path}")
        depth = (raw[..., 0] if raw.ndim == 3 else raw).astype(np.float32)
    depth = depth / float(scale)
    depth[~np.isfinite(depth) | (depth <= 0)] = 0.0
    return depth


def _pair_folder(root: Path, split: str) -> list[tuple[Path, Path]]:
    rgb_dir, depth_dir = root / split / "rgb", root / split / "depth"
    for d in (rgb_dir, depth_dir):
        if not d.is_dir():
            raise FileNotFoundError(f"expected directory {d}")
    pairs, missing = [], 0
    for rgb in sorted(p for p in rgb_dir.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES):
        depth = depth_dir / f"{rgb.stem}.png"
        if not depth.exists():
            depth = depth_dir / f"{rgb.stem}.npy"
        if depth.exists():
            pairs.append((rgb, depth))
        else:
            missing += 1
    if missing:
        print(f"[edepth] warning: {missing} RGB files in {rgb_dir} have no depth map")
    return pairs


def _pair_filelist(root: Path, list_path: Path) -> list[tuple[Path, Path]]:
    pairs = []
    for line in list_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 2 or line.lstrip().startswith("#") or parts[1].lower() == "none":
            continue
        pairs.append((root / parts[0].lstrip("/"), root / parts[1].lstrip("/")))
    return pairs


class DepthDataset(Dataset):
    def __init__(
        self,
        pairs: Sequence[tuple[Path, Path]],
        transform: Transform,
        depth_scale: float = 1000.0,
        min_depth: float = 1e-3,
        max_depth: float = 10.0,
    ) -> None:
        if not pairs:
            raise RuntimeError("dataset is empty - check data.root / split / list paths")
        self.pairs = list(pairs)
        self.transform = transform
        self.depth_scale, self.min_depth, self.max_depth = depth_scale, min_depth, max_depth

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, object]:
        rgb_path, depth_path = self.pairs[idx]
        image = read_rgb(rgb_path)
        depth = read_depth(depth_path, self.depth_scale)
        if depth.shape != image.shape[:2]:  # nearest keeps invalid pixels invalid
            depth = cv2.resize(depth, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        img_t, depth_t = self.transform(image, depth)
        mask = (depth_t > self.min_depth) & (depth_t < self.max_depth) & torch.isfinite(depth_t)
        return {"image": img_t, "depth": depth_t * mask, "mask": mask, "name": rgb_path.stem}


def build_dataset(cfg: DataConfig, split: str, train: bool | None = None) -> DepthDataset:
    """``split`` is 'train' or 'val' (mapped to ``cfg.train_split`` / ``cfg.val_split``)."""
    if split not in ("train", "val"):
        raise ValueError("split must be 'train' or 'val'")
    train = (split == "train") if train is None else train
    root = Path(cfg.root)
    if cfg.name == "folder":
        pairs = _pair_folder(root, cfg.train_split if split == "train" else cfg.val_split)
    else:
        list_path = cfg.train_list if split == "train" else cfg.val_list
        if not list_path:
            raise ValueError(f"data.{split}_list is not set")
        pairs = _pair_filelist(root, Path(list_path))
    transform: Transform = (
        TrainTransform(cfg.train_size, cfg.random_scale, cfg.hflip, cfg.color_jitter)
        if train
        else EvalTransform()
    )
    return DepthDataset(pairs, transform, cfg.depth_scale, cfg.min_depth, cfg.max_depth)
