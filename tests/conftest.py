"""Shared fixtures.  Everything runs on CPU, offline, with randomly initialised tiny models."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from edepth import DataConfig, ExperimentConfig, LossConfig, ModelConfig, OptimConfig, TrainConfig

TINY = dict(
    encoder="vit_tiny_patch16_224",
    pretrained=False,
    features=32,
    out_channels=(16, 32, 48, 64),
)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)


@pytest.fixture
def tiny_cfg() -> ModelConfig:
    return ModelConfig(**TINY)


def make_scene(h: int, w: int, rng: np.random.Generator):
    """A learnable synthetic scene: depth grows towards the top of the frame and brightness
    encodes depth (plus noise), so a network can recover depth from the image."""
    yy = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None] * np.ones((1, w), np.float32)
    depth = 1.0 + 4.0 * yy + 0.5 * rng.random((1, 1), dtype=np.float32)  # 1 .. ~5.5 m
    bright = (depth - depth.min()) / (depth.max() - depth.min())
    rgb = np.stack([bright, 1.0 - bright, 0.5 * np.ones_like(bright)], -1)
    rgb = np.clip(rgb + 0.03 * rng.standard_normal(rgb.shape), 0, 1)
    return (rgb * 255).astype(np.uint8), depth.astype(np.float32)


def write_folder_dataset(root: Path, split: str, n: int, h: int = 64, w: int = 80, holes: bool = True):
    rng = np.random.default_rng(1)
    (root / split / "rgb").mkdir(parents=True, exist_ok=True)
    (root / split / "depth").mkdir(parents=True, exist_ok=True)
    for i in range(n):
        rgb, depth = make_scene(h, w, rng)
        if holes:  # sensor holes: depth 0 = invalid
            depth[10:16, 20:30] = 0.0
        cv2.imwrite(str(root / split / "rgb" / f"{i:03d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(root / split / "depth" / f"{i:03d}.png"), (depth * 1000).astype(np.uint16))


@pytest.fixture
def folder_data(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    write_folder_dataset(root, "train", 8)
    write_folder_dataset(root, "val", 4)
    return root


@pytest.fixture
def exp_cfg(folder_data: Path, tmp_path: Path) -> ExperimentConfig:
    return ExperimentConfig(
        model=ModelConfig(**TINY),
        data=DataConfig(
            root=str(folder_data),
            depth_scale=1000.0,
            min_depth=0.1,
            max_depth=10.0,
            train_size=(64, 80),
            batch_size=4,
            val_batch_size=2,
            num_workers=0,
            color_jitter=False,
        ),
        loss=LossConfig(terms={"ssi": 1.0, "gm": 0.5}),
        optim=OptimConfig(lr=2e-3, encoder_lr_mult=1.0, warmup_steps=2),
        train=TrainConfig(
            epochs=2, precision="fp32", out_dir=str(tmp_path / "run"), log_every=0, keep_last=2
        ),
    )
