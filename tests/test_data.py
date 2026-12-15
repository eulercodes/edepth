import random

import cv2
import numpy as np
import pytest
import torch

from edepth import DataConfig
from edepth.data import (
    EvalTransform,
    TrainTransform,
    build_dataset,
    denormalize_image,
    normalize_image,
    read_depth,
)

from .conftest import write_folder_dataset


def test_sample_has_the_keys_the_trainer_reads(exp_cfg):
    """v1: dataset returned rgb/valid_mask, trainer read image/mask -> KeyError on step 1."""
    ds = build_dataset(exp_cfg.data, "train")
    s = ds[0]
    assert {"image", "depth", "mask", "name"} <= set(s)
    assert s["image"].shape == (3, 64, 80) and s["image"].dtype == torch.float32
    assert s["depth"].shape == (1, 64, 80) and s["mask"].dtype == torch.bool


def test_mask_excludes_holes_and_out_of_range_depth(exp_cfg):
    exp_cfg.data.hflip = False
    exp_cfg.data.train_size = (64, 80)
    ds = build_dataset(exp_cfg.data, "val")
    s = ds[0]
    assert not s["mask"][0, 10:16, 20:30].any()  # the sensor hole written by the fixture
    assert s["mask"].float().mean() > 0.95
    assert (s["depth"][~s["mask"]] == 0).all()
    assert s["depth"][s["mask"]].min() > exp_cfg.data.min_depth


def test_read_depth_scales_and_invalidates(tmp_path):
    raw = np.array([[0, 1000, 2500], [65535, 500, 0]], dtype=np.uint16)
    cv2.imwrite(str(tmp_path / "d.png"), raw)
    d = read_depth(tmp_path / "d.png", 1000.0)
    assert d.dtype == np.float32 and d[0, 1] == 1.0 and d[0, 2] == 2.5 and d[0, 0] == 0.0
    np.save(tmp_path / "d.npy", np.array([[np.nan, 2.0], [-1.0, np.inf]], dtype=np.float32))
    assert read_depth(tmp_path / "d.npy", 1.0).tolist() == [[0.0, 2.0], [0.0, 0.0]]
    with pytest.raises(FileNotFoundError):
        read_depth(tmp_path / "missing.png", 1.0)


def test_train_transform_never_blends_depth_and_keeps_pairs_aligned():
    """Nearest-neighbour depth: every output value must already exist in the input."""
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)
    values = np.array([0.0, 1.5, 3.0, 4.5], dtype=np.float32)
    depth = values[rng.integers(0, 4, (60, 80))]
    t = TrainTransform((32, 48), random_scale=(1.0, 1.6), hflip=True, color_jitter=False)
    for seed in range(10):
        random.seed(seed)
        img_t, depth_t = t(image, depth)
        assert img_t.shape == (3, 32, 48) and depth_t.shape == (1, 32, 48)
        assert set(np.unique(depth_t.numpy())) <= set(values.tolist())


def test_hflip_flips_image_and_depth_together():
    image = np.tile(np.arange(40, dtype=np.uint8)[None, :, None], (32, 1, 3)) * 5
    depth = np.tile(np.arange(40, dtype=np.float32)[None, :], (32, 1)) + 1
    t = TrainTransform((32, 40), hflip=True, color_jitter=False)
    seen = set()
    for seed in range(20):
        random.seed(seed)
        img_t, d_t = t(image, depth)
        flipped = bool(d_t[0, 0, 0] > d_t[0, 0, -1])
        seen.add(flipped)
        # column order in the image must agree with the depth's
        order_img = img_t[0, 0].argsort().tolist()
        order_depth = d_t[0, 0].argsort().tolist()
        assert order_img == order_depth
    assert seen == {True, False}


def test_workers_get_different_augmentations(exp_cfg):
    """Per-instance RNGs would repeat the same augmentation in every DataLoader worker."""
    exp_cfg.data.num_workers = 2
    exp_cfg.data.batch_size = 2
    ds = build_dataset(exp_cfg.data, "train")
    loader = torch.utils.data.DataLoader(ds, batch_size=2, num_workers=2, shuffle=False)
    a = next(iter(loader))["image"]
    assert not torch.equal(a[0], a[1])


def test_eval_transform_is_identity_geometry():
    image = np.zeros((48, 64, 3), np.uint8)
    img_t, depth_t = EvalTransform()(image, np.ones((48, 64), np.float32))
    assert img_t.shape == (3, 48, 64) and depth_t.shape == (1, 48, 64)


def test_normalize_roundtrip():
    img = np.random.default_rng(0).integers(0, 255, (16, 16, 3), dtype=np.uint8)
    back = denormalize_image(normalize_image(img))
    assert np.abs(back.astype(int) - img.astype(int)).max() <= 1


def test_filelist_dataset(tmp_path):
    write_folder_dataset(tmp_path, "scene", 3)
    lines = [f"scene/rgb/{i:03d}.png scene/depth/{i:03d}.png 518.8" for i in range(3)]
    lines += ["# a comment", "scene/rgb/000.png None", ""]
    (tmp_path / "train.txt").write_text("\n".join(lines))
    cfg = DataConfig(
        name="filelist",
        root=str(tmp_path),
        train_list=str(tmp_path / "train.txt"),
        depth_scale=1000.0,
        min_depth=0.1,
        max_depth=10.0,
        train_size=(64, 80),
    )
    assert len(build_dataset(cfg, "train")) == 3  # comment and the `None` depth line are skipped


def test_empty_dataset_fails_loudly(tmp_path):
    (tmp_path / "train" / "rgb").mkdir(parents=True)
    (tmp_path / "train" / "depth").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="empty"):
        build_dataset(DataConfig(root=str(tmp_path)), "train")
    with pytest.raises(FileNotFoundError):
        build_dataset(DataConfig(root=str(tmp_path / "nope")), "train")
