# Datasets

edepth has one dataset class that reads pairs of (RGB file, depth file). Two ways to list the pairs:

## 1. `folder` layout

```
data/nyu/
  train/rgb/0001.png|jpg   train/depth/0001.png|npy
  val/rgb/...              val/depth/...
```
`data.name: folder`, `data.root: data/nyu`. Files are matched by stem. RGB files without depth are skipped with a
warning.

## 2. `filelist`

A text file, one pair per line, paths relative to `data.root` (extra columns such as a focal length are ignored; lines
starting with `#` and lines whose depth is `None` are skipped):

```
2011_09_26/img/0000000005.png  2011_09_26/gt/0000000005.png  721.5
```
`data.name: filelist`, `data.train_list`, `data.val_list`. This is the format of the BTS / AdaBins / Depth Anything
split files, so published splits (Eigen KITTI, NYU 654 test images) work directly.

## Depth encoding

`depth_metres = stored_value / data.depth_scale`; zero, negative and non-finite values are *invalid*.

| Source | stored as | `depth_scale` | `min_depth` / `max_depth` | `eval_crop` |
|---|---|---|---|---|
| NYUv2 | 16-bit PNG, millimetres | 1000 | 0.001 / 10 | `eigen` |
| KITTI | 16-bit PNG, metres x 256 | 256 | 0.001 / 80 | `garg` |
| `.npy` | float metres | 1 | your range | as needed |

16-bit PNG/TIFF and `.npy` are supported. For `.exr` or other formats, convert to `.npy` first (OpenEXR support in
OpenCV needs a build flag and was a recurring source of trouble in 1.x).

## Sample contract

`image (3,H,W)` float, ImageNet-normalised; `depth (1,H,W)` metres, 0 where invalid; `mask (1,H,W)` bool (valid and
inside `[min_depth, max_depth]`); `name`. Depth is only ever resized with nearest neighbour.

## Adding a dataset

Write a file list (a few lines of Python) and a config; no code change is needed. If your data needs a custom reader,
subclass `DepthDataset` or build the `pairs` list yourself and pass a transform from `edepth.data`.

## Migrating from the 1.x loaders

UnrealStereo4K and ENRICH were removed: export their RGB/depth pairs to the folder layout (depth as 16-bit PNG or
`.npy`) and use the `folder` or `filelist` reader.
