<p align="center">
  <img src="https://raw.githubusercontent.com/eulercodes/edepth/main/docs/assets/banner.png" alt="edepth - monocular depth estimation" width="100%">
</p>

<p align="center">
  <a href="https://github.com/eulercodes/edepth/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/eulercodes/edepth/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="PyTorch 2.1+" src="https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c">
  <a href="https://github.com/eulercodes/edepth/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

**edepth** estimates depth from a single RGB image. A [DINOv2](https://arxiv.org/abs/2304.07193) vision transformer
provides the features and a [Dense Prediction Transformer (DPT)](https://arxiv.org/abs/2103.13413) decoder turns them
into a full-resolution depth map. One codebase trains two kinds of model:

| `mode` | predicts | trained with | evaluated with |
|---|---|---|---|
| `relative` | affine-invariant **disparity** (scale and shift unknown) | scale-shift-invariant loss + gradient matching (MiDaS / Depth Anything recipe) | per-image least-squares alignment, then standard depth metrics |
| `metric` | **depth in metres**, bounded to `[min_depth, max_depth]` | SiLog (Eigen et al.) | as is |

> **Status: edepth 2 is a ground-up rewrite** of the original 1.x prototype (see [docs/REVIEW.md](https://github.com/eulercodes/edepth/blob/main/docs/REVIEW.md) for
> why). The pipeline is covered by 100+ automated tests on CPU with synthetic data, but **no pretrained edepth weights and
> no accuracy numbers are published yet** - the tables you would expect here are intentionally absent rather than
> invented. Only size and speed are measured (see below). See [Roadmap](#roadmap).

## Install

```bash
git clone https://github.com/eulercodes/edepth.git && cd edepth
pip install -e .            # core
pip install -e ".[onnx]"    # + ONNX export / verification
pip install -e ".[dev]"     # + pytest, ruff, mypy
```

Python 3.10+ and PyTorch 2.1+. Install the PyTorch build that matches your CUDA from
[pytorch.org](https://pytorch.org/get-started/locally/) first if you need a GPU.
The DINOv2 weights are downloaded by `timm` from the Hugging Face Hub on first use.

## Quick start

```bash
# 1. sanity-check the whole pipeline in seconds, on CPU, with a tiny random model
edepth train -c configs/debug_cpu.yaml data.root=path/to/small/folder/dataset

# 2. fine-tune DINOv2-S on NYUv2-style data (relative depth)
edepth train -c configs/nyu_relative.yaml data.root=/data/nyu

# 3. predict
edepth predict --checkpoint runs/nyu_relative/best.pt -i photo.jpg -o outputs --comparison

# 4. evaluate, export, benchmark
edepth eval   -c configs/nyu_relative.yaml --checkpoint runs/nyu_relative/best.pt
edepth export --checkpoint runs/nyu_relative/best.pt -o edepth.onnx --size 518 686
edepth benchmark --preset s --size 518 518 --device cuda
```

Any config value can be overridden on the command line: `edepth train -c cfg.yaml train.epochs=5 optim.lr=1e-4`.
Multi-GPU: `torchrun --nproc_per_node=4 -m edepth.cli train -c configs/nyu_metric.yaml`.

### Python

```python
from edepth import edepth
from edepth.predict import Predictor

# build a model (downloads DINOv2 weights on first use)
model = edepth.from_preset("s", mode="metric", min_depth=0.1, max_depth=10.0)

# inference from a trained checkpoint; any input resolution
predictor = Predictor("runs/nyu_metric/best.pt", device="auto", input_size=518)
depth = predictor.predict("photo.jpg")  # float32 (H, W): metres (metric) or disparity (relative)
```

## What is in the box

```
src/edepth/
  models/      ViT/DINOv2 encoder (timm), DPT decoder (Reassemble + fusion + head), edepth
  losses.py    SiLog, scale-shift-invariant, gradient matching, BerHu  (correctly masked)
  metrics.py   AbsRel, RMSE, delta<1.25^k, SiLog (KITTI definition), eval crops, relative alignment
  data/        one dataset class: folders or file lists; depth-safe augmentation
  train.py     AdamW + layer-wise LR, warm-up + cosine, AMP, grad accumulation, DDP, atomic checkpoints, resume
  evaluate.py  evaluation at native resolution
  predict.py   images / folders / video, flip-TTA, 16-bit PNG + colour output
  export.py    ONNX export with an ONNX Runtime parity check
configs/       NYUv2 relative + metric, KITTI metric, CPU debug
docs/          architecture, literature, training, datasets, benchmarks, edge deployment, model hub, 3D output, migration, review of 1.x
```

![architecture](https://raw.githubusercontent.com/eulercodes/edepth/main/docs/assets/architecture.svg)

Highlights, and the reasoning behind each choice, are in [docs/ARCHITECTURE.md](https://github.com/eulercodes/edepth/blob/main/docs/ARCHITECTURE.md) and
[docs/LITERATURE.md](https://github.com/eulercodes/edepth/blob/main/docs/LITERATURE.md):

- Works at **any input resolution** (multiples of 14 are snapped internally; the output always matches the input size).
- A real **DPT decoder** with a four-level feature pyramid, not four copies of the same 1/14-resolution map.
- **Relative and metric** heads with the matching losses and evaluation protocol.
- Checkpoints load with `torch.load(weights_only=True)` and rebuild the architecture from their own metadata.

## 3D output

`edepth pointcloud` writes a coloured `.ply` and `edepth normals` a surface-normal map from a metric model (or any
metric depth `.npy`); the camera is given with `--hfov` or `--fx`. Details and limits:
[docs/GEOMETRY.md](https://github.com/eulercodes/edepth/blob/main/docs/GEOMETRY.md).

## Speed and size

Cost per model (random weights, 2-thread CPU container, fp32, batch 1; full table in
[docs/BENCHMARKS.md](https://github.com/eulercodes/edepth/blob/main/docs/BENCHMARKS.md)). These are **not** accuracy numbers:

| model | params | 224 px | 308 px | 518 px |
|---|---:|---:|---:|---:|
| edepth-s | 25.9 M | 17 GFLOPs, 84 ms | 34 GFLOPs, 148 ms | 119 GFLOPs, 473 ms |
| edepth-b | 101.9 M | 63 GFLOPs, 257 ms | 123 GFLOPs, 474 ms | 394 GFLOPs, 1461 ms |
| edepth-l | 342.5 M | 221 GFLOPs, 832 ms | 427 GFLOPs, 1504 ms | 1327 GFLOPs, 4800 ms |

Reproduce with `edepth benchmark --grid`. Smaller files for edge devices: `edepth export --precision
fp16 | int8-dynamic | int8-static` (sizes, caveats and what is unmeasured: [docs/EDGE.md](https://github.com/eulercodes/edepth/blob/main/docs/EDGE.md)).

## Data

Point `data.root` at either layout (details in [docs/DATASETS.md](https://github.com/eulercodes/edepth/blob/main/docs/DATASETS.md)):

```
<root>/train/rgb/0001.png   <root>/train/depth/0001.png     # 16-bit PNG, value / depth_scale = metres
```
or a text file with one `rgb_path depth_path` pair per line (`data.name: filelist`), the format used by BTS / AdaBins /
Depth Anything split files.

## Development

```bash
pip install -e ".[dev,onnx]"
pytest                 # CPU only, offline, ~1-2 minutes
ruff check . && ruff format --check .
```

See [CONTRIBUTING.md](https://github.com/eulercodes/edepth/blob/main/CONTRIBUTING.md). Security reports: [SECURITY.md](https://github.com/eulercodes/edepth/blob/main/SECURITY.md).

## Roadmap

- [ ] Train and publish reference checkpoints + a reproducible NYUv2 / KITTI results table
- [ ] Gradient checkpointing for the ViT-L variant
- [x] fp16 / int8 ONNX export with a parity check
- [x] `from_pretrained`, Hub model cards (`edepth hub-prepare`) - the zoo itself is empty until a model is trained
- [x] Temporal smoothing for video (`--smooth`, post-process only)
- [ ] A real temporal model for video

## Acknowledgements

edepth builds on the ideas of DPT (Ranftl et al.), MiDaS, DINOv2 (Oquab et al.), Depth Anything V1/V2 (Yang et al.),
and the SiLog / BTS / AdaBins line of metric-depth work - full references in [docs/LITERATURE.md](https://github.com/eulercodes/edepth/blob/main/docs/LITERATURE.md).
Thanks to everyone who contributed to the 1.x prototype, in particular [Hossein Solymanzadeh](https://github.com/Hosseinsolymanzadeh) and [Saeed Karimi](https://github.com/eesaeedkarimi).

## Citation

If this project helps your work, see [CITATION.cff](https://github.com/eulercodes/edepth/blob/main/CITATION.cff) (GitHub's "Cite this repository" button).

```bibtex
@software{asgharzadeh_edepth_2026,
  author  = {Asgharzadeh, Ehsan},
  title   = {edepth: monocular depth estimation with DINOv2 and a Dense Prediction Transformer decoder},
  year    = {2026},
  version = {2.5.0},
  url     = {https://github.com/eulercodes/edepth}
}
```

## License

[MIT](https://github.com/eulercodes/edepth/blob/main/LICENSE) - Copyright (c) 2025-2026 Ehsan Asgharzadeh and edepth contributors.
