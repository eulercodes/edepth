# Review of edepth 1.x: architecture and design critique

This is a frank review of the original prototype (the state of the repository before the 2.0 rewrite), written so
that the reasons behind the rewrite are on record. Every item marked **(verified)** was reproduced by running the
code; the others come from reading it.

## Summary

The 1.x code base was about 16 000 lines of Python (5 800 of them tests, 1 600 a Streamlit dashboard, 2 300 in
`utils/`), wrapped around roughly 300 lines of actual model logic. It was **not runnable end to end**, and the model
as written could not have produced a full-resolution depth map. The surrounding machinery (config system, monitoring,
export, logging) was large, but the core - encoder, decoder, loss, data contract - was inconsistent with itself.
Version 2.0 keeps the idea (ViT encoder + DPT decoder) and rebuilds the implementation around it.

## Blocking defects

| # | Finding | Evidence |
|---|---|---|
| 1 | The model module imports a path that does not resolve (`from backbones.backbone import ViT`; the package lives in `models/backbones`). `import models.edepth` fails. | **(verified)** |
| 2 | The "DPT" decoder never builds a feature pyramid. A ViT keeps one resolution in every layer, and DPT's *Reassemble* step exists precisely to resample the four taps to different strides. 1.x skipped it, fused four identical 1/16-resolution maps, and never upsampled to the input size: **a 224x224 image produced a 14x14 prediction.** | **(verified)** |
| 3 | The backbone asserts a 224x224 input (grid size and position embeddings frozen at construction), so neither real photos nor the training crops the configs describe could be used. | **(verified)** |
| 4 | Every loss crashed: `apply_mask_safely` returns a `(tensor, count)` tuple which the loss code then used as a tensor. | **(verified)** `TypeError` in `SiLogLoss` and `MAELoss` |
| 5 | The dataset returned `rgb` / `valid_mask`; the trainer read `image` / `mask`. | **(verified)** |
| 6 | `training/trainer.py` and `inference/inference.py` call `logging` without importing it. | **(verified)** (4 and 3 uses, 0 imports) |
| 7 | `edepth.__init__` reads `config['embed_dim']`, which no config in the repository defines. | read |
| 8 | The network ended in a sigmoid (output in [0, 1]) while the losses compared it with metric targets in metres, and inference later rescaled to `[min, max]`. Training and inference therefore optimised different quantities. | read |

Any one of 1-3 stops the project from working; together they mean the 1.x code could not have been trained and
validated as published. The commit history ("completed code base - needs tests and debugging") suggests the author
knew.

## Design problems

**Scope far beyond what was validated.** 4 datasets (NYU, KITTI, UnrealStereo4K, ENRICH), a Streamlit monitoring
dashboard (1 570 lines), a benchmarking suite, a 430-line exporter advertising TensorRT, OpenVINO, CoreML and
quantisation, a 520-line trainer, a 740-line config schema plus a 520-line loader - for a model that had never
produced a verified output. Every extra surface multiplies the places where the inconsistencies above can hide. Defects #1-#6 sit on the
main path, so the 5 800 lines of tests cannot have been exercising it end to end.

**Configuration that does not configure.** Dropout rates (`dropout_rate`, `attention_dropout`, `path_dropout`) were declared in the config
schema but never read by the model. Dataclass fields, YAML files and `run.py` argparse flags each carried their own
defaults.

**Import-time side effects.** `logger/logger.py` creates log files at import time and derives names with
`file.split("edepth")[-1]`, which breaks as soon as the checkout path contains the string twice.

**Unsafe checkpoint loading.** Four call sites use `torch.load(path)` without `weights_only=True`; loading a
checkpoint downloaded from anywhere executes arbitrary pickled code.

**Optimiser setup.** AdamW with weight decay applied to every parameter (biases, LayerNorm, position embeddings,
cls token), and one learning rate for pretrained encoder and randomly initialised decoder. Both contradict the
fine-tuning recipes in DPT / Depth Anything.

**Test-time augmentation that corrupts predictions.** The inference path offered vertical flips and 90/180-degree
rotations, then averaged the un-transformed outputs. Cameras have a gravity prior and ViT features are not rotation
equivariant: those inputs are out-of-distribution, and the average is worse than no TTA. Only the horizontal flip is a
valid depth-preserving transform.

**Hooks instead of the library API.** Features were captured with forward hooks on `blocks.N`, next to an
optional activation-checkpointing mode; hooks and recomputation in backward do not mix well, and hook cleanup is
another thing to get wrong. `timm.forward_intermediates` returns the same maps without any of this.

**Metric definitions.** `silog` was reported with the training-loss weighting lambda = 0.85. The KITTI benchmark metric
is the variance of the log error (lambda = 1, x100). Metrics were averaged per batch rather than per image, so results
depended on batch size and partial last batches.

**Loss selection by reflex.** An edge-aware smoothness term (from self-supervised stereo work, Godard et al. 2017) was
offered in the loss factory; in a supervised pipeline it works against sharp ground-truth discontinuities.

**Packaging.** `requirements.txt` carried system libraries, no `pyproject.toml`, no package layout (modules imported
each other by bare names), a 290-line `build.sh`, a multi-stage CUDA Dockerfile, model checkpoints routed through Git LFS,
no LICENSE file, no CI.

## What was good

- Choosing a strong pretrained ViT and a DPT-style decoder is exactly the right recipe for 2021-2024 dense prediction.
- Splitting `models / losses / metrics / datasets / training / inference` is a sensible top-level structure.
- Docstrings and the intent to test every layer were there; the discipline just needed to move from breadth to the
  critical path.

## What 2.0 changes

| Area | 1.x | 2.0 |
|---|---|---|
| Decoder | single resolution, 14x14 output | Reassemble to strides p/4, p/2, p, 2p, RefineNet fusion, head to input resolution |
| Resolution | 224x224 only | any H x W; output matches input |
| Encoder access | forward hooks | `forward_intermediates`; unused blocks dropped (DDP-safe) |
| Output | sigmoid in [0, 1] | relative: ReLU disparity; metric: bounded log-uniform depth in metres |
| Losses | crashed | SiLog, scale-shift-invariant, gradient matching, BerHu; per-image, mask-correct, unit-tested against numpy references |
| Metrics | batch means, lambda = 0.85 SiLog | per-image means, KITTI SiLog, standard crops, relative alignment protocol |
| Optimiser | one LR, decay on everything | 4 param groups: encoder / decoder x decay / no-decay, encoder LR x0.1 |
| Data | 4 classes, key mismatch | 1 class, 2 layouts, nearest-neighbour depth, documented sample contract |
| Checkpoints | bare `torch.load` | `weights_only=True`, architecture stored in the file |
| Export | 5 advertised formats, unverified | ONNX with ONNX Runtime parity check that fails loudly |
| Size | ~16 000 lines | ~2 500 lines of source, ~1 000 of tests that run the real path |
| Packaging | none | `pyproject.toml`, src layout, CLI, CI, Docker |

## Deliberately removed

UnrealStereo4K / ENRICH loaders (write a file list instead, see [DATASETS.md](DATASETS.md)), the Streamlit monitoring
dashboard (metrics go to `metrics.jsonl`), TensorRT / OpenVINO / CoreML / quantisation exporters (start from the ONNX
file with those vendors' tools), vertical-flip and rotation TTA, the edge-aware smoothness loss, camera-stream
prediction. Migration notes are in [MIGRATION.md](MIGRATION.md).
