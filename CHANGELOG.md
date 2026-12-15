# Changelog

All notable changes to this project are documented here. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
versioning: [SemVer](https://semver.org/).

## [Unreleased]

## [2.0.0] - 2026-12-15

Ground-up rewrite. See [docs/REVIEW.md](docs/REVIEW.md) for the reasons and [docs/MIGRATION.md](docs/MIGRATION.md) for
the mapping from 1.x. **Breaking: no compatibility with 1.x code, configs or checkpoints.**

### Added
- Real DPT decoder (Reassemble, RefineNet fusion, resolution-restoring head); output always matches the input size.
- Relative (affine-invariant disparity) and metric (bounded depth in metres) modes.
- Scale-shift-invariant, gradient-matching, SiLog and BerHu losses with per-image masking.
- KITTI-style metrics, Eigen/Garg crops, least-squares alignment protocol for relative models.
- `edepth` CLI: `train`, `eval`, `predict`, `export`, `benchmark`, `info`.
- Trainer: layer-wise learning rates, warm-up + cosine, AMP, gradient accumulation, DDP, atomic checkpoints, resume.
- ONNX export with an ONNX Runtime parity check.
- `pyproject.toml` (src layout), GitHub Actions CI, Dockerfile, issue/PR templates, documentation set.

### Changed
- ViT features via `timm` `forward_intermediates` instead of forward hooks.
- Checkpoints store the architecture and load with `torch.load(weights_only=True)`.
- One configurable dataset class (folder or file list) replaces four loaders.

### Removed
- UnrealStereo4K / ENRICH loaders, Streamlit dashboard, benchmarking suite, TensorRT / OpenVINO / CoreML /
  quantisation exporters, vertical-flip and rotation TTA, edge-aware smoothness loss, `build.sh`, `docker-compose.yml`.

### Fixed
- Everything listed under "Blocking defects" in docs/REVIEW.md (import errors, 14x14 output, 224x224-only input,
  crashing losses, dataset/trainer key mismatch, missing imports, sigmoid-vs-metres mismatch).

## [1.x] - 2025

Prototype releases (versions 1.0.1 - 2.7.0 in the old commit messages). Superseded by 2.0.0.
