# Changelog

All notable changes to this project are documented here. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
versioning: [SemVer](https://semver.org/).

## [Unreleased]

## [2.5.0] - 2026-12-19

### Added
- `edepth pointcloud` (binary PLY with colours) and `edepth normals` (PNG / `.npy`), from a metric model or an
  existing depth `.npy`; `--hfov` / `--fx` for the camera; `--relative-ok` for a distorted pseudo-depth from relative
  models (refused by default).
- `edepth.geometry`: `Intrinsics`, `point_map`, `depth_to_points`, `depth_to_normals`, `normals_to_rgb`, `write_ply`.
  No new dependencies.
- `docs/GEOMETRY.md`. Tests check normals against analytic planes and a sphere.

## [2.4.0] - 2026-12-16

### Added
- PyPI publishing job in the release workflow using trusted publishing (no stored token). Disabled until
  `PUBLISH_TO_PYPI=true` is set; never publishes pre-release tags.
- CI `package` job: build, `twine check --strict`, install the wheel in a clean virtualenv.
- `tests/test_readme_links.py`: the README must use absolute URLs, because it is the PyPI long description.
- Setup guide for PyPI in `docs/RELEASING.md`.

### Changed
- README links and images are absolute (GitHub URLs) so the page renders on PyPI.

## [2.3.1] - 2026-12-16

### Fixed
- `CITATION.cff` and the README BibTeX entry still said version 2.0.0. `scripts/release.sh` now updates both, and
  `tests/test_version_sync.py` fails if any of them disagree with `edepth.__version__`.

### Removed
- `docs/HISTORY_RESET.md` and `scripts/reset_history.sh` (one-off maintenance material, not part of the project).

## [2.3.0] - 2026-12-16

### Added
- `edepth.from_pretrained(ref)`: load from a file, a model-zoo name or a Hugging Face `owner/repo[:file]`; every
  `--checkpoint` option of the CLI accepts the same references. Loading stays `weights_only=True`; zoo entries are
  sha256-verified. `MODEL_ZOO` ships empty (no model has been published).
- `edepth hub-prepare`: package a checkpoint as `model.pt` + `config.json` + a model card that says "Not evaluated"
  unless metrics are supplied.
- `edepth predict --smooth W` and `edepth.temporal.TemporalSmoother`: temporal smoothing for video (least-squares
  scale/shift alignment to the previous output for relative models, scene-cut reset).
- `docs/HUB.md`.
- `huggingface_hub` is now an explicit dependency (it was already pulled in by `timm`).

### Changed
- `edepth info` also lists published models.

## [2.2.0] - 2026-12-16

### Added
- `edepth export --precision {fp32,fp16,int8-dynamic,int8-static}` (+ `--calibration-dir`, `--calibration-samples`):
  post-training conversion of the exported ONNX file with onnxruntime's tools.
- Parity gate for converted files: mean relative error and (for non-constant outputs) correlation against PyTorch.
- `edepth.quantize` module; `export_onnx(..., precision=..., calibration_dir=...)`.
- `docs/EDGE.md`: deployment guide with measured size and CPU latency per precision, and what was not measured.

### Changed
- `export_onnx` now also returns `size_mb` and the comparison metrics (`mean_rel_err`, `correlation`, `spread`).

## [2.1.0] - 2026-12-16

### Added
- `edepth benchmark --grid`: parameters, GFLOPs (encoder/decoder split) and latency for every preset at several
  input sizes, printed as a Markdown table (`--markdown FILE` to save it).
- `edepth.bench.count_flops`, `benchmark_grid`, `grid_to_markdown`.
- `docs/BENCHMARKS.md` with the first measured CPU figures for `s`, `b` and `l`; README "Speed and size" section.

## [2.0.1] - 2026-12-15

### Added
- `mypy` type-check job in CI (the source tree is now clean under mypy).
- Release workflow: tagging `vX.Y.Z` builds the package and publishes a GitHub Release (notes from this file, marked Latest).
- Coverage gate (`fail_under = 85`) in `pyproject.toml`.
- Opt-in `network` tests with real pretrained DINOv2 weights, run weekly by `.github/workflows/pretrained.yml`.

### Fixed
- Class renamed `EDepth` -> `edepth` everywhere (API change vs. the 2.0.0 tag, if you already used it).
- CI: torch/torchvision are installed together from the CPU index; ruff knows `edepth` is first-party.
- `.gitignore` / `.dockerignore` no longer exclude the `edepth.data` package.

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
